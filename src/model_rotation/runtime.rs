//! Serve-side runtime: periodic discovery, endpoint probes, executor status
//! reports, plan publishing, the quiet/failover gate, family-alias routing
//! (steered by the plan's routing hints) and metrics.

use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io,
    path::{Path, PathBuf},
    sync::{
        Arc, RwLock,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use fs2::FileExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    AdvisorRole, Generation, ModelRotationConfig, RotationEndpointConfig, STATUS_SCHEMA,
    catalog::{self, Catalog, HubClient},
    executor::{GateDecision, HostStatus, LeaseDecision},
    now_rfc3339, parse_generation,
    planner::{self, Observations, RotationPlan},
    vendors::{self, VendorReport},
    write_atomic,
};
use crate::config::{GailConfig, ProviderProfile};

#[derive(Clone, Debug, Default, Serialize)]
pub struct ServedObservation {
    pub models: Vec<String>,
    pub healthy: bool,
    pub error: Option<String>,
    pub observed_at_unix: u64,
    pub generation: Option<Generation>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct RuntimeState {
    pub catalog: Option<Catalog>,
    pub catalog_error: Option<String>,
    pub catalog_polled_at_unix: Option<u64>,
    pub plan: Option<RotationPlan>,
    pub plan_published_id: Option<String>,
    pub publish_error: Option<String>,
    pub served: BTreeMap<String, ServedObservation>,
    pub statuses: BTreeMap<String, HostStatus>,
    /// Statuses POSTed by executors (also persisted to `status_dir`).
    #[serde(skip)]
    pub reported: BTreeMap<String, HostStatus>,
    /// Rotation leases by host, as last read from `lease_path` (the file is
    /// the source of truth).
    pub leases: BTreeMap<String, RotationLease>,
    /// Vendor discovery: the last good report, and the last error.
    #[serde(skip)]
    pub vendors: Option<VendorReport>,
    pub vendors_error: Option<String>,
    pub vendors_polled_at_unix: Option<u64>,
}

/// One host mid-canary, mid-swap or mid-incumbent-eval.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct RotationLease {
    pub host: String,
    pub tier: String,
    pub advisor: AdvisorRole,
    pub purpose: String,
    pub acquired_at_unix: u64,
    pub expires_at_unix: u64,
}

/// A `model-rotator-<host>` client id names exactly `host`. Shared tokens
/// (any other client id) may not act for a host.
pub fn bound_to_host(client_id: Option<&str>, host: &str) -> std::result::Result<(), String> {
    let bound = client_id
        .and_then(|client| client.strip_prefix("model-rotator-"))
        .filter(|bound| !bound.is_empty());
    match bound {
        Some(bound) if bound.eq_ignore_ascii_case(host) => Ok(()),
        Some(bound) => Err(format!(
            "token `{}` may only act for {bound}",
            client_id.unwrap_or_default()
        )),
        None => Err(format!(
            "a model-rotation report or lease needs a per-host token with client id `model-rotator-{host}` (got `{}`)",
            client_id.unwrap_or_default()
        )),
    }
}

pub struct ModelRotationRuntime {
    config: ModelRotationConfig,
    providers: Vec<ProviderProfile>,
    client: Client,
    state: RwLock<RuntimeState>,
    cursor: AtomicUsize,
    /// The status files were read (no plan is served without them).
    statuses_loaded: AtomicBool,
    lease_lock: std::sync::Mutex<()>,
    /// Profiles held out by a planned maintenance window
    /// (`crate::advisor_maintenance`): not probed, not routed to, and no
    /// gate, lease or status report acts on their host meanwhile.
    exclusion: RwLock<Option<ProfileExclusion>>,
}

/// Is this profile held out of service right now?
pub type ProfileExclusion = Arc<dyn Fn(&ProviderProfile) -> bool + Send + Sync>;

fn unix_now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

impl ModelRotationRuntime {
    pub fn new(config: &GailConfig) -> Arc<Self> {
        Arc::new(Self {
            config: config.model_rotation.clone(),
            providers: config.providers.clone(),
            client: Client::builder()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap_or_default(),
            state: RwLock::new(RuntimeState::default()),
            cursor: AtomicUsize::new(0),
            statuses_loaded: AtomicBool::new(false),
            lease_lock: std::sync::Mutex::new(()),
            exclusion: RwLock::new(None),
        })
    }

    /// Install the maintenance check (the serving process does this once).
    pub fn set_exclusion(&self, exclusion: ProfileExclusion) {
        if let Ok(mut slot) = self.exclusion.write() {
            *slot = Some(exclusion);
        }
    }

    fn profile_excluded(&self, profile: &ProviderProfile) -> bool {
        self.exclusion
            .read()
            .ok()
            .and_then(|slot| slot.clone())
            .is_some_and(|exclusion| exclusion(profile))
    }

    /// Is `host`'s endpoint held out by a maintenance window?
    pub fn host_excluded(&self, host: &str) -> bool {
        self.config
            .endpoints
            .iter()
            .find(|endpoint| endpoint.host.eq_ignore_ascii_case(host.trim()))
            .and_then(|endpoint| self.profile_for(endpoint))
            .is_some_and(|profile| self.profile_excluded(profile))
    }

    /// Read the status files once before anything plans: a plan made
    /// without them has no failures (it would re-pick a candidate that just
    /// failed) and no facts.
    fn ensure_statuses_loaded(&self) {
        if !self.statuses_loaded.load(Ordering::SeqCst) {
            self.read_statuses();
        }
    }

    pub fn config(&self) -> &ModelRotationConfig {
        &self.config
    }

    pub fn state(&self) -> RuntimeState {
        self.state
            .read()
            .map(|state| state.clone())
            .unwrap_or_default()
    }

    /// The provider profile an endpoint is served through: the configured
    /// name, else the non-trained profile with `host_group: native-<host>`.
    pub fn profile_for(&self, endpoint: &RotationEndpointConfig) -> Option<&ProviderProfile> {
        if let Some(name) = endpoint.profile.as_deref() {
            return self
                .providers
                .iter()
                .find(|profile| profile.name.eq_ignore_ascii_case(name));
        }
        let group = format!("native-{}", endpoint.host);
        self.providers.iter().find(|profile| {
            profile
                .host_group
                .as_deref()
                .is_some_and(|value| value.eq_ignore_ascii_case(&group))
                && !profile
                    .source
                    .as_deref()
                    .unwrap_or_default()
                    .contains("trained")
        })
    }

    /// This configuration plus the challenger families discovery
    /// nominated: what the catalog fetches and the planner compares.
    pub fn effective_config(&self) -> ModelRotationConfig {
        let vendors = self
            .state
            .read()
            .ok()
            .and_then(|state| state.vendors.clone());
        self.config.with_challengers(vendors.as_ref())
    }

    fn load_vendor_cache(&self) {
        let Ok(raw) = fs::read(&self.config.vendor_discovery.cache_path) else {
            return;
        };
        if let Ok(mut cached) = serde_json::from_slice::<VendorReport>(&raw)
            && let Ok(mut state) = self.state.write()
            && state.vendors.is_none()
        {
            // Never trust the cached nominations: re-derive them under the
            // current configuration (exclusions, licences, allow-lists).
            cached.renominate(&self.config, unix_now());
            state.vendors_polled_at_unix = Some(cached.fetched_at_unix);
            state.vendors = Some(cached);
        }
    }

    /// Fetch the vendor ranking when a day (`refresh_seconds`) has passed
    /// since the last attempt. A failure keeps the last good report.
    pub(crate) async fn refresh_vendors_if_due(&self, hub: &HubClient) {
        let discovery = &self.config.vendor_discovery;
        if !discovery.enabled {
            return;
        }
        let due = self
            .state
            .read()
            .map(|state| {
                state
                    .vendors_polled_at_unix
                    .is_none_or(|last| unix_now().saturating_sub(last) >= discovery.refresh_seconds)
            })
            .unwrap_or(false);
        if !due {
            return;
        }
        match vendors::fetch(&self.config, hub).await {
            Ok(report) => {
                if let Ok(bytes) = serde_json::to_vec_pretty(&report)
                    && let Err(error) = write_atomic(Path::new(&discovery.cache_path), &bytes)
                {
                    tracing::debug!(%error, "model rotation: vendor cache not written");
                }
                tracing::info!(
                    families = report.families.len(),
                    nominated = ?report.families.iter().filter(|family| family.nominated).map(|family| family.family.as_str()).collect::<Vec<_>>(),
                    "model rotation: vendor ranking refreshed"
                );
                if let Ok(mut state) = self.state.write() {
                    state.vendors = Some(report);
                    state.vendors_error = None;
                    state.vendors_polled_at_unix = Some(unix_now());
                }
            }
            Err(error) => {
                tracing::warn!(%error, "model rotation: vendor ranking refresh failed; keeping the last good list");
                if let Ok(mut state) = self.state.write() {
                    state.vendors_error = Some(error.to_string());
                    state.vendors_polled_at_unix = Some(unix_now());
                }
            }
        }
    }

    /// Start the background loop (serve role).
    pub fn spawn(self: &Arc<Self>) {
        // Before the catalog task starts, so its first fetch already covers
        // the cached challengers.
        self.load_vendor_cache();
        let vendors = self.clone();
        tokio::spawn(async move {
            // Its own task: at most daily, never on the request path, and a
            // slow third-party site never delays the probes or the plan.
            let mut ticker = tokio::time::interval(Duration::from_secs(3600));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                match HubClient::new(
                    &vendors.config.hf_api_base,
                    Duration::from_secs(vendors.config.request_timeout_seconds),
                ) {
                    Ok(hub) => vendors.refresh_vendors_if_due(&hub).await,
                    Err(error) => {
                        tracing::warn!(%error, "model rotation: no Hub client for vendor discovery")
                    }
                }
            }
        });
        let runtime = self.clone();
        tokio::spawn(async move {
            runtime.load_catalog_cache();
            runtime.ensure_statuses_loaded();
            let mut ticker =
                tokio::time::interval(Duration::from_secs(runtime.config.probe_interval_seconds));
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            loop {
                ticker.tick().await;
                runtime.tick().await;
            }
        });
    }

    /// One cycle: probes, statuses, catalog (when due), plan, publish.
    pub async fn tick(&self) {
        self.probe_endpoints().await;
        self.read_statuses();
        let due = self
            .state
            .read()
            .map(|state| {
                state.catalog_polled_at_unix.is_none_or(|last| {
                    unix_now().saturating_sub(last) >= self.config.poll_interval_seconds
                })
            })
            .unwrap_or(true);
        if due {
            match HubClient::new(
                &self.config.hf_api_base,
                Duration::from_secs(self.config.request_timeout_seconds),
            ) {
                Ok(hub) => self.refresh_catalog(&hub).await,
                Err(error) => self.record_catalog_error(error.to_string()),
            }
        }
        self.replan_and_publish();
    }

    pub(crate) async fn refresh_catalog(&self, hub: &HubClient) {
        // The previous catalog lets unchanged revisions keep their tensor
        // classes without re-reading GGUF headers.
        let previous = self
            .state
            .read()
            .ok()
            .and_then(|state| state.catalog.clone());
        let config = self.effective_config();
        match catalog::fetch_catalog_with(hub, &config, previous.as_ref()).await {
            Ok(fetched) => {
                if let Ok(bytes) = serde_json::to_vec_pretty(&fetched)
                    && let Err(error) =
                        write_atomic(Path::new(&self.config.catalog_cache_path), &bytes)
                {
                    tracing::debug!(%error, "model rotation: catalog cache not written");
                }
                if let Ok(mut state) = self.state.write() {
                    state.catalog = Some(fetched);
                    state.catalog_error = None;
                    state.catalog_polled_at_unix = Some(unix_now());
                }
            }
            Err(error) => self.record_catalog_error(error.to_string()),
        }
    }

    /// A failed poll keeps the last good catalog and retries next poll.
    fn record_catalog_error(&self, error: String) {
        tracing::warn!(%error, "model rotation: catalog refresh failed; keeping the last good catalog");
        if let Ok(mut state) = self.state.write() {
            state.catalog_error = Some(error);
            state.catalog_polled_at_unix = Some(unix_now());
        }
    }

    fn load_catalog_cache(&self) {
        let Ok(raw) = fs::read(&self.config.catalog_cache_path) else {
            return;
        };
        if let Ok(cached) = serde_json::from_slice::<Catalog>(&raw)
            && let Ok(mut state) = self.state.write()
            && state.catalog.is_none()
        {
            state.catalog = Some(cached);
        }
    }

    #[cfg(test)]
    pub(crate) fn set_catalog(&self, catalog: Catalog) {
        if let Ok(mut state) = self.state.write() {
            state.catalog = Some(catalog);
            state.catalog_polled_at_unix = Some(unix_now());
        }
    }

    #[cfg(test)]
    pub(crate) fn set_served(&self, host: &str, models: &[&str], healthy: bool) {
        let family = self
            .config
            .endpoints
            .iter()
            .find(|endpoint| endpoint.host == host)
            .map(|endpoint| endpoint.family.clone())
            .unwrap_or_else(|| "qwen".to_string());
        let models: Vec<String> = models.iter().map(|model| model.to_string()).collect();
        let generation = models
            .iter()
            .filter_map(|model| parse_generation(&family, model))
            .max();
        if let Ok(mut state) = self.state.write() {
            state.served.insert(
                host.to_string(),
                ServedObservation {
                    models,
                    healthy,
                    error: None,
                    observed_at_unix: unix_now(),
                    generation,
                },
            );
        }
    }

    async fn probe_endpoints(&self) {
        for endpoint in &self.config.endpoints {
            let Some(profile) = self.profile_for(endpoint).cloned() else {
                continue;
            };
            // Keep the last observation: a stopped endpoint in a planned
            // window is not a failure.
            if self.profile_excluded(&profile) {
                continue;
            }
            let observation = self.probe(&profile, &endpoint.family).await;
            if let Ok(mut state) = self.state.write() {
                state.served.insert(endpoint.host.clone(), observation);
            }
        }
    }

    async fn probe(&self, profile: &ProviderProfile, family: &str) -> ServedObservation {
        let mut observation = ServedObservation {
            observed_at_unix: unix_now(),
            ..ServedObservation::default()
        };
        let Some(base) = profile
            .base_url
            .as_deref()
            .map(|base| base.trim_end_matches('/'))
        else {
            observation.error = Some("profile has no base_url".to_string());
            return observation;
        };
        let ollama = crate::providers::normalize_provider_type(&profile.provider_type) == "ollama";
        // Same URL shapes the provider adapters use: an OpenAI-compatible
        // `base_url` is the API root (`http://host:18080/v1`).
        let url = if ollama {
            format!("{base}/api/tags")
        } else {
            format!("{base}/models")
        };
        let mut request = self.client.get(&url);
        if let Some(key) = profile
            .api_key
            .as_deref()
            .filter(|key| !key.trim().is_empty())
        {
            request = request.bearer_auth(key.trim());
        }
        match request.send().await {
            Ok(response) if response.status().is_success() => {
                let body: Value = response.json().await.unwrap_or(Value::Null);
                let models: Vec<String> = if ollama {
                    body.get("models")
                        .and_then(Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|item| item.get("name").and_then(Value::as_str))
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default()
                } else {
                    body.get("data")
                        .and_then(Value::as_array)
                        .map(|items| {
                            items
                                .iter()
                                .filter_map(|item| item.get("id").and_then(Value::as_str))
                                .map(str::to_string)
                                .collect()
                        })
                        .unwrap_or_default()
                };
                observation.generation = models
                    .iter()
                    .filter_map(|model| parse_generation(family, model))
                    .max();
                observation.healthy = !models.is_empty();
                observation.models = models;
            }
            Ok(response) => {
                observation.error = Some(format!("{url} returned {}", response.status()))
            }
            Err(error) => observation.error = Some(error.to_string()),
        }
        observation
    }

    fn read_statuses(&self) {
        let mut statuses = BTreeMap::new();
        if let Ok(entries) = fs::read_dir(&self.config.status_dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                    continue;
                }
                if let Ok(raw) = fs::read(&path)
                    && let Ok(mut status) = serde_json::from_slice::<HostStatus>(&raw)
                {
                    status.sanitize();
                    statuses.insert(status.host.to_ascii_lowercase(), status);
                }
            }
        }
        if let Ok(mut state) = self.state.write() {
            // A report newer than the file (or one that could not be
            // persisted) wins.
            for (host, reported) in &state.reported {
                let newer = statuses
                    .get(host)
                    .is_none_or(|file: &HostStatus| reported.updated_at > file.updated_at);
                if newer {
                    statuses.insert(host.clone(), reported.clone());
                }
            }
            state.statuses = statuses;
        }
        self.statuses_loaded.store(true, Ordering::SeqCst);
    }

    /// Accept an executor's status report (`POST /v1/model-rotation/status`).
    /// Only a token whose client id is `model-rotator-<host>` may report,
    /// and only for that host. Returns the stored host name.
    pub fn accept_status(
        &self,
        client_id: Option<&str>,
        mut status: HostStatus,
    ) -> std::result::Result<String, String> {
        self.ensure_statuses_loaded();
        if status.schema != STATUS_SCHEMA {
            return Err(format!(
                "schema `{}` is not `{STATUS_SCHEMA}`",
                status.schema
            ));
        }
        let Some(endpoint) = self
            .config
            .endpoints
            .iter()
            .find(|endpoint| endpoint.host.eq_ignore_ascii_case(status.host.trim()))
        else {
            return Err(format!(
                "host `{}` is not under model rotation",
                status.host
            ));
        };
        bound_to_host(client_id, &endpoint.host)?;
        // A report taken while the endpoint was stopped on purpose would
        // read as a failed host and steer the planner: keep the last one.
        if self.host_excluded(&endpoint.host) {
            tracing::info!(host = %endpoint.host, "model rotation: status report during an advisor maintenance window not applied");
            return Ok(endpoint.host.clone());
        }
        status.host = endpoint.host.clone();
        status.sanitize();
        let now = unix_now();
        if let Some(facts) = status.facts.as_mut()
            && facts.measured_at_unix > now + 300
        {
            facts.measured_at_unix = now;
        }
        if status.updated_at.is_empty() {
            status.updated_at = now_rfc3339();
        }
        let key = endpoint.host.to_ascii_lowercase();
        match serde_json::to_vec_pretty(&status) {
            Ok(bytes) => {
                let path = Path::new(&self.config.status_dir).join(format!("{key}.json"));
                if let Err(error) = write_atomic(&path, &bytes) {
                    tracing::warn!(%error, path = %path.display(), "model rotation: reported status not persisted");
                }
            }
            Err(error) => tracing::warn!(%error, "model rotation: reported status not encoded"),
        }
        if let Ok(mut state) = self.state.write() {
            state.reported.insert(key.clone(), status.clone());
            state.statuses.insert(key.clone(), status);
        }
        // A report is the end of the host's run: whatever lease it still
        // holds (a crashed or rebooted run that never gave it back) is over.
        if let Err(error) = self.update_leases(|leases| {
            let removed = leases.remove(&key).is_some();
            (removed, removed)
        }) {
            tracing::warn!(%error, host = %endpoint.host, "model rotation: lease not released on report");
        }
        Ok(endpoint.host.clone())
    }

    /// Recompute the plan; write it when its content changed.
    pub fn replan_and_publish(&self) -> Option<RotationPlan> {
        self.ensure_statuses_loaded();
        let (catalog, statuses, published, vendors) = {
            let state = self.state.read().ok()?;
            (
                state.catalog.clone(),
                state.statuses.clone(),
                state.plan_published_id.clone(),
                state.vendors.clone(),
            )
        };
        let mut observations = Observations::from_statuses(statuses.values(), unix_now());
        let config = self.config.with_challengers(vendors.as_ref());
        observations.vendors = vendors.filter(|_| self.config.vendor_discovery.enabled);
        let plan = planner::plan(&config, catalog.as_ref(), &observations);
        let mut publish_error = None;
        let mut published_id = published.clone();
        if published.as_deref() != Some(plan.plan_id.as_str()) {
            match serde_json::to_vec_pretty(&plan)
                .map_err(|error| error.to_string())
                .and_then(|bytes| {
                    write_atomic(Path::new(&self.config.plan_path), &bytes)
                        .map_err(|error| error.to_string())
                }) {
                Ok(()) => {
                    tracing::info!(
                        plan_id = %plan.plan_id,
                        mode = plan.mode.as_str(),
                        latest = ?plan.latest,
                        "model rotation: published plan"
                    );
                    published_id = Some(plan.plan_id.clone());
                }
                Err(error) => publish_error = Some(error),
            }
        }
        if let Ok(mut state) = self.state.write() {
            state.plan = Some(plan.clone());
            state.plan_published_id = published_id;
            if publish_error.is_some() || published.as_deref() != Some(plan.plan_id.as_str()) {
                state.publish_error = publish_error;
            }
        }
        Some(plan)
    }

    fn observation_fresh(&self, observation: &ServedObservation) -> bool {
        unix_now().saturating_sub(observation.observed_at_unix)
            <= self.config.probe_interval_seconds.saturating_mul(3).max(30)
    }

    /// Read, change and write the lease file under an exclusive file lock.
    /// The file is the source of truth, so a restart or a second replica
    /// sharing `lease_path` sees every grant; a failed write fails the
    /// change (fail closed), and so does an unreadable file. `change`
    /// returns its result and whether it changed the leases.
    /// The unexpired leases in `lease_path`, read without the lock (a
    /// view only; decisions go through `update_leases`).
    fn leases_on_disk(&self) -> Option<BTreeMap<String, RotationLease>> {
        let raw = match fs::read(&self.config.lease_path) {
            Ok(raw) => raw,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Some(BTreeMap::new()),
            Err(_) => return None,
        };
        if raw.iter().all(u8::is_ascii_whitespace) {
            return Some(BTreeMap::new());
        }
        let mut leases: BTreeMap<String, RotationLease> = serde_json::from_slice(&raw).ok()?;
        let now = unix_now();
        leases.retain(|_, lease| lease.expires_at_unix > now);
        Some(leases)
    }

    /// An unreadable lease file (a crash mid-write on a filesystem that
    /// lost the data) grants nothing while it may still hold a live lease.
    /// Once it is older than the lease TTL every lease in it has expired
    /// (a held lease is rewritten at least every TTL), so it is moved aside
    /// and treated as empty, loudly.
    fn recover_unreadable_leases(
        &self,
        path: &Path,
        error: &str,
    ) -> std::result::Result<BTreeMap<String, RotationLease>, String> {
        let ttl = self.config.policy.lease.ttl_seconds;
        let age = fs::metadata(path)
            .and_then(|metadata| metadata.modified())
            .ok()
            .and_then(|modified| modified.elapsed().ok())
            .map(|age| age.as_secs());
        if !age.is_some_and(|age| age > ttl) {
            return Err(format!(
                "lease file {} unreadable: {error} (no lease is granted until it is older than the {ttl} s lease TTL)",
                path.display()
            ));
        }
        let mut aside = path.as_os_str().to_owned();
        aside.push(format!(".unreadable-{}", unix_now()));
        let aside = PathBuf::from(aside);
        fs::rename(path, &aside).map_err(|rename| {
            format!(
                "lease file {} unreadable ({error}) and not moved aside: {rename}",
                path.display()
            )
        })?;
        tracing::error!(
            path = %path.display(),
            moved_to = %aside.display(),
            %error,
            "model rotation: the lease file was unreadable and older than the lease TTL; moved aside and treated as empty"
        );
        Ok(BTreeMap::new())
    }

    fn update_leases<T>(
        &self,
        change: impl FnOnce(&mut BTreeMap<String, RotationLease>) -> (T, bool),
    ) -> std::result::Result<T, String> {
        let _guard = self.lease_lock.lock().map_err(|error| error.to_string())?;
        let path = Path::new(&self.config.lease_path);
        if let Some(parent) = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
        {
            fs::create_dir_all(parent)
                .map_err(|error| format!("lease directory {}: {error}", parent.display()))?;
        }
        let lock_path = path.with_extension("lock");
        let lock = OpenOptions::new()
            .create(true)
            .truncate(false)
            .write(true)
            .open(&lock_path)
            .map_err(|error| format!("lease lock {}: {error}", lock_path.display()))?;
        let mut locked = false;
        for _ in 0..50 {
            if lock.try_lock_exclusive().is_ok() {
                locked = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        if !locked {
            return Err(format!("lease lock {} is held", lock_path.display()));
        }
        let mut leases: BTreeMap<String, RotationLease> = match fs::read(path) {
            Ok(raw) if raw.iter().all(u8::is_ascii_whitespace) => BTreeMap::new(),
            Ok(raw) => match serde_json::from_slice(&raw) {
                Ok(leases) => leases,
                Err(error) => self.recover_unreadable_leases(path, &error.to_string())?,
            },
            Err(error) if error.kind() == io::ErrorKind::NotFound => BTreeMap::new(),
            Err(error) => return Err(format!("lease file {}: {error}", path.display())),
        };
        let now = unix_now();
        let before = leases.len();
        leases.retain(|_, lease| lease.expires_at_unix > now);
        let expired = leases.len() != before;
        let (result, changed) = change(&mut leases);
        if changed || expired {
            let bytes = serde_json::to_vec_pretty(&leases).map_err(|error| error.to_string())?;
            write_atomic(path, &bytes)
                .map_err(|error| format!("lease file {} not written: {error}", path.display()))?;
        }
        if let Ok(mut state) = self.state.write() {
            state.leases = leases;
        }
        let _ = FileExt::unlock(&lock);
        Ok(result)
    }

    /// Grant `host` the rotation lease, or say who holds the conflicting
    /// one. At most `policy.lease.max_concurrent` hosts at a time, never
    /// two of the same tier, and never the big advisor's host (`advisor:
    /// primary`) together with any other advisor host: a canary loads the
    /// host and a swap takes it down, and the advisor pool keeps quorum.
    /// A host renews its own lease.
    pub fn acquire_lease(
        &self,
        client_id: Option<&str>,
        host: &str,
        purpose: &str,
    ) -> std::result::Result<LeaseDecision, String> {
        let Some(endpoint) = self
            .config
            .endpoints
            .iter()
            .find(|endpoint| endpoint.host.eq_ignore_ascii_case(host.trim()))
        else {
            return Err(format!("host `{host}` is not under model rotation"));
        };
        bound_to_host(client_id, &endpoint.host)?;
        if self.host_excluded(&endpoint.host) {
            return Ok(LeaseDecision {
                host: endpoint.host.clone(),
                granted: false,
                refused: false,
                holders: Vec::new(),
                expires_at_unix: 0,
                reason: "advisor maintenance window: the endpoint is held out; retry after it ends"
                    .to_string(),
            });
        }
        // Fail closed: the advisor rule cannot be checked while any
        // endpoint's role is unknown.
        let missing = self.config.advisor_roles_missing();
        if !missing.is_empty() {
            return Ok(LeaseDecision {
                host: endpoint.host.clone(),
                granted: false,
                refused: true,
                holders: Vec::new(),
                expires_at_unix: 0,
                reason: format!(
                    "advisor roles are unset for {}: set model_rotation.endpoints[].advisor (none, member or primary); no lease until then",
                    missing.join(", ")
                ),
            });
        }
        let role = endpoint.advisor.unwrap_or_default();
        let policy = &self.config.policy.lease;
        let key = endpoint.host.to_ascii_lowercase();
        let purpose: String = purpose.chars().take(32).collect();
        let outcome = self.update_leases(|leases| {
            let now = unix_now();
            let others: Vec<&RotationLease> = leases
                .iter()
                .filter(|(holder, _)| **holder != key)
                .map(|(_, lease)| lease)
                .collect();
            let conflict = |lease: &RotationLease| -> Option<String> {
                if lease.tier.eq_ignore_ascii_case(&endpoint.tier) {
                    return Some(format!("{} (same tier `{}`)", lease.host, lease.tier));
                }
                let primary_with_advisor = (role == AdvisorRole::Primary
                    && lease.advisor != AdvisorRole::NotAdvisor)
                    || (role != AdvisorRole::NotAdvisor && lease.advisor == AdvisorRole::Primary);
                primary_with_advisor.then(|| {
                    format!(
                        "{} (the big advisor and another advisor host never rotate together)",
                        lease.host
                    )
                })
            };
            let conflicts: Vec<String> =
                others.iter().filter_map(|lease| conflict(lease)).collect();
            let full = others.len() >= policy.max_concurrent as usize;
            if !conflicts.is_empty() || full {
                let holders: Vec<String> = others.iter().map(|lease| lease.host.clone()).collect();
                let reason = if conflicts.is_empty() {
                    format!(
                        "{} host(s) already rotating, the limit is {}",
                        others.len(),
                        policy.max_concurrent
                    )
                } else {
                    format!("conflicts with {}", conflicts.join(", "))
                };
                return (
                    LeaseDecision {
                        host: endpoint.host.clone(),
                        granted: false,
                        refused: false,
                        holders,
                        expires_at_unix: 0,
                        reason,
                    },
                    false,
                );
            }
            let acquired_at_unix = leases
                .get(&key)
                .map(|lease| lease.acquired_at_unix)
                .unwrap_or(now);
            let lease = RotationLease {
                host: endpoint.host.clone(),
                tier: endpoint.tier.clone(),
                advisor: role,
                purpose: purpose.clone(),
                acquired_at_unix,
                expires_at_unix: now + policy.ttl_seconds,
            };
            leases.insert(key.clone(), lease.clone());
            (
                LeaseDecision {
                    host: lease.host,
                    granted: true,
                    refused: false,
                    holders: Vec::new(),
                    expires_at_unix: lease.expires_at_unix,
                    reason: format!("granted for {}", lease.purpose),
                },
                true,
            )
        });
        // A grant that is not on disk is no grant.
        Ok(outcome.unwrap_or_else(|error| LeaseDecision {
            host: endpoint.host.clone(),
            granted: false,
            refused: false,
            holders: Vec::new(),
            expires_at_unix: 0,
            reason: format!("lease not recorded: {error}"),
        }))
    }

    /// Give a lease back (only the holder's own token may).
    pub fn release_lease(
        &self,
        client_id: Option<&str>,
        host: &str,
    ) -> std::result::Result<bool, String> {
        let Some(endpoint) = self
            .config
            .endpoints
            .iter()
            .find(|endpoint| endpoint.host.eq_ignore_ascii_case(host.trim()))
        else {
            return Err(format!("host `{host}` is not under model rotation"));
        };
        bound_to_host(client_id, &endpoint.host)?;
        let key = endpoint.host.to_ascii_lowercase();
        self.update_leases(|leases| {
            let removed = leases.remove(&key).is_some();
            (removed, removed)
        })
    }

    /// May `host`'s endpoint restart now? `in_flight` is Gail's live request
    /// count for the host's profile.
    pub fn gate(&self, host: &str, in_flight: usize) -> GateDecision {
        let Some(endpoint) = self
            .config
            .endpoints
            .iter()
            .find(|endpoint| endpoint.host.eq_ignore_ascii_case(host))
        else {
            return GateDecision {
                host: host.to_string(),
                reason: "host is not under model rotation".to_string(),
                ..GateDecision::default()
            };
        };
        if self.host_excluded(&endpoint.host) {
            return GateDecision {
                host: endpoint.host.clone(),
                in_flight,
                unique_tier: endpoint.unique_tier,
                reason: "advisor maintenance window: the endpoint is held out; no restart"
                    .to_string(),
                ..GateDecision::default()
            };
        }
        let state = self.state();
        let healthy_peers: Vec<String> = self
            .config
            .endpoints
            .iter()
            .filter(|peer| {
                !peer.host.eq_ignore_ascii_case(host)
                    && peer.tier.eq_ignore_ascii_case(&endpoint.tier)
            })
            .filter(|peer| {
                state.served.get(&peer.host).is_some_and(|observation| {
                    observation.healthy && self.observation_fresh(observation)
                })
            })
            .map(|peer| peer.host.clone())
            .collect();
        let idle = in_flight == 0;
        let failover = !healthy_peers.is_empty();
        let reason = match (idle, failover) {
            (true, true) => "idle and covered by a healthy peer".to_string(),
            (false, _) => format!("{in_flight} request(s) in flight"),
            (true, false) => format!("no other healthy endpoint in tier `{}`", endpoint.tier),
        };
        GateDecision {
            host: endpoint.host.clone(),
            allow: idle && failover,
            idle,
            in_flight,
            failover,
            healthy_peers,
            unique_tier: endpoint.unique_tier,
            reason,
        }
    }

    /// Resolve a family alias (`qwen-latest`) to the provider profile of a
    /// healthy endpoint serving that family's newest live generation.
    /// Older generations serve when nothing newer is healthy. Profiles with
    /// weight 0 (held out of the pool) are skipped. See
    /// [`Self::resolve_alias_for`].
    pub fn resolve_alias(&self, requested: &str) -> Option<(ProviderProfile, String)> {
        self.resolve_alias_for(requested, None)
    }

    /// As [`Self::resolve_alias`], steered by the plan's routing hints:
    /// endpoints measured below the routing floor are skipped while another
    /// is usable, prefill-heavy prompts (`prompt_tokens` above
    /// `policy.prefill_heavy_prompt_tokens`) prefer endpoints with fast
    /// prompts, and equals share requests by their weight hints (weighted
    /// round robin).
    pub fn resolve_alias_for(
        &self,
        requested: &str,
        prompt_tokens: Option<u64>,
    ) -> Option<(ProviderProfile, String)> {
        let family = self.config.family_for_alias(requested)?;
        let state = self.state.read().ok()?;
        let routing_for = |host: &str| {
            state
                .plan
                .as_ref()
                .and_then(|plan| plan.host(host))
                .and_then(|entry| entry.routing.clone())
        };
        struct Candidate {
            generation: Generation,
            profile: ProviderProfile,
            served: String,
            usable: bool,
            prefill_ok: bool,
            weight: f64,
        }
        let mut candidates: Vec<Candidate> = Vec::new();
        for endpoint in self
            .config
            .endpoints
            .iter()
            .filter(|endpoint| endpoint.family == family.name)
        {
            let Some(profile) = self.profile_for(endpoint) else {
                continue;
            };
            if profile.weight <= 0.0 || self.profile_excluded(profile) {
                continue;
            }
            let Some(observation) = state.served.get(&endpoint.host) else {
                continue;
            };
            if !observation.healthy || !self.observation_fresh(observation) {
                continue;
            }
            let Some(generation) = observation.generation else {
                continue;
            };
            let served = observation
                .models
                .iter()
                .find(|model| parse_generation(&family.name, model) == Some(generation))
                .cloned()
                .unwrap_or_default();
            let routing = routing_for(&endpoint.host);
            candidates.push(Candidate {
                generation,
                profile: profile.clone(),
                served,
                usable: routing.as_ref().is_none_or(|routing| routing.usable),
                prefill_ok: routing
                    .as_ref()
                    .is_none_or(|routing| routing.prefill_heavy_ok),
                weight: routing
                    .as_ref()
                    .map(|routing| routing.weight_hint)
                    .filter(|weight| weight.is_finite() && *weight > 0.0)
                    .unwrap_or(1.0),
            });
        }
        // Unusable endpoints serve only when nothing else can.
        if candidates.iter().any(|candidate| candidate.usable) {
            candidates.retain(|candidate| candidate.usable);
        }
        let best = candidates
            .iter()
            .map(|candidate| candidate.generation)
            .max()?;
        candidates.retain(|candidate| candidate.generation == best);
        let prefill_heavy = prompt_tokens
            .is_some_and(|tokens| tokens > self.config.policy.prefill_heavy_prompt_tokens);
        if prefill_heavy && candidates.iter().any(|candidate| candidate.prefill_ok) {
            candidates.retain(|candidate| candidate.prefill_ok);
        }
        candidates.sort_by(|left, right| left.profile.name.cmp(&right.profile.name));
        // Weighted round robin: each endpoint gets slots in proportion to
        // its weight hint (at least one).
        let slots: Vec<usize> = candidates
            .iter()
            .map(|candidate| ((candidate.weight * 10.0).round() as usize).clamp(1, 10))
            .collect();
        let total: usize = slots.iter().sum();
        let mut slot = self.cursor.fetch_add(1, Ordering::Relaxed) % total.max(1);
        let mut index = 0;
        for (position, count) in slots.iter().enumerate() {
            if slot < *count {
                index = position;
                break;
            }
            slot -= count;
        }
        let chosen = candidates.swap_remove(index);
        Some((chosen.profile, chosen.served))
    }

    pub fn status_value(&self) -> Value {
        let state = self.state();
        let catalog_summary = state.catalog.as_ref().map(|catalog| {
            json!({
                "fetched_at": catalog.fetched_at,
                "source": catalog.source,
                "families": catalog.families.iter().map(|family| json!({
                    "family": family.family,
                    "newest": family.newest().map(|model| json!({
                        "id": model.id,
                        "alias": model.alias,
                        "generation": model.generation.map(|generation| generation.to_string()),
                        "params_b": model.params_b,
                        "active_params_b": model.active_params_b,
                        "architecture": model.architecture,
                        "gguf_repo": model.gguf.as_ref().map(|gguf| gguf.repo.clone()),
                        "quants": model.gguf.as_ref().map(|gguf| gguf.quants.iter().map(|quant| json!({
                            "quant": quant.quant,
                            "gib": super::bytes_to_gib(quant.total_bytes),
                        })).collect::<Vec<_>>()),
                    })),
                    "candidates": family.models.len(),
                    "skipped": family.skipped.len(),
                })).collect::<Vec<_>>(),
            })
        });
        json!({
            "enabled": self.config.enabled,
            "mode": self.config.mode,
            "generated_at": now_rfc3339(),
            "catalog": catalog_summary,
            "catalog_error": state.catalog_error,
            "plan": state.plan,
            "plan_published_id": state.plan_published_id,
            "publish_error": state.publish_error,
            "served": state.served,
            "statuses": state.statuses,
            // The file is the source of truth (other processes write it).
            "leases": self.leases_on_disk().unwrap_or_else(|| state.leases.clone()),
            "vendors": state.vendors.as_ref().map(|report| json!({
                "fetched_at": report.fetched_at,
                "sources": report.sources,
                "families": report.families.iter().take(self.config.vendor_discovery.show_top).collect::<Vec<_>>(),
            })),
            "vendors_error": state.vendors_error,
        })
    }

    pub fn prometheus(&self) -> String {
        let state = self.state();
        let mut out = String::new();
        out.push_str("# HELP gail_model_rotation_enabled Model rotation runtime enabled.\n");
        out.push_str("# TYPE gail_model_rotation_enabled gauge\n");
        out.push_str(&format!(
            "gail_model_rotation_enabled{{mode=\"{}\"}} 1\n",
            self.config.mode.as_str()
        ));
        out.push_str("# TYPE gail_model_rotation_catalog_ok gauge\n");
        out.push_str(&format!(
            "gail_model_rotation_catalog_ok {}\n",
            u8::from(state.catalog.is_some() && state.catalog_error.is_none())
        ));
        if let Some(polled) = state.catalog_polled_at_unix {
            out.push_str("# TYPE gail_model_rotation_catalog_age_seconds gauge\n");
            out.push_str(&format!(
                "gail_model_rotation_catalog_age_seconds {}\n",
                unix_now().saturating_sub(polled)
            ));
        }
        if let Some(plan) = &state.plan {
            out.push_str("# TYPE gail_model_rotation_latest_info gauge\n");
            for (family, model) in &plan.latest {
                out.push_str(&format!(
                    "gail_model_rotation_latest_info{{family=\"{}\",model=\"{}\"}} 1\n",
                    escape_label(family),
                    escape_label(model)
                ));
            }
            out.push_str("# TYPE gail_model_rotation_endpoint_desired_info gauge\n");
            out.push_str("# TYPE gail_model_rotation_endpoint_up_to_date gauge\n");
            for host in &plan.hosts {
                let desired_alias = host
                    .desired
                    .as_ref()
                    .map(|desired| desired.alias.clone())
                    .unwrap_or_default();
                let quant = host
                    .desired
                    .as_ref()
                    .map(|desired| desired.quant.clone())
                    .unwrap_or_default();
                out.push_str(&format!(
                    "gail_model_rotation_endpoint_desired_info{{host=\"{}\",action=\"{:?}\",desired=\"{}\",quant=\"{}\"}} 1\n",
                    escape_label(&host.host),
                    host.action,
                    escape_label(&desired_alias),
                    escape_label(&quant)
                ));
                let served = state.served.get(&host.host);
                let up_to_date = match &host.desired {
                    None => true,
                    Some(desired) => served.is_some_and(|observation| {
                        observation
                            .models
                            .iter()
                            .any(|model| model.eq_ignore_ascii_case(&desired.alias))
                    }),
                };
                out.push_str(&format!(
                    "gail_model_rotation_endpoint_up_to_date{{host=\"{}\"}} {}\n",
                    escape_label(&host.host),
                    u8::from(up_to_date)
                ));
            }
            out.push_str("# TYPE gail_model_rotation_endpoint_usable gauge\n");
            out.push_str("# TYPE gail_model_rotation_endpoint_routing_weight gauge\n");
            for host in &plan.hosts {
                if let Some(routing) = &host.routing {
                    out.push_str(&format!(
                        "gail_model_rotation_endpoint_usable{{host=\"{}\"}} {}\n",
                        escape_label(&host.host),
                        u8::from(routing.usable)
                    ));
                    out.push_str(&format!(
                        "gail_model_rotation_endpoint_routing_weight{{host=\"{}\"}} {}\n",
                        escape_label(&host.host),
                        routing.weight_hint
                    ));
                }
            }
            out.push_str("# TYPE gail_model_rotation_endpoint_blocked gauge\n");
            out.push_str("# TYPE gail_model_rotation_endpoint_action_items gauge\n");
            for host in &plan.hosts {
                out.push_str(&format!(
                    "gail_model_rotation_endpoint_blocked{{host=\"{}\",by=\"{}\"}} {}\n",
                    escape_label(&host.host),
                    escape_label(host.blocked_by.as_deref().unwrap_or("")),
                    u8::from(host.blocked_by.is_some())
                ));
                out.push_str(&format!(
                    "gail_model_rotation_endpoint_action_items{{host=\"{}\"}} {}\n",
                    escape_label(&host.host),
                    host.action_items.len()
                ));
            }
        }
        out.push_str("# TYPE gail_model_rotation_endpoint_served_generation gauge\n");
        for (host, observation) in &state.served {
            if let Some(generation) = observation.generation {
                out.push_str(&format!(
                    "gail_model_rotation_endpoint_served_generation{{host=\"{}\"}} {}\n",
                    escape_label(host),
                    generation.as_f64()
                ));
            }
        }
        out.push_str("# TYPE gail_model_rotation_endpoint_state_info gauge\n");
        for (host, status) in &state.statuses {
            out.push_str(&format!(
                "gail_model_rotation_endpoint_state_info{{host=\"{}\",state=\"{}\"}} 1\n",
                escape_label(host),
                escape_label(&status.state)
            ));
        }
        out
    }
}

fn escape_label(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model_rotation::{
        RotationMode,
        catalog::tests::{mock_hub, test_config},
        planner::PlanAction,
    };
    use wiremock::MockServer;

    fn profile(name: &str, host: &str, model: &str, weight: f64) -> ProviderProfile {
        ProviderProfile {
            name: name.to_string(),
            provider_type: "openai".to_string(),
            model: Some(model.to_string()),
            base_url: Some(format!("http://{host}:18080/v1")),
            host_group: Some(format!("native-{host}")),
            source: Some("ansible_llamacpp".to_string()),
            weight,
            ..ProviderProfile::default()
        }
    }

    fn endpoint(host: &str, tier: &str, ram_budget: f64, current: &str) -> RotationEndpointConfig {
        RotationEndpointConfig {
            host: host.to_string(),
            family: "qwen".to_string(),
            tier: tier.to_string(),
            ram_budget_gib: Some(ram_budget),
            disk_free_gib: 200.0,
            current_model: Some(current.to_string()),
            advisor: Some(crate::model_rotation::AdvisorRole::NotAdvisor),
            ..RotationEndpointConfig::default()
        }
    }

    fn runtime(base: &str, dir: &Path) -> Arc<ModelRotationRuntime> {
        runtime_with(base, dir, |_| {})
    }

    fn runtime_with(
        base: &str,
        dir: &Path,
        adjust: impl FnOnce(&mut ModelRotationConfig),
    ) -> Arc<ModelRotationRuntime> {
        let mut rotation = test_config(base);
        rotation.plan_path = dir.join("plan.json").display().to_string();
        rotation.status_dir = dir.join("status").display().to_string();
        rotation.catalog_cache_path = dir.join("catalog.json").display().to_string();
        rotation.lease_path = dir.join("leases.json").display().to_string();
        rotation.endpoints = vec![
            endpoint("qc00", "cpu", 33.0, "qwen3.5:9b"),
            endpoint("qc02", "cpu", 19.0, "qwen3.5:9b"),
            endpoint("n1sdp", "deep", 30.0, "qwen3.8:27b"),
        ];
        rotation.endpoints[2].unique_tier = true;
        adjust(&mut rotation);
        let mut providers = vec![
            profile("LlamaCppQC00", "qc00", "qwen3.5:9b", 0.05),
            profile("LlamaCppQC02", "qc02", "qwen3.5:9b", 0.05),
            profile("LlamaCppN1SDP", "n1sdp", "qwen3.8:27b", 0.2),
        ];
        let mut trained = profile("GailTrainedQC00", "qc00", "gail-inhouse:latest", 0.25);
        trained.source = Some("ansible_llamacpp_trained".to_string());
        providers.insert(0, trained);
        let config = GailConfig {
            model_rotation: rotation,
            providers,
            ..GailConfig::default()
        };
        ModelRotationRuntime::new(&config)
    }

    /// The proof that Gail rotates automatically: a newer release on the Hub
    /// changes the published plan with no configuration change.
    #[tokio::test]
    async fn a_new_release_rotates_the_plan_without_config_changes() {
        let dir = tempfile::tempdir().unwrap();
        let hub_today = MockServer::start().await;
        mock_hub(&hub_today, false).await;
        let runtime = runtime(&hub_today.uri(), dir.path());
        let hub = HubClient::new(&hub_today.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        runtime.refresh_catalog(&hub).await;
        let first = runtime.replan_and_publish().unwrap();
        assert_eq!(first.mode, RotationMode::PlanOnly);
        assert_eq!(first.latest.get("qwen").unwrap(), "Qwen/Qwen4-35B-A3B");
        let qc00 = first.host("qc00").unwrap();
        assert_eq!(qc00.action, PlanAction::Rotate);
        assert_eq!(qc00.desired.as_ref().unwrap().alias, "qwen4:35b-a3b");
        assert_eq!(qc00.desired.as_ref().unwrap().quant, "Q4_K_M");
        assert_eq!(qc00.profile, None);
        // Qwen4 does not fit qc02's 19 GiB: the newest generation that does
        // (still newer than its 9B) is planned.
        let qc02 = first.host("qc02").unwrap();
        assert_eq!(qc02.action, PlanAction::Rotate);
        assert_eq!(qc02.desired.as_ref().unwrap().alias, "qwen3.8:27b");
        let on_disk: RotationPlan =
            serde_json::from_slice(&fs::read(dir.path().join("plan.json")).unwrap()).unwrap();
        assert_eq!(
            on_disk.plan_id, first.plan_id,
            "plan published to plan_path"
        );

        // Months later the Hub lists Qwen5: same runtime, same config.
        let hub_later = MockServer::start().await;
        mock_hub(&hub_later, true).await;
        let hub = HubClient::new(&hub_later.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        runtime.refresh_catalog(&hub).await;
        let second = runtime.replan_and_publish().unwrap();
        assert_ne!(second.plan_id, first.plan_id);
        assert_eq!(second.latest.get("qwen").unwrap(), "Qwen/Qwen5-14B-A2B");
        let qc02 = second.host("qc02").unwrap();
        assert_eq!(qc02.action, PlanAction::Rotate);
        assert_eq!(
            qc02.desired.as_ref().unwrap().alias,
            "qwen5:14b-a2b",
            "Qwen5 fits where Qwen4 did not"
        );
        let on_disk: RotationPlan =
            serde_json::from_slice(&fs::read(dir.path().join("plan.json")).unwrap()).unwrap();
        assert_eq!(on_disk.plan_id, second.plan_id);
    }

    #[tokio::test]
    async fn hub_outage_keeps_the_last_good_catalog() {
        let dir = tempfile::tempdir().unwrap();
        let hub_up = MockServer::start().await;
        mock_hub(&hub_up, false).await;
        let runtime = runtime(&hub_up.uri(), dir.path());
        let hub = HubClient::new(&hub_up.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        runtime.refresh_catalog(&hub).await;
        let down = MockServer::start().await; // no mocks: every call 404s
        let hub = HubClient::new(&down.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        runtime.refresh_catalog(&hub).await;
        let state = runtime.state();
        assert!(state.catalog_error.is_some());
        assert_eq!(
            state
                .catalog
                .unwrap()
                .family("qwen")
                .unwrap()
                .newest()
                .unwrap()
                .id,
            "Qwen/Qwen4-35B-A3B"
        );
        // A restarted Gail starts from the cached catalog.
        let restarted = super::tests::runtime(&down.uri(), dir.path());
        restarted.load_catalog_cache();
        assert!(restarted.state().catalog.is_some());
    }

    /// Vendor discovery end to end: ranked by family downloads, the top
    /// eligible families join the catalog as challengers, at most one fetch
    /// a day, a failed fetch keeps the last good list, and the plan's
    /// comparison rows carry the family totals.
    #[tokio::test]
    async fn vendor_discovery_nominates_challengers_and_keeps_the_last_good_list() {
        use crate::model_rotation::vendors::tests::{hub_listing_released, ollama, ollama_html};
        use wiremock::{
            Mock, ResponseTemplate,
            matchers::{method, path, query_param},
        };
        let dir = tempfile::tempdir().unwrap();
        let hub = MockServer::start().await;
        mock_hub(&hub, false).await;
        let released =
            crate::model_rotation::format_unix_rfc3339(unix_now().saturating_sub(30 * 86_400));
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .and(query_param("pipeline_tag", "text-generation"))
            .and(query_param("sort", "downloads"))
            .respond_with(ResponseTemplate::new(200).set_body_json(hub_listing_released(&released)))
            .mount(&hub)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .and(query_param("filter", "gguf"))
            .and(query_param("sort", "downloads"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!([])))
            .mount(&hub)
            .await;
        Mock::given(method("GET"))
            .and(path("/library"))
            .respond_with(ResponseTemplate::new(200).set_body_string(ollama_html(&ollama())))
            .mount(&hub)
            .await;
        let cache = dir.path().join("vendors.json");
        let base = hub.uri();
        let configure = |rotation: &mut ModelRotationConfig| {
            rotation.vendor_discovery.cache_path = cache.display().to_string();
            rotation.vendor_discovery.ollama_base = base.clone();
        };
        let runtime = runtime_with(&hub.uri(), dir.path(), configure);
        let client = HubClient::new(&hub.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        runtime.refresh_vendors_if_due(&client).await;
        let state = runtime.state();
        assert_eq!(state.vendors_error, None);
        let report = state.vendors.expect("ranked");
        let nominated: Vec<&str> = report
            .families
            .iter()
            .filter(|family| family.nominated)
            .map(|family| family.family.as_str())
            .collect();
        assert_eq!(nominated.len(), 2, "{nominated:?}");
        assert!(nominated.contains(&"gpt-oss") && nominated.contains(&"mistral"));
        assert_eq!(report.family("qwen").unwrap().rank, 1);
        assert!(cache.exists(), "cached for restarts");
        let effective = runtime.effective_config();
        let gpt_oss = effective
            .family("gpt-oss")
            .expect("challenger in the catalog config");
        assert!(gpt_oss.discovered && gpt_oss.require_sha256);
        assert!(
            effective.family("gemma").is_none(),
            "flagged licence, never nominated"
        );

        // Within a day: no second fetch.
        let library_fetches = || async {
            hub.received_requests()
                .await
                .unwrap()
                .iter()
                .filter(|request| request.url.path() == "/library")
                .count()
        };
        runtime.refresh_vendors_if_due(&client).await;
        assert_eq!(library_fetches().await, 1);

        // A day later the sites are down: the last good list stays.
        runtime.state.write().unwrap().vendors_polled_at_unix = Some(0);
        let down = MockServer::start().await;
        let down_client = HubClient::new(&down.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        runtime.refresh_vendors_if_due(&down_client).await;
        let state = runtime.state();
        assert!(state.vendors_error.is_some());
        assert_eq!(state.vendors.as_ref(), Some(&report));

        // The catalog fetches the challengers (their Hub calls fail here:
        // listed empty, the configured family unaffected), and the plan
        // shows the family totals.
        runtime.refresh_catalog(&client).await;
        let state = runtime.state();
        assert_eq!(state.catalog_error, None);
        let catalog = state.catalog.unwrap();
        assert!(catalog.family("qwen").unwrap().newest().is_some());
        assert!(catalog.family("gpt-oss").unwrap().models.is_empty());
        let plan = runtime.replan_and_publish().unwrap();
        assert!(!plan.vendors.is_empty());
        assert_eq!(
            plan.vendors_fetched_at.as_deref(),
            Some(report.fetched_at.as_str())
        );
        let qc00 = plan.host("qc00").unwrap();
        assert_eq!(qc00.action, PlanAction::Rotate);
        assert_eq!(
            qc00.family, "qwen",
            "challengers never switch the family by downloads"
        );
        let current = qc00
            .comparison
            .iter()
            .find(|row| row.role == "current")
            .unwrap();
        assert_eq!(current.family_downloads.as_ref().unwrap().rank, 1);
        let challenger = qc00
            .comparison
            .iter()
            .find(|row| row.family == "gpt-oss")
            .unwrap();
        assert!(challenger.family_downloads.as_ref().unwrap().eligible);
        assert!(
            challenger
                .family_downloads
                .as_ref()
                .unwrap()
                .hf_downloads_30d
                > 0
        );
        assert!(plan.notes.iter().any(|note| note.contains("gemma (gemma)")));

        // A restarted Gail starts from the cache and does not refetch.
        let restarted = runtime_with(&hub.uri(), dir.path(), configure);
        restarted.load_vendor_cache();
        assert_eq!(restarted.state().vendors.as_ref(), Some(&report));
        restarted.refresh_vendors_if_due(&client).await;
        assert_eq!(library_fetches().await, 1);
    }

    #[test]
    fn gate_requires_idle_and_a_healthy_peer_in_the_tier() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        let closed = runtime.gate("qc00", 0);
        assert!(!closed.allow && !closed.failover);
        runtime.set_served("qc02", &["qwen3.5:9b"], true);
        let open = runtime.gate("qc00", 0);
        assert!(open.allow, "{open:?}");
        assert_eq!(open.healthy_peers, vec!["qc02".to_string()]);
        let busy = runtime.gate("qc00", 2);
        assert!(!busy.allow && !busy.idle);
        // n1sdp is alone in its tier: never covered.
        runtime.set_served("qc00", &["qwen3.5:9b"], true);
        let unique = runtime.gate("n1sdp", 0);
        assert!(!unique.failover && unique.unique_tier);
    }

    #[tokio::test]
    async fn an_advisor_maintenance_window_holds_the_host_out_of_rotation() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        runtime.set_served("qc00", &["qwen4:35b-a3b"], true);
        runtime.set_served("qc02", &["qwen3.5:9b"], true);
        runtime.set_served("n1sdp", &["qwen3.8:27b"], true);
        assert_eq!(
            runtime.resolve_alias("qwen-latest").unwrap().0.name,
            "LlamaCppQC00"
        );
        assert!(runtime.gate("qc00", 0).allow);

        runtime.set_exclusion(Arc::new(|profile: &ProviderProfile| {
            profile.name == "LlamaCppQC00"
        }));
        assert!(runtime.host_excluded("QC00"));
        assert!(!runtime.host_excluded("qc02"));
        // Alias routing falls back to the newest generation still serving.
        assert_eq!(
            runtime.resolve_alias("qwen-latest").unwrap().0.name,
            "LlamaCppN1SDP"
        );
        // No restart, canary or swap on the host meanwhile.
        let gate = runtime.gate("qc00", 0);
        assert!(!gate.allow, "{gate:?}");
        assert!(
            gate.reason.contains("advisor maintenance"),
            "{}",
            gate.reason
        );
        let lease = runtime
            .acquire_lease(Some("model-rotator-qc00"), "qc00", "canary")
            .unwrap();
        assert!(!lease.granted && !lease.refused, "{lease:?}");
        assert!(
            lease.reason.contains("advisor maintenance"),
            "{}",
            lease.reason
        );
        // A status report taken while the server is stopped is not applied.
        assert_eq!(
            runtime
                .accept_status(
                    Some("model-rotator-qc00"),
                    reported("qc00", 6.0, 20.0, 10.0)
                )
                .unwrap(),
            "qc00"
        );
        assert!(!dir.path().join("status/qc00.json").exists());
        assert!(!runtime.state().statuses.contains_key("qc00"));
        // Probes skip held-out hosts and keep their last observation (every
        // host is held out here, so the test sends nothing).
        runtime.set_exclusion(Arc::new(|_: &ProviderProfile| true));
        let before = runtime.state().served;
        runtime.probe_endpoints().await;
        let after = runtime.state().served;
        for host in ["qc00", "qc02", "n1sdp"] {
            assert_eq!(
                after[host].observed_at_unix, before[host].observed_at_unix,
                "{host} was probed"
            );
            assert!(after[host].healthy, "{host}: last observation kept");
        }
    }

    #[test]
    fn alias_routes_to_the_newest_live_generation_and_falls_back() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        assert!(
            runtime.resolve_alias("qwen-latest").is_none(),
            "nothing observed yet"
        );
        runtime.set_served("qc00", &["qwen3.5:9b"], true);
        runtime.set_served("qc02", &["qwen3.5:9b"], true);
        runtime.set_served("n1sdp", &["qwen3.8:27b"], true);
        let (profile, served) = runtime.resolve_alias("qwen-latest").unwrap();
        assert_eq!(profile.name, "LlamaCppN1SDP");
        assert_eq!(served, "qwen3.8:27b");
        // qc00 rotates to Qwen4: the alias follows without a config change,
        // and never picks the trained profile that shares qc00's host group.
        runtime.set_served("qc00", &["qwen4:35b-a3b"], true);
        for _ in 0..4 {
            let (profile, served) = runtime.resolve_alias("QWEN").unwrap();
            assert_eq!(profile.name, "LlamaCppQC00");
            assert_eq!(served, "qwen4:35b-a3b");
        }
        // qc00 goes unhealthy: fall back to the next generation down.
        runtime.set_served("qc00", &["qwen4:35b-a3b"], false);
        assert_eq!(
            runtime.resolve_alias("qwen-latest").unwrap().0.name,
            "LlamaCppN1SDP"
        );
        assert!(runtime.resolve_alias("gail-auto").is_none());
    }

    #[test]
    fn status_and_metrics_render() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        runtime.set_catalog(crate::model_rotation::planner::tests::qwen4_catalog());
        runtime.set_served("qc00", &["qwen3.5:9b"], true);
        runtime.replan_and_publish();
        let status = runtime.status_value();
        assert_eq!(status["plan"]["latest"]["qwen"], "Qwen/Qwen4-35B-A3B");
        let metrics = runtime.prometheus();
        assert!(metrics.contains(
            "gail_model_rotation_latest_info{family=\"qwen\",model=\"Qwen/Qwen4-35B-A3B\"} 1"
        ));
        assert!(metrics.contains("gail_model_rotation_endpoint_up_to_date{host=\"qc00\"} 0"));
        assert!(
            metrics.contains("gail_model_rotation_endpoint_served_generation{host=\"qc00\"} 3.5")
        );
    }

    fn reported(host: &str, generation_tps: f64, prompt_tps: f64, available: f64) -> HostStatus {
        use crate::model_rotation::facts::{HostFacts, ServedFacts, StorageFacts};
        HostStatus {
            schema: STATUS_SCHEMA.to_string(),
            host: host.to_string(),
            state: "keep".to_string(),
            updated_at: now_rfc3339(),
            facts: Some(HostFacts {
                measured_at_unix: unix_now(),
                mem_total_gib: Some(125.7),
                mem_available_gib: Some(available),
                disk_free_gib: Some(300.0),
                storage: StorageFacts {
                    class: crate::model_rotation::StorageClass::Nvme,
                    ..StorageFacts::default()
                },
                current: Some(ServedFacts {
                    rss_gib: Some(6.0),
                    generation_tps: Some(generation_tps),
                    prompt_tps: Some(prompt_tps),
                    ..ServedFacts::default()
                }),
                ..HostFacts::default()
            }),
            ..HostStatus::default()
        }
    }

    #[test]
    fn executor_reports_are_validated_persisted_and_planned_from() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        runtime.set_catalog(crate::model_rotation::planner::tests::qwen4_catalog());
        let before = runtime.replan_and_publish().unwrap();
        assert_eq!(
            before.host("qc02").unwrap().desired.as_ref().unwrap().alias,
            "qwen3.8:27b"
        );
        // qc02 reports 100 GiB available: its configured 19 GiB budget is a
        // cap, so a live report cannot raise it...
        let host = runtime
            .accept_status(
                Some("model-rotator-qc02"),
                reported("QC02", 6.0, 20.0, 100.0),
            )
            .unwrap();
        assert_eq!(host, "qc02");
        assert!(dir.path().join("status/qc02.json").exists(), "persisted");
        let capped = runtime.replan_and_publish().unwrap();
        let qc02 = capped.host("qc02").unwrap();
        assert_eq!(qc02.budget.ram_gib, 19.0);
        assert_eq!(qc02.budget.basis.ram, planner::Basis::Measured);
        // ...but it does lower it when the host has less than configured.
        runtime
            .accept_status(
                Some("model-rotator-qc00"),
                reported("qc00", 6.0, 20.0, 10.0),
            )
            .unwrap();
        let lowered = runtime.replan_and_publish().unwrap();
        assert_eq!(lowered.host("qc00").unwrap().budget.ram_gib, 12.0);
        // A file read keeps the report (same content on disk).
        runtime.read_statuses();
        assert!(runtime.state().statuses.contains_key("qc00"));
        // Unknown hosts, foreign hosts for a bound token, other schemas.
        assert!(
            runtime
                .accept_status(None, reported("qc09", 1.0, 1.0, 1.0))
                .is_err()
        );
        assert!(
            runtime
                .accept_status(Some("model-rotator-qc00"), reported("qc02", 1.0, 1.0, 1.0))
                .is_err()
        );
        let mut old = reported("qc02", 1.0, 1.0, 1.0);
        old.schema = "gail.model-rotation.status/v0".to_string();
        assert!(
            runtime
                .accept_status(Some("model-rotator-qc02"), old)
                .is_err()
        );
        // Unbound or shared tokens never report for a host.
        for client in [None, Some("test"), Some("model-rotator-")] {
            assert!(
                runtime
                    .accept_status(client, reported("qc02", 1.0, 1.0, 1.0))
                    .is_err(),
                "{client:?}"
            );
        }
    }

    /// Finding 9: after a restart the first plan (a GET or a report before
    /// the first tick) is made with the status files, not without them.
    #[test]
    fn statuses_are_loaded_before_the_first_plan() {
        let dir = tempfile::tempdir().unwrap();
        let first = runtime("http://127.0.0.1:9", dir.path());
        first.set_catalog(crate::model_rotation::planner::tests::qwen4_catalog());
        first
            .accept_status(
                Some("model-rotator-qc00"),
                reported("qc00", 6.0, 20.0, 10.0),
            )
            .unwrap();
        // A restarted Gail: nothing in memory, no tick yet.
        let restarted = runtime("http://127.0.0.1:9", dir.path());
        restarted.set_catalog(crate::model_rotation::planner::tests::qwen4_catalog());
        let plan = restarted.replan_and_publish().unwrap();
        let qc00 = plan.host("qc00").unwrap();
        assert_eq!(qc00.budget.basis.ram, planner::Basis::Measured);
        assert_eq!(qc00.budget.ram_gib, 12.0);
        // A report from another host first also sees qc00's file.
        let restarted = runtime("http://127.0.0.1:9", dir.path());
        restarted.set_catalog(crate::model_rotation::planner::tests::qwen4_catalog());
        restarted
            .accept_status(
                Some("model-rotator-qc02"),
                reported("qc02", 6.0, 20.0, 100.0),
            )
            .unwrap();
        let plan = restarted.replan_and_publish().unwrap();
        assert_eq!(plan.host("qc00").unwrap().budget.ram_gib, 12.0);
    }

    /// Made-routine finding c: at most one host per tier rotates at a time
    /// and the big advisor never with another advisor host; leases persist
    /// across restarts and need the host's own token.
    #[test]
    fn leases_keep_tiers_and_the_advisor_pool_covered() {
        use crate::model_rotation::AdvisorRole;
        let dir = tempfile::tempdir().unwrap();
        let roles = |rotation: &mut ModelRotationConfig| {
            rotation.policy.lease.max_concurrent = 4;
            rotation.endpoints[0].advisor = Some(AdvisorRole::Member); // qc00
            rotation.endpoints[2].advisor = Some(AdvisorRole::Primary); // n1sdp
        };
        let first = runtime_with("http://127.0.0.1:9", dir.path(), roles);
        let take = |runtime: &ModelRotationRuntime, host: &str| {
            runtime
                .acquire_lease(Some(&format!("model-rotator-{host}")), host, "canary")
                .unwrap()
        };
        assert!(take(&first, "qc00").granted);
        let same_tier = take(&first, "qc02");
        assert!(!same_tier.granted);
        assert_eq!(same_tier.holders, vec!["qc00".to_string()]);
        assert!(
            same_tier.reason.contains("same tier"),
            "{}",
            same_tier.reason
        );
        let advisor = take(&first, "n1sdp");
        assert!(
            !advisor.granted,
            "the big advisor waits for qc00 (an advisor)"
        );
        assert!(advisor.reason.contains("advisor"), "{}", advisor.reason);
        assert!(take(&first, "qc00").granted, "the holder renews");
        // Other tokens cannot take or give back a host's lease.
        assert!(
            first
                .acquire_lease(Some("model-rotator-qc00"), "qc02", "swap")
                .is_err()
        );
        assert!(first.acquire_lease(Some("test"), "qc02", "swap").is_err());
        assert!(
            first
                .release_lease(Some("model-rotator-qc02"), "qc00")
                .is_err()
        );
        // Persisted: a restarted Gail still sees qc00's lease.
        let restarted = runtime_with("http://127.0.0.1:9", dir.path(), roles);
        assert!(!take(&restarted, "qc02").granted);
        assert!(
            restarted
                .release_lease(Some("model-rotator-qc00"), "qc00")
                .unwrap()
        );
        assert!(take(&restarted, "n1sdp").granted);
        assert!(
            !take(&restarted, "qc00").granted,
            "advisor with the big advisor"
        );
        assert!(
            take(&restarted, "qc02").granted,
            "not an advisor, other tier"
        );
        // The default allows one host at a time, whatever the tiers.
        let dir = tempfile::tempdir().unwrap();
        let single = runtime("http://127.0.0.1:9", dir.path());
        assert!(take(&single, "qc02").granted);
        let full = take(&single, "n1sdp");
        assert!(!full.granted);
        assert!(full.reason.contains("limit"), "{}", full.reason);
        // Expired leases are dropped.
        let expired = RotationLease {
            host: "qc02".to_string(),
            tier: "cpu".to_string(),
            expires_at_unix: 1,
            ..RotationLease::default()
        };
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join("leases.json"),
            serde_json::to_vec(&BTreeMap::from([("qc02".to_string(), expired)])).unwrap(),
        )
        .unwrap();
        let after_expiry = runtime("http://127.0.0.1:9", dir.path());
        assert!(take(&after_expiry, "qc00").granted);
    }

    fn take(runtime: &ModelRotationRuntime, host: &str) -> LeaseDecision {
        runtime
            .acquire_lease(Some(&format!("model-rotator-{host}")), host, "canary")
            .unwrap()
    }

    /// Round 2, item 3: a report means the run is over, so it ends the
    /// host's lease even when the run died before releasing it.
    #[test]
    fn a_report_ends_the_hosts_lease() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        assert!(take(&runtime, "qc00").granted);
        assert!(!take(&runtime, "qc02").granted, "one at a time");
        // A crashed run never released it; the next run (or a Keep) reports.
        runtime
            .accept_status(
                Some("model-rotator-qc00"),
                reported("qc00", 6.0, 20.0, 10.0),
            )
            .unwrap();
        assert!(take(&runtime, "qc02").granted);
        let on_disk: BTreeMap<String, RotationLease> =
            serde_json::from_slice(&fs::read(dir.path().join("leases.json")).unwrap()).unwrap();
        assert_eq!(on_disk.keys().collect::<Vec<_>>(), vec!["qc02"]);
        // Another host's report leaves it alone.
        runtime
            .accept_status(
                Some("model-rotator-qc00"),
                reported("qc00", 6.0, 20.0, 10.0),
            )
            .unwrap();
        assert!(!take(&runtime, "n1sdp").granted);
        // The TTL is short (renewed while held), never hours by default.
        assert_eq!(
            ModelRotationConfig::default().policy.lease.ttl_seconds,
            20 * 60
        );
    }

    /// Round 2, item 4: the lease file is the source of truth, read and
    /// written under a file lock, so two Gail processes sharing it never
    /// grant conflicting leases (each would otherwise keep its own map).
    #[test]
    fn processes_sharing_the_lease_file_never_grant_conflicting_leases() {
        let dir = tempfile::tempdir().unwrap();
        let a = runtime("http://127.0.0.1:9", dir.path());
        let b = runtime("http://127.0.0.1:9", dir.path());
        // b has read (and cached) the file before a's grant.
        assert!(take(&b, "n1sdp").granted);
        assert!(
            b.release_lease(Some("model-rotator-n1sdp"), "n1sdp")
                .unwrap()
        );
        assert!(take(&a, "qc00").granted);
        let refused = take(&b, "qc02");
        assert!(!refused.granted, "b sees a's lease");
        assert_eq!(refused.holders, vec!["qc00".to_string()]);
        // b can end a's lease for qc00's own token; a then sees it gone.
        assert!(b.release_lease(Some("model-rotator-qc00"), "qc00").unwrap());
        assert!(take(&a, "qc02").granted);
        assert!(!take(&b, "qc00").granted);
        // Each one's status shows the file, not its own last view.
        let leases = |runtime: &ModelRotationRuntime| {
            runtime.status_value()["leases"]
                .as_object()
                .unwrap()
                .keys()
                .cloned()
                .collect::<Vec<_>>()
        };
        assert_eq!(leases(&a), vec!["qc02"]);
        assert_eq!(leases(&b), vec!["qc02"]);
        // Grants from many threads at once: exactly one wins.
        let dir = tempfile::tempdir().unwrap();
        let runtimes: Vec<_> = (0..3)
            .map(|_| runtime("http://127.0.0.1:9", dir.path()))
            .collect();
        let granted: usize = std::thread::scope(|scope| {
            let handles: Vec<_> = runtimes
                .iter()
                .zip(["qc00", "qc02", "n1sdp"])
                .map(|(runtime, host)| scope.spawn(move || take(runtime, host).granted))
                .collect();
            handles
                .into_iter()
                .map(|handle| usize::from(handle.join().unwrap()))
                .sum()
        });
        assert_eq!(granted, 1);
    }

    /// Round 2, item 4: a lease that cannot be recorded is not granted, and
    /// an unreadable lease file grants nothing.
    #[test]
    fn an_unrecorded_lease_is_never_granted() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("not-a-dir"), b"x").unwrap();
        let unwritable = runtime_with("http://127.0.0.1:9", dir.path(), |rotation| {
            rotation.lease_path = dir
                .path()
                .join("not-a-dir/leases.json")
                .display()
                .to_string();
        });
        let decision = take(&unwritable, "qc00");
        assert!(!decision.granted && !decision.refused);
        assert!(decision.holders.is_empty());
        assert!(
            decision.reason.contains("not recorded"),
            "{}",
            decision.reason
        );
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("leases.json"), b"{ truncated").unwrap();
        let corrupt = runtime("http://127.0.0.1:9", dir.path());
        let decision = take(&corrupt, "qc00");
        assert!(!decision.granted);
        assert!(
            decision.reason.contains("unreadable"),
            "{}",
            decision.reason
        );
        assert!(
            corrupt
                .release_lease(Some("model-rotator-qc00"), "qc00")
                .is_err(),
            "nothing is overwritten"
        );
        assert_eq!(
            fs::read(dir.path().join("leases.json")).unwrap(),
            b"{ truncated"
        );
    }

    /// Final round, item 1: an unreadable lease file (NUL bytes after a
    /// crash) grants nothing while it may hold a live lease; once it is
    /// older than the TTL it is moved aside and treated as empty.
    #[test]
    fn an_old_unreadable_lease_file_is_moved_aside() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("leases.json");
        fs::write(&path, [0u8; 64]).unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        let fresh = take(&runtime, "qc00");
        assert!(!fresh.granted, "it may still hold a live lease");
        assert!(fresh.reason.contains("unreadable"), "{}", fresh.reason);
        let ttl = runtime.config.policy.lease.ttl_seconds;
        fs::File::options()
            .write(true)
            .open(&path)
            .unwrap()
            .set_modified(std::time::SystemTime::now() - Duration::from_secs(ttl + 60))
            .unwrap();
        let decision = take(&runtime, "qc00");
        assert!(decision.granted, "{}", decision.reason);
        let aside: Vec<PathBuf> = fs::read_dir(dir.path())
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("leases.json.unreadable-")
            })
            .collect();
        assert_eq!(aside.len(), 1);
        assert_eq!(
            fs::read(&aside[0]).unwrap(),
            vec![0u8; 64],
            "kept for a look"
        );
        let now: BTreeMap<String, RotationLease> =
            serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        assert!(now.contains_key("qc00"));
    }

    /// Round 2, item 5: an endpoint without an `advisor` role refuses every
    /// lease, so canary and rotate cannot start until swarmhpc sets them.
    #[test]
    fn unset_advisor_roles_refuse_every_lease() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime_with("http://127.0.0.1:9", dir.path(), |rotation| {
            rotation.endpoints[1].advisor = None;
        });
        for host in ["qc00", "qc02", "n1sdp"] {
            let decision = take(&runtime, host);
            assert!(!decision.granted && decision.refused, "{host}");
            assert!(decision.reason.contains("qc02"), "{}", decision.reason);
        }
        assert!(!dir.path().join("leases.json").exists());
    }

    /// Round 2, item 4: the lease file and vendor cache default next to
    /// `status_dir` (the persistent volume), never to a path the container
    /// may not mount.
    #[test]
    fn state_files_default_next_to_the_status_dir() {
        let mut rotation = ModelRotationConfig {
            status_dir: "/app/data/model-rotation/status".to_string(),
            ..ModelRotationConfig::default()
        };
        assert!(rotation.lease_path.is_empty());
        assert!(rotation.vendor_discovery.cache_path.is_empty());
        rotation.normalize().unwrap();
        assert_eq!(rotation.lease_path, "/app/data/model-rotation/leases.json");
        assert_eq!(
            rotation.vendor_discovery.cache_path,
            "/app/data/model-rotation/vendors.json"
        );
        // Explicit paths are kept.
        let mut rotation = ModelRotationConfig {
            lease_path: "/srv/x/leases.json".to_string(),
            ..ModelRotationConfig::default()
        };
        rotation.normalize().unwrap();
        assert_eq!(rotation.lease_path, "/srv/x/leases.json");
    }

    #[test]
    fn alias_routing_follows_measured_speed() {
        let dir = tempfile::tempdir().unwrap();
        let runtime = runtime("http://127.0.0.1:9", dir.path());
        runtime.set_catalog(crate::model_rotation::planner::tests::qwen4_catalog());
        runtime
            .accept_status(
                Some("model-rotator-qc00"),
                reported("qc00", 0.2, 100.0, 30.0),
            )
            .unwrap();
        runtime
            .accept_status(
                Some("model-rotator-qc02"),
                reported("qc02", 6.0, 20.0, 30.0),
            )
            .unwrap();
        runtime
            .accept_status(
                Some("model-rotator-n1sdp"),
                reported("n1sdp", 28.0, 180.0, 30.0),
            )
            .unwrap();
        let plan = runtime.replan_and_publish().unwrap();
        assert!(!plan.host("qc00").unwrap().routing.as_ref().unwrap().usable);
        for host in ["qc00", "qc02", "n1sdp"] {
            runtime.set_served(host, &["qwen4:35b-a3b"], true);
        }
        let mut counts: BTreeMap<String, usize> = BTreeMap::new();
        for _ in 0..16 {
            let (profile, _) = runtime.resolve_alias_for("qwen-latest", None).unwrap();
            *counts.entry(profile.name).or_default() += 1;
        }
        assert_eq!(counts.get("LlamaCppQC00"), None, "below the floor");
        assert_eq!(counts.get("LlamaCppN1SDP"), Some(&10));
        assert_eq!(counts.get("LlamaCppQC02"), Some(&6));
        // Long prompts go where prompts are fast.
        for _ in 0..4 {
            let (profile, _) = runtime
                .resolve_alias_for("qwen-latest", Some(5_000))
                .unwrap();
            assert_eq!(profile.name, "LlamaCppN1SDP");
        }
        // An unusable endpoint still serves when it is all there is.
        runtime.set_served("qc02", &["qwen4:35b-a3b"], false);
        runtime.set_served("n1sdp", &["qwen4:35b-a3b"], false);
        assert_eq!(
            runtime.resolve_alias("qwen-latest").unwrap().0.name,
            "LlamaCppQC00"
        );
        let metrics = runtime.prometheus();
        assert!(metrics.contains("gail_model_rotation_endpoint_usable{host=\"qc00\"} 0"));
        assert!(metrics.contains("gail_model_rotation_endpoint_routing_weight{host=\"qc02\"} 0.6"));
    }
}
