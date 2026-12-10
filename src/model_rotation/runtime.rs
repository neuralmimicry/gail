//! Serve-side runtime: periodic discovery, endpoint probes, plan publishing,
//! the quiet/failover gate, family-alias routing and metrics.

use std::{
    collections::BTreeMap,
    fs,
    path::Path,
    sync::{
        Arc, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use reqwest::Client;
use serde::Serialize;
use serde_json::{Value, json};

use super::{
    Generation, ModelRotationConfig, RotationEndpointConfig,
    catalog::{self, Catalog, HubClient},
    executor::{GateDecision, HostStatus},
    now_rfc3339, parse_generation,
    planner::{self, RotationPlan},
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
}

pub struct ModelRotationRuntime {
    config: ModelRotationConfig,
    providers: Vec<ProviderProfile>,
    client: Client,
    state: RwLock<RuntimeState>,
    cursor: AtomicUsize,
}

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
        })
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

    /// Start the background loop (serve role).
    pub fn spawn(self: &Arc<Self>) {
        let runtime = self.clone();
        tokio::spawn(async move {
            runtime.load_catalog_cache();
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
        match catalog::fetch_catalog_with(hub, &self.config).await {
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
        let Ok(entries) = fs::read_dir(&self.config.status_dir) else {
            return;
        };
        let mut statuses = BTreeMap::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
                continue;
            }
            if let Ok(raw) = fs::read(&path)
                && let Ok(status) = serde_json::from_slice::<HostStatus>(&raw)
            {
                statuses.insert(status.host.clone(), status);
            }
        }
        if let Ok(mut state) = self.state.write() {
            state.statuses = statuses;
        }
    }

    /// Measured resident GiB per (repo, quant), from passed canaries; the
    /// largest report wins.
    fn measured_from_statuses(
        statuses: &BTreeMap<String, HostStatus>,
    ) -> BTreeMap<(String, String), f64> {
        let mut measured: BTreeMap<(String, String), f64> = BTreeMap::new();
        for status in statuses.values() {
            let (Some(repo), Some(quant), Some(canary)) =
                (&status.desired_repo, &status.desired_quant, &status.canary)
            else {
                continue;
            };
            if !canary.passed {
                continue;
            }
            if let Some(resident) = canary.resident_gib.filter(|value| *value > 0.0) {
                let slot = measured.entry((repo.clone(), quant.clone())).or_insert(0.0);
                *slot = slot.max(resident);
            }
        }
        measured
    }

    /// Recompute the plan; write it when its content changed.
    pub fn replan_and_publish(&self) -> Option<RotationPlan> {
        let (catalog, statuses, published) = {
            let state = self.state.read().ok()?;
            (
                state.catalog.clone(),
                state.statuses.clone(),
                state.plan_published_id.clone(),
            )
        };
        let measured = Self::measured_from_statuses(&statuses);
        let plan = planner::plan(&self.config, catalog.as_ref(), &measured);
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
    /// healthy endpoint serving that family's newest live generation,
    /// rotating between equals. Older generations serve when nothing newer is
    /// healthy. Profiles with weight 0 (held out of the pool) are skipped.
    pub fn resolve_alias(&self, requested: &str) -> Option<(ProviderProfile, String)> {
        let family = self.config.family_for_alias(requested)?;
        let state = self.state.read().ok()?;
        let mut candidates: Vec<(Generation, ProviderProfile, String)> = Vec::new();
        for endpoint in self
            .config
            .endpoints
            .iter()
            .filter(|endpoint| endpoint.family == family.name)
        {
            let Some(profile) = self.profile_for(endpoint) else {
                continue;
            };
            if profile.weight <= 0.0 {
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
            candidates.push((generation, profile.clone(), served));
        }
        let best = candidates
            .iter()
            .map(|(generation, _, _)| *generation)
            .max()?;
        let mut newest: Vec<_> = candidates
            .into_iter()
            .filter(|(generation, _, _)| *generation == best)
            .collect();
        newest.sort_by(|left, right| left.1.name.cmp(&right.1.name));
        let index = self.cursor.fetch_add(1, Ordering::Relaxed) % newest.len();
        let (_, profile, served) = newest.swap_remove(index);
        Some((profile, served))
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
            ..RotationEndpointConfig::default()
        }
    }

    fn runtime(base: &str, dir: &Path) -> Arc<ModelRotationRuntime> {
        let mut rotation = test_config(base);
        rotation.plan_path = dir.join("plan.json").display().to_string();
        rotation.status_dir = dir.join("status").display().to_string();
        rotation.catalog_cache_path = dir.join("catalog.json").display().to_string();
        rotation.endpoints = vec![
            endpoint("qc00", "cpu", 33.0, "qwen3.5:9b"),
            endpoint("qc02", "cpu", 19.0, "qwen3.5:9b"),
            endpoint("n1sdp", "deep", 30.0, "qwen3.8:27b"),
        ];
        rotation.endpoints[2].unique_tier = true;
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
        assert_eq!(first.host("qc02").unwrap().action, PlanAction::Keep);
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
        assert_eq!(
            qc02.action,
            PlanAction::Rotate,
            "Qwen5 fits where Qwen4 did not"
        );
        assert_eq!(qc02.desired.as_ref().unwrap().alias, "qwen5:14b-a2b");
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
}
