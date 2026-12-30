//! Planned maintenance windows for advisor endpoints.
//!
//! A training runner on a GPU host needs the host's llama.cpp server stopped
//! for a while. Stopping it without telling Gail costs every caller a timeout
//! and leaves the endpoint marked unhealthy afterwards. A maintenance window
//! makes the absence expected instead:
//!
//! * `begin` checks admission (quorum without the endpoint, the remaining
//!   advisors' latency and the load they would take, all from measured
//!   data) and puts the endpoint into `draining`: no new work is assigned to
//!   it and requests already in flight finish.
//! * Every Gail process that routes LLM calls (serve, mirror worker, trainer
//!   worker, ELM trainer worker) polls the shared window state and
//!   acknowledges it with its own in-flight count. The endpoint becomes
//!   `absent` once every live process has acknowledged with nothing in
//!   flight, which is what the runner waits for before stopping llama.cpp.
//!   A drain that does not finish by the caller's acknowledgement deadline
//!   is refused and the endpoint returns to service.
//! * `end`, or expiry at `expires_ts`, moves it to `returning`: Gail probes
//!   the endpoint and returns it to `serving`. A crashed runner therefore
//!   cannot keep an endpoint out: expiry hands it back to the normal health
//!   checks.
//!
//! While a window is draining, absent or returning the endpoint is skipped by
//! every provider-selection path (trading advisors, `gail-auto` and direct
//! routing, the teacher path, mirror comparative validation, trained-model
//! serving targets and model rotation probes, gates and leases). No health,
//! score or admission observation is recorded for it while it is absent or
//! returning, so it is not demoted afterwards.
//!
//! A window covers every LLM endpoint on the named provider's host: the
//! runner frees the host's GPU, not one port.
//!
//! State is shared through PostgreSQL (`storage.postgres_dsn`). A process
//! loads it before its first routing decision. Until that first load
//! succeeds, the allow-listed endpoints (the only ones a window can name)
//! are treated as out of service, so a process restarted mid-window never
//! routes to a stopped server.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::Notify;
use tracing::{info, warn};

use crate::config::{GailConfig, ProviderProfile};

/// API-token scope that may open, extend and end windows.
pub const SCOPE: &str = "advisor_maintenance";

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct AdvisorMaintenanceConfig {
    /// Provider profile names a maintenance token may take out of service.
    /// Empty: none. A request naming any other endpoint is refused with 403.
    pub allowed_endpoints: Vec<String>,
    /// Operational limit on one window, extensions included (seconds from
    /// `begin`). Not a model parameter: it bounds how long a runner can keep
    /// an advisor out.
    pub max_window_seconds: u64,
    /// Drain deadline when `begin` does not carry the caller's own
    /// `ack_timeout_seconds` (the runner gives up after its own timeout).
    pub default_drain_timeout_seconds: u64,
    /// After `end` or expiry, how long Gail keeps probing before handing the
    /// endpoint back to the normal health checks.
    pub return_probe_seconds: u64,
    /// How often each process re-reads the window state and acknowledges.
    pub poll_interval_ms: u64,
    /// A process whose heartbeat is older than this many poll intervals is
    /// no longer expected to acknowledge.
    pub heartbeat_stale_polls: u32,
    /// How long a starting process retries the first load before it starts
    /// routing with the allow-listed endpoints held out.
    pub startup_wait_seconds: u64,
    /// Measurement windows for the admission checks: recent latency, the
    /// latency baseline it is compared with, and the load that would move.
    pub latency_recent_seconds: u64,
    pub latency_baseline_seconds: u64,
    /// Quantile of an advisor's own baseline latency that its recent median
    /// must not exceed (stated convention, reported with every decision).
    pub latency_baseline_quantile: f64,
    pub load_lookback_seconds: u64,
    /// Ended windows stay visible in status this long.
    pub history_seconds: u64,
}

impl Default for AdvisorMaintenanceConfig {
    fn default() -> Self {
        Self {
            allowed_endpoints: Vec::new(),
            max_window_seconds: 10_800,
            default_drain_timeout_seconds: 300,
            return_probe_seconds: 300,
            poll_interval_ms: 2_000,
            heartbeat_stale_polls: 3,
            startup_wait_seconds: 30,
            latency_recent_seconds: 3_600,
            latency_baseline_seconds: 604_800,
            latency_baseline_quantile: 0.9,
            load_lookback_seconds: 86_400,
            history_seconds: 86_400,
        }
    }
}

// ---------------------------------------------------------------------------
// Records
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum WindowState {
    Draining,
    Absent,
    Returning,
    Serving,
    Refused,
}

impl WindowState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Draining => "draining",
            Self::Absent => "absent",
            Self::Returning => "returning",
            Self::Serving => "serving",
            Self::Refused => "refused",
        }
    }

    /// The endpoint is out of routing.
    pub fn active(self) -> bool {
        matches!(self, Self::Draining | Self::Absent | Self::Returning)
    }

    /// Outcomes from the endpoint are not evidence about its health: it was
    /// stopped on purpose (absent) or is coming back (returning).
    pub fn suppresses_telemetry(self) -> bool {
        matches!(self, Self::Absent | Self::Returning)
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Admission {
    pub admit: bool,
    pub reason: String,
    pub checks: Value,
    pub advisors_present: Vec<String>,
    pub quorum_size: usize,
    pub quorum_minimum: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Probe {
    pub ts: f64,
    pub ok: bool,
    pub detail: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Window {
    pub window_id: String,
    pub endpoint: String,
    pub reason: String,
    pub client_id: Option<String>,
    pub state: WindowState,
    /// Optimistic-concurrency counter: an update applies only to the
    /// revision it was computed from.
    pub revision: u64,
    pub begun_ts: f64,
    pub expires_ts: f64,
    pub max_expires_ts: f64,
    pub drain_deadline_ts: f64,
    pub acknowledged_ts: Option<f64>,
    pub end_requested_ts: Option<f64>,
    pub returning_since_ts: Option<f64>,
    pub ended_ts: Option<f64>,
    pub end_reason: Option<String>,
    pub refused_reason: Option<String>,
    pub admission: Admission,
    pub last_probe: Option<Probe>,
    pub updated_ts: f64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Ack {
    pub acked_ts: f64,
    pub in_flight: usize,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Heartbeat {
    pub replica_id: String,
    pub role: String,
    pub image: String,
    pub seen_ts: f64,
    pub loaded: bool,
    /// Window id to this process's acknowledgement.
    pub acks: BTreeMap<String, Ack>,
}

// ---------------------------------------------------------------------------
// State machine
// ---------------------------------------------------------------------------

/// What the controller does with one active window on one pass.
#[derive(Clone, Debug, PartialEq)]
pub enum Advance {
    Unchanged,
    Changed(Window),
    /// Returning: probe the endpoint, then call [`after_probe`].
    Probe,
}

fn fresh_heartbeats(heartbeats: &[Heartbeat], now: f64, stale_after: f64) -> Vec<&Heartbeat> {
    heartbeats
        .iter()
        .filter(|heartbeat| heartbeat.seen_ts >= now - stale_after)
        .collect()
}

fn acknowledged(heartbeat: &Heartbeat, window: &Window) -> bool {
    heartbeat
        .acks
        .get(&window.window_id)
        .is_some_and(|ack| ack.in_flight == 0 && ack.acked_ts >= window.begun_ts)
}

fn changed(mut window: Window, now: f64) -> Advance {
    window.revision = window.revision.saturating_add(1);
    window.updated_ts = now;
    Advance::Changed(window)
}

/// One controller pass over an active window.
pub fn advance(window: &Window, heartbeats: &[Heartbeat], now: f64, stale_after: f64) -> Advance {
    let mut next = window.clone();
    match window.state {
        WindowState::Draining => {
            if window.end_requested_ts.is_some() {
                next.state = WindowState::Serving;
                next.ended_ts = Some(now);
                next.end_reason = Some("ended while draining".to_string());
                return changed(next, now);
            }
            if now >= window.expires_ts {
                next.state = WindowState::Serving;
                next.ended_ts = Some(now);
                next.end_reason = Some("expired while draining".to_string());
                return changed(next, now);
            }
            let fresh = fresh_heartbeats(heartbeats, now, stale_after);
            let acked = fresh
                .iter()
                .filter(|heartbeat| acknowledged(heartbeat, window))
                .count();
            if !fresh.is_empty() && acked == fresh.len() {
                next.state = WindowState::Absent;
                next.acknowledged_ts = Some(now);
                return changed(next, now);
            }
            if now >= window.drain_deadline_ts {
                let in_flight: usize = fresh
                    .iter()
                    .filter_map(|heartbeat| heartbeat.acks.get(&window.window_id))
                    .map(|ack| ack.in_flight)
                    .sum();
                next.state = WindowState::Refused;
                next.ended_ts = Some(now);
                next.refused_reason = Some(format!(
                    "drain did not finish within {:.0} s: {acked} of {} process(es) acknowledged, {in_flight} request(s) still in flight",
                    (window.drain_deadline_ts - window.begun_ts).max(0.0),
                    fresh.len(),
                ));
                return changed(next, now);
            }
            Advance::Unchanged
        }
        WindowState::Absent => {
            let reason = if window.end_requested_ts.is_some() {
                Some("ended")
            } else if now >= window.expires_ts {
                Some("expired")
            } else {
                None
            };
            match reason {
                Some(reason) => {
                    next.state = WindowState::Returning;
                    next.returning_since_ts = Some(now);
                    next.end_reason = Some(reason.to_string());
                    changed(next, now)
                }
                None => Advance::Unchanged,
            }
        }
        WindowState::Returning => Advance::Probe,
        WindowState::Serving | WindowState::Refused => Advance::Unchanged,
    }
}

/// Apply a return probe. Success returns the endpoint to service; a failure
/// keeps probing until `return_probe_seconds` have passed, then hands the
/// endpoint to the normal health checks.
pub fn after_probe(window: &Window, probe: Probe, now: f64, return_probe_seconds: f64) -> Window {
    let mut next = window.clone();
    let since = window.returning_since_ts.unwrap_or(now);
    let ok = probe.ok;
    next.last_probe = Some(probe);
    if ok {
        next.state = WindowState::Serving;
        next.ended_ts = Some(now);
    } else if now - since >= return_probe_seconds {
        next.state = WindowState::Serving;
        next.ended_ts = Some(now);
        next.end_reason = Some(format!(
            "{}; return probe failed, normal health checks resume",
            window.end_reason.as_deref().unwrap_or("ended")
        ));
    }
    next.revision = next.revision.saturating_add(1);
    next.updated_ts = now;
    next
}

// ---------------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------------

/// Latency of one advisor's trading advisories, from the interaction ledger.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LatencyStats {
    pub recent_n: u64,
    pub recent_p50_ms: Option<f64>,
    pub recent_p90_ms: Option<f64>,
    pub recent_p99_ms: Option<f64>,
    pub baseline_n: u64,
    pub baseline_quantile_ms: Option<f64>,
}

/// Measured inputs for admission and status.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct LedgerStats {
    pub latency: HashMap<String, LatencyStats>,
    /// Advisor name to (hour start, requests in that hour).
    pub hourly: HashMap<String, Vec<(f64, u64)>>,
}

pub struct AdmissionInputs<'a> {
    pub endpoint: &'a str,
    /// Advisors a round would consult without the endpoint, with health.
    pub present: Vec<(String, bool)>,
    pub quorum_minimum: usize,
    pub trading_enabled: bool,
    pub stats: Option<&'a LedgerStats>,
    pub now: f64,
    pub config: &'a AdvisorMaintenanceConfig,
}

/// Checks 2-4. Check 1 (work in flight) is handled by draining, not by
/// refusal: advisory rounds are dense enough that "refuse while busy" could
/// starve windows.
pub fn evaluate_admission(inputs: &AdmissionInputs<'_>) -> Admission {
    let config = inputs.config;
    let healthy: Vec<&str> = inputs
        .present
        .iter()
        .filter(|(_, healthy)| *healthy)
        .map(|(name, _)| name.as_str())
        .collect();
    let quorum_size = healthy.len();
    let quorum_ok = !inputs.trading_enabled || quorum_size >= inputs.quorum_minimum;

    // Check 3: each remaining advisor's recent median latency against its own
    // baseline quantile.
    let mut slow = Vec::new();
    let mut latency_detail = serde_json::Map::new();
    for name in &healthy {
        let stats = inputs.stats.and_then(|stats| stats.latency.get(*name));
        let verdict = match stats {
            Some(stats) if stats.recent_n > 0 && stats.baseline_n > 0 => {
                match (stats.recent_p50_ms, stats.baseline_quantile_ms) {
                    (Some(p50), Some(limit)) if p50 > limit => {
                        slow.push(name.to_string());
                        "slow"
                    }
                    (Some(_), Some(_)) => "ok",
                    _ => "insufficient_samples",
                }
            }
            _ => "insufficient_samples",
        };
        latency_detail.insert(
            name.to_string(),
            json!({
                "verdict": verdict,
                "recent_p50_ms": stats.and_then(|stats| stats.recent_p50_ms),
                "recent_n": stats.map(|stats| stats.recent_n),
                "baseline_quantile_ms": stats.and_then(|stats| stats.baseline_quantile_ms),
                "baseline_n": stats.map(|stats| stats.baseline_n),
            }),
        );
    }
    let latency_ok = slow.is_empty();

    // Check 4: the endpoint's recent request rate, moved onto the remaining
    // advisors, against the highest hourly rate those advisors sustained.
    let lookback_hours = (config.load_lookback_seconds as f64 / 3_600.0).max(1.0);
    let since = inputs.now - config.load_lookback_seconds as f64;
    let rate = |name: &str| -> f64 {
        inputs
            .stats
            .and_then(|stats| stats.hourly.get(name))
            .map(|hours| {
                hours
                    .iter()
                    .filter(|(hour, _)| *hour >= since)
                    .map(|(_, count)| *count as f64)
                    .sum::<f64>()
                    / lookback_hours
            })
            .unwrap_or(0.0)
    };
    let peak = |name: &str| -> f64 {
        inputs
            .stats
            .and_then(|stats| stats.hourly.get(name))
            .and_then(|hours| hours.iter().map(|(_, count)| *count).max())
            .unwrap_or(0) as f64
    };
    let moved = rate(inputs.endpoint);
    let others_rate: f64 = healthy.iter().map(|name| rate(name)).sum();
    let others_capacity: f64 = healthy.iter().map(|name| peak(name)).sum();
    let load_measured = others_capacity > 0.0;
    let load_ok = !load_measured || others_rate + moved <= others_capacity;

    let checks = json!({
        "quorum": {
            "pass": quorum_ok,
            "trading_enabled": inputs.trading_enabled,
            "advisors_present": healthy,
            "quorum_size": quorum_size,
            "quorum_minimum": inputs.quorum_minimum,
        },
        "latency": {
            "pass": latency_ok,
            "recent_window_s": config.latency_recent_seconds,
            "baseline_window_s": config.latency_baseline_seconds,
            "baseline_quantile": config.latency_baseline_quantile,
            "slow": slow,
            "advisors": latency_detail,
        },
        "load": {
            "pass": load_ok,
            "measured": load_measured,
            "lookback_s": config.load_lookback_seconds,
            "baseline_window_s": config.latency_baseline_seconds,
            "moved_requests_per_hour": moved,
            "remaining_requests_per_hour": others_rate,
            "remaining_peak_sustained_per_hour": others_capacity,
        },
    });
    let reason = if !quorum_ok {
        format!(
            "only {quorum_size} healthy advisor(s) would remain; the minimum is {}",
            inputs.quorum_minimum
        )
    } else if !latency_ok {
        format!(
            "remaining advisor(s) {} are slower than their own baseline",
            slow.join(", ")
        )
    } else if !load_ok {
        format!(
            "the remaining advisors would carry {:.1} requests/h, above the {:.0}/h they have sustained",
            others_rate + moved,
            others_capacity
        )
    } else {
        "checks passed; the endpoint drains before it is absent".to_string()
    };
    Admission {
        admit: quorum_ok && latency_ok && load_ok,
        reason,
        checks,
        advisors_present: healthy.iter().map(|name| name.to_string()).collect(),
        quorum_size,
        quorum_minimum: inputs.quorum_minimum,
    }
}

// ---------------------------------------------------------------------------
// Store
// ---------------------------------------------------------------------------

#[derive(Default)]
struct MemoryData {
    windows: BTreeMap<String, Window>,
    heartbeats: BTreeMap<String, Heartbeat>,
    stats: LedgerStats,
    fail_loads: bool,
}

struct PgStore {
    dsn: String,
    client: tokio::sync::Mutex<Option<tokio_postgres::Client>>,
    schema_ready: AtomicBool,
}

enum Store {
    Disabled,
    Memory(Arc<Mutex<MemoryData>>),
    Postgres(PgStore),
}

#[derive(Debug, PartialEq)]
enum Insert {
    Inserted,
    Conflict,
}

const ACTIVE_STATES_SQL: &str = "('draining','absent','returning')";

impl PgStore {
    async fn client(
        &self,
    ) -> Result<tokio::sync::MutexGuard<'_, Option<tokio_postgres::Client>>, String> {
        let mut guard = self.client.lock().await;
        if guard.as_ref().is_none_or(|client| client.is_closed()) {
            let client = crate::postgres_connection::connect(&self.dsn, "gail-advisor-maintenance")
                .await
                .map_err(|error| format!("connect: {error}"))?;
            *guard = Some(client);
        }
        if !self.schema_ready.load(Ordering::SeqCst) {
            let client = guard.as_ref().expect("client set above");
            client
                .batch_execute(&format!(
                    r#"
                    SET client_min_messages TO WARNING;
                    CREATE TABLE IF NOT EXISTS gail_advisor_maintenance_windows (
                        window_id TEXT PRIMARY KEY,
                        endpoint TEXT NOT NULL,
                        state TEXT NOT NULL,
                        record JSONB NOT NULL,
                        updated_ts DOUBLE PRECISION NOT NULL
                    );
                    CREATE UNIQUE INDEX IF NOT EXISTS uniq_gail_advisor_maintenance_active
                        ON gail_advisor_maintenance_windows (lower(endpoint))
                        WHERE state IN {ACTIVE_STATES_SQL};
                    CREATE INDEX IF NOT EXISTS idx_gail_advisor_maintenance_updated
                        ON gail_advisor_maintenance_windows (updated_ts DESC);
                    CREATE TABLE IF NOT EXISTS gail_advisor_maintenance_heartbeats (
                        replica_id TEXT PRIMARY KEY,
                        record JSONB NOT NULL,
                        seen_ts DOUBLE PRECISION NOT NULL
                    );
                    "#
                ))
                .await
                .map_err(|error| format!("schema: {error}"))?;
            self.schema_ready.store(true, Ordering::SeqCst);
        }
        Ok(guard)
    }

    /// Run `op`; drop the connection on error so the next call reconnects.
    async fn with_client<T, F>(&self, op: F) -> Result<T, String>
    where
        F: for<'c> FnOnce(
            &'c tokio_postgres::Client,
        )
            -> futures::future::BoxFuture<'c, Result<T, tokio_postgres::Error>>,
    {
        let mut guard = self.client().await?;
        let result = {
            let client = guard.as_ref().expect("client set by client()");
            op(client).await
        };
        if result.is_err() {
            *guard = None;
            self.schema_ready.store(false, Ordering::SeqCst);
        }
        result.map_err(|error| error.to_string())
    }
}

fn decode<T: serde::de::DeserializeOwned>(value: Value) -> Option<T> {
    serde_json::from_value(value).ok()
}

impl Store {
    async fn load(&self, history_since: f64) -> Result<Vec<Window>, String> {
        match self {
            Store::Disabled => Ok(Vec::new()),
            Store::Memory(data) => {
                let data = data.lock().expect("memory store");
                if data.fail_loads {
                    return Err("memory store: load failure injected".to_string());
                }
                Ok(data
                    .windows
                    .values()
                    .filter(|window| window.state.active() || window.updated_ts >= history_since)
                    .cloned()
                    .collect())
            }
            Store::Postgres(store) => {
                let rows = store
                    .with_client(|client| {
                        Box::pin(async move {
                            client
                                .query(
                                    &format!(
                                        "SELECT record FROM gail_advisor_maintenance_windows \
                                         WHERE state IN {ACTIVE_STATES_SQL} OR updated_ts >= $1 \
                                         ORDER BY updated_ts DESC LIMIT 200"
                                    ),
                                    &[&history_since],
                                )
                                .await
                        })
                    })
                    .await?;
                Ok(rows
                    .into_iter()
                    .filter_map(|row| decode(row.get::<_, Value>(0)))
                    .collect())
            }
        }
    }

    async fn insert(&self, window: &Window) -> Result<Insert, String> {
        match self {
            Store::Disabled => Err("advisor maintenance needs storage.postgres_dsn".to_string()),
            Store::Memory(data) => {
                let mut data = data.lock().expect("memory store");
                if data.windows.contains_key(&window.window_id)
                    || (window.state.active()
                        && data.windows.values().any(|existing| {
                            existing.state.active()
                                && existing.endpoint.eq_ignore_ascii_case(&window.endpoint)
                        }))
                {
                    return Ok(Insert::Conflict);
                }
                data.windows
                    .insert(window.window_id.clone(), window.clone());
                Ok(Insert::Inserted)
            }
            Store::Postgres(store) => {
                let record = serde_json::to_value(window).map_err(|error| error.to_string())?;
                let id = window.window_id.clone();
                let endpoint = window.endpoint.clone();
                let state = window.state.as_str().to_string();
                let updated = window.updated_ts;
                let result = store
                    .with_client(move |client| {
                        Box::pin(async move {
                            client
                                .execute(
                                    "INSERT INTO gail_advisor_maintenance_windows \
                                     (window_id, endpoint, state, record, updated_ts) \
                                     VALUES ($1, $2, $3, $4, $5) ON CONFLICT DO NOTHING",
                                    &[&id, &endpoint, &state, &record, &updated],
                                )
                                .await
                        })
                    })
                    .await?;
                Ok(if result == 1 {
                    Insert::Inserted
                } else {
                    Insert::Conflict
                })
            }
        }
    }

    /// Store `window` if the stored copy is still at `expected_revision`.
    async fn update(&self, window: &Window, expected_revision: u64) -> Result<bool, String> {
        match self {
            Store::Disabled => Ok(false),
            Store::Memory(data) => {
                let mut data = data.lock().expect("memory store");
                match data.windows.get_mut(&window.window_id) {
                    Some(stored) if stored.revision == expected_revision => {
                        *stored = window.clone();
                        Ok(true)
                    }
                    _ => Ok(false),
                }
            }
            Store::Postgres(store) => {
                let record = serde_json::to_value(window).map_err(|error| error.to_string())?;
                let id = window.window_id.clone();
                let state = window.state.as_str().to_string();
                let updated = window.updated_ts;
                let expected = expected_revision.to_string();
                let result = store
                    .with_client(move |client| {
                        Box::pin(async move {
                            client
                                .execute(
                                    "UPDATE gail_advisor_maintenance_windows \
                                     SET state = $2, record = $3, updated_ts = $4 \
                                     WHERE window_id = $1 AND record->>'revision' = $5",
                                    &[&id, &state, &record, &updated, &expected],
                                )
                                .await
                        })
                    })
                    .await?;
                Ok(result == 1)
            }
        }
    }

    async fn heartbeat(&self, heartbeat: &Heartbeat) -> Result<(), String> {
        match self {
            Store::Disabled => Ok(()),
            Store::Memory(data) => {
                data.lock()
                    .expect("memory store")
                    .heartbeats
                    .insert(heartbeat.replica_id.clone(), heartbeat.clone());
                Ok(())
            }
            Store::Postgres(store) => {
                let record = serde_json::to_value(heartbeat).map_err(|error| error.to_string())?;
                let id = heartbeat.replica_id.clone();
                let seen = heartbeat.seen_ts;
                store
                    .with_client(move |client| {
                        Box::pin(async move {
                            client
                                .execute(
                                    "INSERT INTO gail_advisor_maintenance_heartbeats \
                                     (replica_id, record, seen_ts) VALUES ($1, $2, $3) \
                                     ON CONFLICT (replica_id) DO UPDATE \
                                     SET record = EXCLUDED.record, seen_ts = EXCLUDED.seen_ts",
                                    &[&id, &record, &seen],
                                )
                                .await
                        })
                    })
                    .await
                    .map(|_| ())
            }
        }
    }

    async fn heartbeats(&self, since: f64) -> Result<Vec<Heartbeat>, String> {
        match self {
            Store::Disabled => Ok(Vec::new()),
            Store::Memory(data) => Ok(data
                .lock()
                .expect("memory store")
                .heartbeats
                .values()
                .filter(|heartbeat| heartbeat.seen_ts >= since)
                .cloned()
                .collect()),
            Store::Postgres(store) => {
                let rows = store
                    .with_client(move |client| {
                        Box::pin(async move {
                            client
                                .query(
                                    "SELECT record FROM gail_advisor_maintenance_heartbeats \
                                     WHERE seen_ts >= $1",
                                    &[&since],
                                )
                                .await
                        })
                    })
                    .await?;
                Ok(rows
                    .into_iter()
                    .filter_map(|row| decode(row.get::<_, Value>(0)))
                    .collect())
            }
        }
    }

    async fn prune_heartbeats(&self, before: f64) {
        if let Store::Postgres(store) = self {
            let _ = store
                .with_client(move |client| {
                    Box::pin(async move {
                        client
                            .execute(
                                "DELETE FROM gail_advisor_maintenance_heartbeats WHERE seen_ts < $1",
                                &[&before],
                            )
                            .await
                    })
                })
                .await;
        }
    }

    async fn ledger_stats(
        &self,
        config: &AdvisorMaintenanceConfig,
        now: f64,
    ) -> Result<LedgerStats, String> {
        match self {
            Store::Disabled => Ok(LedgerStats::default()),
            Store::Memory(data) => Ok(data.lock().expect("memory store").stats.clone()),
            Store::Postgres(store) => {
                let recent_since = now - config.latency_recent_seconds as f64;
                let baseline_since = now - config.latency_baseline_seconds as f64;
                let quantile = config.latency_baseline_quantile.clamp(0.5, 0.999);
                let latency_rows = store
                    .with_client(move |client| {
                        Box::pin(async move {
                            client
                                .query(
                                    "SELECT metadata->>'advisor_provider', \
                                     count(*) FILTER (WHERE created_ts >= $1), \
                                     percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE created_ts >= $1), \
                                     percentile_cont(0.9) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE created_ts >= $1), \
                                     percentile_cont(0.99) WITHIN GROUP (ORDER BY latency_ms) FILTER (WHERE created_ts >= $1), \
                                     count(*), \
                                     percentile_cont($3) WITHIN GROUP (ORDER BY latency_ms) \
                                     FROM gail_llm_interactions \
                                     WHERE created_at >= to_timestamp($2) \
                                       AND request_category = 'trading_advisory' \
                                       AND status = 'ok' AND latency_ms IS NOT NULL \
                                       AND metadata ? 'advisor_provider' \
                                     GROUP BY 1",
                                    &[&recent_since, &baseline_since, &quantile],
                                )
                                .await
                        })
                    })
                    .await?;
                let hourly_rows = store
                    .with_client(move |client| {
                        Box::pin(async move {
                            client
                                .query(
                                    "SELECT metadata->>'advisor_provider', \
                                     extract(epoch FROM date_trunc('hour', created_at))::float8, \
                                     count(*) \
                                     FROM gail_llm_interactions \
                                     WHERE created_at >= to_timestamp($1) \
                                       AND request_category = 'trading_advisory' \
                                       AND metadata ? 'advisor_provider' \
                                     GROUP BY 1, 2",
                                    &[&baseline_since],
                                )
                                .await
                        })
                    })
                    .await?;
                let mut stats = LedgerStats::default();
                for row in latency_rows {
                    let Some(name) = row.get::<_, Option<String>>(0) else {
                        continue;
                    };
                    stats.latency.insert(
                        name,
                        LatencyStats {
                            recent_n: row.get::<_, i64>(1).max(0) as u64,
                            recent_p50_ms: row.get(2),
                            recent_p90_ms: row.get(3),
                            recent_p99_ms: row.get(4),
                            baseline_n: row.get::<_, i64>(5).max(0) as u64,
                            baseline_quantile_ms: row.get(6),
                        },
                    );
                }
                for row in hourly_rows {
                    let Some(name) = row.get::<_, Option<String>>(0) else {
                        continue;
                    };
                    let hour: f64 = row.get(1);
                    let count = row.get::<_, i64>(2).max(0) as u64;
                    stats.hourly.entry(name).or_default().push((hour, count));
                }
                Ok(stats)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Registry
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct EndpointRef {
    name: String,
    host: Option<String>,
    profile: ProviderProfile,
}

#[derive(Default)]
struct View {
    loaded: bool,
    windows: Vec<Window>,
    heartbeats: Vec<Heartbeat>,
    last_sync_ts: Option<f64>,
    last_error: Option<String>,
}

#[derive(Default)]
struct Counters {
    /// (endpoint, outcome) to count, observed by this process's controller.
    outcomes: BTreeMap<(String, String), u64>,
}

type ProbeFn = Arc<
    dyn Fn(ProviderProfile) -> futures::future::BoxFuture<'static, Probe> + Send + Sync + 'static,
>;

struct Inner {
    config: AdvisorMaintenanceConfig,
    store: Store,
    replica_id: String,
    role: String,
    image: String,
    /// Lower-case provider name to its reference, for every configured
    /// provider (any of them can share a host with an allow-listed one).
    providers: HashMap<String, EndpointRef>,
    allowed: HashSet<String>,
    view: RwLock<View>,
    /// Calls in flight per allow-listed endpoint (lower-case). Checked and
    /// incremented under this lock, which the sync also holds while it
    /// publishes the view and reads the counts, so an acknowledgement never
    /// misses a call that passed the check.
    calls: Mutex<HashMap<String, usize>>,
    first_acks: Mutex<HashMap<String, f64>>,
    stats_cache: tokio::sync::Mutex<Option<(f64, LedgerStats)>>,
    counters: Mutex<Counters>,
    wake: Notify,
    probe: OnceLock<ProbeFn>,
    probes_running: Mutex<HashSet<String>>,
    probe_results: Mutex<HashMap<String, Probe>>,
    spawned: AtomicBool,
}

/// Shared handle to the window state of this process. Cheap to clone.
#[derive(Clone)]
pub struct AdvisorMaintenance {
    inner: Arc<Inner>,
}

/// Why a call was not sent.
#[derive(Clone, Debug, PartialEq)]
pub struct Excluded {
    pub endpoint: String,
    pub state: Option<WindowState>,
}

impl Excluded {
    /// The error text callers return. It names the window so logs explain
    /// the skip; [`is_maintenance_error`] recognises it.
    pub fn message(&self) -> String {
        format!(
            "{MAINTENANCE_ERROR_PREFIX} {} is {} for planned maintenance",
            self.endpoint,
            self.state
                .map(|state| state.as_str())
                .unwrap_or("held out until the maintenance state is read")
        )
    }
}

pub const MAINTENANCE_ERROR_PREFIX: &str = "advisor maintenance:";

/// An error produced by [`Excluded::message`]: an expected absence, never
/// evidence about the endpoint's health.
pub fn is_maintenance_error(message: &str) -> bool {
    message.contains(MAINTENANCE_ERROR_PREFIX)
}

/// Decrements the endpoint's in-flight count when the call ends.
pub struct CallGuard {
    inner: Option<Arc<Inner>>,
    endpoints: Vec<String>,
}

impl Drop for CallGuard {
    fn drop(&mut self) {
        if let Some(inner) = self.inner.as_ref()
            && let Ok(mut calls) = inner.calls.lock()
        {
            for endpoint in &self.endpoints {
                if let Some(count) = calls.get_mut(endpoint) {
                    *count = count.saturating_sub(1);
                }
            }
        }
    }
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|elapsed| elapsed.as_secs_f64())
        .unwrap_or(0.0)
}

fn url_host(url: &str) -> Option<String> {
    url::Url::parse(url.trim())
        .ok()?
        .host_str()
        .map(|host| host.to_ascii_lowercase())
}

static PROCESS_REGISTRY: OnceLock<AdvisorMaintenance> = OnceLock::new();

/// The registry a worker installed at start-up, for routing decisions deep in
/// its call tree (trained-model serving targets).
pub fn process_registry() -> Option<&'static AdvisorMaintenance> {
    PROCESS_REGISTRY.get()
}

impl AdvisorMaintenance {
    fn build(config: &GailConfig, role: &str, store: Store) -> Self {
        let providers = config
            .providers
            .iter()
            .map(|profile| {
                (
                    profile.name.trim().to_ascii_lowercase(),
                    EndpointRef {
                        name: profile.name.trim().to_string(),
                        host: profile.base_url.as_deref().and_then(url_host),
                        profile: profile.clone(),
                    },
                )
            })
            .collect::<HashMap<_, _>>();
        let allowed: HashSet<String> = config
            .advisor_maintenance
            .allowed_endpoints
            .iter()
            .map(|name| name.trim().to_ascii_lowercase())
            .filter(|name| !name.is_empty())
            .collect();
        // Nothing to load when no window can exist: no shared storage, or no
        // endpoint a window may name.
        let loaded = matches!(store, Store::Disabled) || allowed.is_empty();
        let replica_id = std::env::var("HOSTNAME")
            .ok()
            .map(|value| value.trim().to_string())
            .filter(|value| !value.is_empty())
            .unwrap_or_else(|| format!("gail-{}", std::process::id()));
        Self {
            inner: Arc::new(Inner {
                config: config.advisor_maintenance.clone(),
                store,
                replica_id: format!("{replica_id}/{role}"),
                role: role.to_string(),
                image: crate::build_info::revision(),
                providers,
                allowed,
                view: RwLock::new(View {
                    loaded,
                    ..View::default()
                }),
                calls: Mutex::new(HashMap::new()),
                first_acks: Mutex::new(HashMap::new()),
                stats_cache: tokio::sync::Mutex::new(None),
                counters: Mutex::new(Counters::default()),
                wake: Notify::new(),
                probe: OnceLock::new(),
                probes_running: Mutex::new(HashSet::new()),
                probe_results: Mutex::new(HashMap::new()),
                spawned: AtomicBool::new(false),
            }),
        }
    }

    /// The process's registry: shared through PostgreSQL when
    /// `storage.postgres_dsn` is set, otherwise disabled (no window can
    /// open, nothing is excluded).
    pub fn open(config: &GailConfig, role: &str) -> Self {
        let store = match config
            .storage
            .postgres_dsn
            .as_deref()
            .map(str::trim)
            .filter(|dsn| !dsn.is_empty())
        {
            Some(dsn) => Store::Postgres(PgStore {
                dsn: dsn.to_string(),
                client: tokio::sync::Mutex::new(None),
                schema_ready: AtomicBool::new(false),
            }),
            None => Store::Disabled,
        };
        Self::build(config, role, store)
    }

    /// A registry with no shared state: nothing is ever excluded.
    pub fn disabled(config: &GailConfig) -> Self {
        Self::build(config, "disabled", Store::Disabled)
    }

    /// An in-memory registry for tests. Clones share the store, so several
    /// "processes" can be simulated with [`Self::memory_peer`].
    pub fn memory(config: &GailConfig, role: &str) -> Self {
        Self::build(
            config,
            role,
            Store::Memory(Arc::new(Mutex::new(MemoryData::default()))),
        )
    }

    /// Another process sharing this registry's in-memory store.
    pub fn memory_peer(&self, config: &GailConfig, role: &str, replica: &str) -> Self {
        let Store::Memory(data) = &self.inner.store else {
            panic!("memory_peer needs a memory registry");
        };
        let mut peer = Self::build(config, role, Store::Memory(data.clone()));
        Arc::get_mut(&mut peer.inner)
            .expect("fresh registry")
            .replica_id = format!("{replica}/{role}");
        peer
    }

    /// Tests: put a window straight into the shared memory store.
    pub fn memory_put_window(&self, window: Window) {
        if let Store::Memory(data) = &self.inner.store {
            data.lock()
                .expect("memory store")
                .windows
                .insert(window.window_id.clone(), window);
        }
    }

    /// Tests: make every load fail (a database outage at start-up).
    pub fn memory_fail_loads(&self, fail: bool) {
        if let Store::Memory(data) = &self.inner.store {
            data.lock().expect("memory store").fail_loads = fail;
        }
    }

    /// Tests: the measured ledger inputs for admission.
    pub fn memory_set_stats(&self, stats: LedgerStats) {
        if let Store::Memory(data) = &self.inner.store {
            data.lock().expect("memory store").stats = stats;
        }
    }

    /// Tests: the stored copy of a window.
    pub fn memory_window(&self, window_id: &str) -> Option<Window> {
        match &self.inner.store {
            Store::Memory(data) => data
                .lock()
                .expect("memory store")
                .windows
                .get(window_id)
                .cloned(),
            _ => None,
        }
    }

    pub fn config(&self) -> &AdvisorMaintenanceConfig {
        &self.inner.config
    }

    pub fn role(&self) -> &str {
        &self.inner.role
    }

    pub fn replica_id(&self) -> &str {
        &self.inner.replica_id
    }

    /// Windows can be opened: shared storage is configured and at least one
    /// endpoint is allow-listed. Otherwise nothing is loaded, polled or
    /// excluded.
    pub fn is_enabled(&self) -> bool {
        !matches!(self.inner.store, Store::Disabled) && !self.inner.allowed.is_empty()
    }

    pub fn is_loaded(&self) -> bool {
        self.inner
            .view
            .read()
            .map(|view| view.loaded)
            .unwrap_or(false)
    }

    /// Loaded and re-read recently enough to route by (see
    /// [`Self::hold_out_after`]).
    pub fn is_current(&self) -> bool {
        self.inner
            .view
            .read()
            .map(|view| self.view_current(&view))
            .unwrap_or(false)
    }

    /// The configured name of an allow-listed endpoint (case-insensitive).
    pub fn allowed_endpoint(&self, name: &str) -> Option<String> {
        let key = name.trim().to_ascii_lowercase();
        if !self.inner.allowed.contains(&key) {
            return None;
        }
        Some(
            self.inner
                .providers
                .get(&key)
                .map(|endpoint| endpoint.name.clone())
                .unwrap_or_else(|| name.trim().to_string()),
        )
    }

    pub fn endpoint_profile(&self, name: &str) -> Option<ProviderProfile> {
        self.inner
            .providers
            .get(&name.trim().to_ascii_lowercase())
            .map(|endpoint| endpoint.profile.clone())
    }

    fn endpoint_host(&self, endpoint: &str) -> Option<String> {
        self.inner
            .providers
            .get(&endpoint.trim().to_ascii_lowercase())
            .and_then(|endpoint| endpoint.host.clone())
    }

    /// Does a window on `endpoint` cover a call to (`name`, `host`)?
    fn covers(&self, endpoint: &str, name: Option<&str>, host: Option<&str>) -> bool {
        if name.is_some_and(|name| name.trim().eq_ignore_ascii_case(endpoint.trim())) {
            return true;
        }
        match (host, self.endpoint_host(endpoint)) {
            (Some(host), Some(endpoint_host)) => host.eq_ignore_ascii_case(&endpoint_host),
            _ => false,
        }
    }

    /// Would a window on `endpoint` cover `profile`? (Admission asks what a
    /// round would look like without the endpoint before opening one.)
    pub fn window_covers(&self, endpoint: &str, profile: &ProviderProfile) -> bool {
        self.covers(
            endpoint,
            Some(&profile.name),
            profile.base_url.as_deref().and_then(url_host).as_deref(),
        )
    }

    /// How old this process's last successful read may be before it stops
    /// trusting it: one poll less than the controller waits before it stops
    /// expecting this process's acknowledgement, so a process the
    /// controller no longer waits for has already held the endpoints out.
    fn hold_out_after(&self) -> f64 {
        (self.inner.config.poll_interval_ms as f64 / 1_000.0)
            * f64::from(self.inner.config.heartbeat_stale_polls.max(2) - 1)
    }

    /// The window state this process routes by is known and fresh.
    fn view_current(&self, view: &View) -> bool {
        if !self.is_enabled() {
            return true;
        }
        view.loaded
            && view
                .last_sync_ts
                .is_some_and(|ts| now_ts() - ts <= self.hold_out_after())
    }

    fn lookup_in(&self, view: &View, name: Option<&str>, host: Option<&str>) -> Option<Excluded> {
        // Not loaded yet, or not re-read for longer than the controller
        // keeps waiting for this process: a window may be open that this
        // process has not seen, so the allow-listed endpoints stay out.
        if !self.view_current(view) {
            return self
                .inner
                .allowed
                .iter()
                .find(|endpoint| self.covers(endpoint, name, host))
                .map(|endpoint| Excluded {
                    endpoint: self
                        .inner
                        .providers
                        .get(endpoint)
                        .map(|endpoint| endpoint.name.clone())
                        .unwrap_or_else(|| endpoint.clone()),
                    state: None,
                });
        }
        view.windows
            .iter()
            .filter(|window| window.state.active())
            .find(|window| self.covers(&window.endpoint, name, host))
            .map(|window| Excluded {
                endpoint: window.endpoint.clone(),
                state: Some(window.state),
            })
    }

    fn lookup(&self, name: Option<&str>, host: Option<&str>) -> Option<Excluded> {
        if self.inner.allowed.is_empty() {
            return None;
        }
        let view = self.inner.view.read().ok()?;
        self.lookup_in(&view, name, host)
    }

    /// The window (if any) that keeps `profile` out of routing.
    pub fn exclusion_for_profile(&self, profile: &ProviderProfile) -> Option<Excluded> {
        self.lookup(
            Some(&profile.name),
            profile.base_url.as_deref().and_then(url_host).as_deref(),
        )
    }

    pub fn excludes_profile(&self, profile: &ProviderProfile) -> bool {
        self.exclusion_for_profile(profile).is_some()
    }

    /// For callers that only know an endpoint URL (trained-model targets).
    pub fn excludes_url(&self, url: &str) -> bool {
        self.lookup(None, url_host(url).as_deref()).is_some()
    }

    /// Outcomes from `profile` must not move its health, score or admission.
    pub fn suppresses_telemetry(&self, profile: &ProviderProfile) -> bool {
        self.exclusion_for_profile(profile)
            .is_some_and(|excluded| excluded.state.is_none_or(WindowState::suppresses_telemetry))
    }

    fn guard(&self, name: Option<&str>, host: Option<&str>) -> Result<CallGuard, Excluded> {
        if self.inner.allowed.is_empty() {
            return Ok(CallGuard {
                inner: None,
                endpoints: Vec::new(),
            });
        }
        let mut calls = self.inner.calls.lock().expect("maintenance call counts");
        if let Some(excluded) = self.lookup(name, host) {
            return Err(excluded);
        }
        let endpoints: Vec<String> = self
            .inner
            .allowed
            .iter()
            .filter(|endpoint| self.covers(endpoint, name, host))
            .cloned()
            .collect();
        for endpoint in &endpoints {
            *calls.entry(endpoint.clone()).or_default() += 1;
        }
        Ok(CallGuard {
            inner: (!endpoints.is_empty()).then(|| self.inner.clone()),
            endpoints,
        })
    }

    /// Count a call to `profile` as in flight, or refuse it at once when a
    /// window holds the endpoint out (no timeout is ever waited on).
    pub fn guard_profile(&self, profile: &ProviderProfile) -> Result<CallGuard, Excluded> {
        self.guard(
            Some(&profile.name),
            profile.base_url.as_deref().and_then(url_host).as_deref(),
        )
    }

    pub fn guard_url(&self, url: &str) -> Result<CallGuard, Excluded> {
        self.guard(None, url_host(url).as_deref())
    }

    fn in_flight_locked(calls: &HashMap<String, usize>, endpoint: &str) -> usize {
        calls
            .get(&endpoint.trim().to_ascii_lowercase())
            .copied()
            .unwrap_or(0)
    }

    /// Calls this process has in flight to `endpoint`.
    pub fn local_in_flight(&self, endpoint: &str) -> usize {
        self.inner
            .calls
            .lock()
            .map(|calls| Self::in_flight_locked(&calls, endpoint))
            .unwrap_or(0)
    }

    // -- sync --------------------------------------------------------------

    /// Re-read the window state, publish it to this process and
    /// acknowledge; on the controller (serve) also advance the windows.
    pub async fn sync_once(&self, controller: bool) -> Result<(), String> {
        let now = now_ts();
        let history_since = now - self.inner.config.history_seconds as f64;
        let windows = match self.inner.store.load(history_since).await {
            Ok(windows) => windows,
            Err(error) => {
                if let Ok(mut view) = self.inner.view.write() {
                    view.last_error = Some(error.clone());
                }
                return Err(error);
            }
        };
        let acks = {
            // Publish and count under the call lock (see `Inner::calls`).
            let calls = self.inner.calls.lock().expect("maintenance call counts");
            let was_loaded;
            {
                let mut view = self.inner.view.write().expect("maintenance view");
                was_loaded = view.loaded;
                view.windows = windows.clone();
                view.loaded = true;
                view.last_sync_ts = Some(now);
                view.last_error = None;
            }
            if !was_loaded && !matches!(self.inner.store, Store::Disabled) {
                info!(
                    role = %self.inner.role,
                    active = windows.iter().filter(|window| window.state.active()).count(),
                    "advisor maintenance: window state loaded"
                );
            }
            let mut first_acks = self.inner.first_acks.lock().expect("first acks");
            let active_ids: HashSet<&str> = windows
                .iter()
                .filter(|window| window.state.active())
                .map(|window| window.window_id.as_str())
                .collect();
            first_acks.retain(|id, _| active_ids.contains(id.as_str()));
            windows
                .iter()
                .filter(|window| window.state.active())
                .map(|window| {
                    let acked_ts = *first_acks.entry(window.window_id.clone()).or_insert(now);
                    (
                        window.window_id.clone(),
                        Ack {
                            acked_ts,
                            in_flight: Self::in_flight_locked(&calls, &window.endpoint),
                        },
                    )
                })
                .collect::<BTreeMap<_, _>>()
        };
        let heartbeat = Heartbeat {
            replica_id: self.inner.replica_id.clone(),
            role: self.inner.role.clone(),
            image: self.inner.image.clone(),
            seen_ts: now,
            loaded: true,
            acks,
        };
        self.inner.store.heartbeat(&heartbeat).await?;
        if controller {
            self.control(windows, now).await?;
        }
        Ok(())
    }

    fn stale_after(&self) -> f64 {
        (self.inner.config.poll_interval_ms as f64 / 1_000.0)
            * f64::from(self.inner.config.heartbeat_stale_polls.max(2))
    }

    async fn control(&self, windows: Vec<Window>, now: f64) -> Result<(), String> {
        let heartbeats = self
            .inner
            .store
            .heartbeats(now - self.inner.config.history_seconds as f64)
            .await?;
        if let Ok(mut view) = self.inner.view.write() {
            view.heartbeats = heartbeats.clone();
        }
        let stale_after = self.stale_after();
        let mut changed_any = false;
        for window in windows.iter().filter(|window| window.state.active()) {
            let next = match advance(window, &heartbeats, now, stale_after) {
                Advance::Unchanged => continue,
                Advance::Changed(next) => next,
                Advance::Probe => {
                    let result = self
                        .inner
                        .probe_results
                        .lock()
                        .expect("probe results")
                        .remove(&window.window_id);
                    match result {
                        Some(probe) => after_probe(
                            window,
                            probe,
                            now,
                            self.inner.config.return_probe_seconds as f64,
                        ),
                        None => {
                            self.start_probe(window);
                            continue;
                        }
                    }
                }
            };
            if self.inner.store.update(&next, window.revision).await? {
                changed_any = true;
                self.log_transition(window, &next);
            }
        }
        if changed_any {
            // Publish the new states to this process at once.
            if let Ok(windows) = self
                .inner
                .store
                .load(now - self.inner.config.history_seconds as f64)
                .await
            {
                let _calls = self.inner.calls.lock().expect("maintenance call counts");
                if let Ok(mut view) = self.inner.view.write() {
                    view.windows = windows;
                }
            }
        }
        self.inner
            .store
            .prune_heartbeats(now - self.inner.config.history_seconds as f64)
            .await;
        Ok(())
    }

    fn start_probe(&self, window: &Window) {
        let Some(probe) = self.inner.probe.get().cloned() else {
            // No probe configured (tests, or a process that is not the
            // controller): treat the endpoint as back.
            self.inner
                .probe_results
                .lock()
                .expect("probe results")
                .insert(
                    window.window_id.clone(),
                    Probe {
                        ts: now_ts(),
                        ok: true,
                        detail: "no probe configured".to_string(),
                    },
                );
            return;
        };
        let Some(profile) = self.endpoint_profile(&window.endpoint) else {
            return;
        };
        let id = window.window_id.clone();
        if !self
            .inner
            .probes_running
            .lock()
            .expect("probes running")
            .insert(id.clone())
        {
            return;
        }
        let inner = self.inner.clone();
        tokio::spawn(async move {
            let result = probe(profile).await;
            inner
                .probe_results
                .lock()
                .expect("probe results")
                .insert(id.clone(), result);
            inner
                .probes_running
                .lock()
                .expect("probes running")
                .remove(&id);
            inner.wake.notify_one();
        });
    }

    fn log_transition(&self, before: &Window, after: &Window) {
        let outcome = match after.state {
            WindowState::Absent => "absent",
            WindowState::Returning => "returning",
            WindowState::Refused => "refused",
            WindowState::Serving => after
                .end_reason
                .as_deref()
                .map(|reason| {
                    if reason.contains("probe failed") {
                        "returned_unprobed"
                    } else if reason.starts_with("expired") {
                        "expired"
                    } else {
                        "ended"
                    }
                })
                .unwrap_or("ended"),
            WindowState::Draining => "draining",
        };
        if let Ok(mut counters) = self.inner.counters.lock() {
            *counters
                .outcomes
                .entry((after.endpoint.clone(), outcome.to_string()))
                .or_default() += 1;
        }
        info!(
            endpoint = %after.endpoint,
            window_id = %after.window_id,
            from = before.state.as_str(),
            to = after.state.as_str(),
            end_reason = ?after.end_reason,
            refused_reason = ?after.refused_reason,
            probe = ?after.last_probe.as_ref().map(|probe| (probe.ok, probe.detail.clone())),
            "advisor maintenance: window state changed"
        );
    }

    /// Load before the first routing decision. Retries for
    /// `startup_wait_seconds`; if the state still cannot be read, routing
    /// starts with the allow-listed endpoints held out until a later sync
    /// succeeds.
    pub async fn load_before_routing(&self) {
        if !self.is_enabled() {
            return;
        }
        let deadline = tokio::time::Instant::now()
            + Duration::from_secs(self.inner.config.startup_wait_seconds);
        let last_error = loop {
            let error = match self.sync_once(false).await {
                Ok(()) => return,
                Err(error) => error,
            };
            if tokio::time::Instant::now() >= deadline {
                break error;
            }
            tokio::time::sleep(Duration::from_millis(
                self.inner.config.poll_interval_ms.clamp(100, 10_000),
            ))
            .await;
        };
        warn!(
            role = %self.inner.role,
            error = %last_error,
            allowed = ?self.inner.allowed,
            "advisor maintenance: window state not loaded; allow-listed endpoints stay out of routing until it loads"
        );
    }

    /// Install the probe the controller uses on return.
    pub fn set_probe(&self, probe: ProbeFn) {
        let _ = self.inner.probe.set(probe);
    }

    /// Start the background sync (once per registry). The controller (serve)
    /// also advances windows.
    pub fn spawn(&self, controller: bool) {
        if !self.is_enabled() || self.inner.spawned.swap(true, Ordering::SeqCst) {
            return;
        }
        let registry = self.clone();
        tokio::spawn(async move {
            let poll =
                Duration::from_millis(registry.inner.config.poll_interval_ms.clamp(100, 60_000));
            let mut failures = 0u32;
            loop {
                match registry.sync_once(controller).await {
                    Ok(()) => failures = 0,
                    Err(error) => {
                        failures = failures.saturating_add(1);
                        // Once, then every ~100 failures, so an outage is
                        // visible without flooding the log.
                        if failures == 1 || failures % 100 == 0 {
                            warn!(role = %registry.inner.role, failures, error = %error, "advisor maintenance: sync failed; keeping the last known window state");
                        }
                    }
                }
                tokio::select! {
                    _ = tokio::time::sleep(poll) => {}
                    _ = registry.inner.wake.notified() => {}
                }
            }
        });
    }

    /// A worker's start-up: open, load before the first routing decision,
    /// keep acknowledging in the background, and install the result as the
    /// process registry.
    pub async fn start_for_role(config: &GailConfig, role: &str) -> Self {
        let registry = Self::open(config, role);
        registry.load_before_routing().await;
        registry.spawn(false);
        registry.install_process_registry();
        registry
    }

    /// Make this registry the process registry (workers).
    pub fn install_process_registry(&self) {
        let _ = PROCESS_REGISTRY.set(self.clone());
    }

    // -- requests ----------------------------------------------------------

    fn active_window(&self, endpoint: &str) -> Option<Window> {
        self.inner.view.read().ok().and_then(|view| {
            view.windows
                .iter()
                .find(|window| {
                    window.state.active() && window.endpoint.eq_ignore_ascii_case(endpoint)
                })
                .cloned()
        })
    }

    fn latest_window(&self, endpoint: &str) -> Option<Window> {
        self.inner.view.read().ok().and_then(|view| {
            view.windows
                .iter()
                .filter(|window| window.endpoint.eq_ignore_ascii_case(endpoint))
                .max_by(|left, right| left.updated_ts.total_cmp(&right.updated_ts))
                .cloned()
        })
    }

    /// Open a window (draining) or record a refusal.
    pub async fn begin(
        &self,
        endpoint: &str,
        request: &MaintenanceRequest,
        client_id: Option<&str>,
        admission: Admission,
    ) -> Result<Window, RequestError> {
        let window_id = request
            .window_id
            .as_deref()
            .map(str::trim)
            .filter(|id| !id.is_empty() && id.len() <= 128)
            .ok_or_else(|| RequestError::BadRequest("begin needs a window_id".to_string()))?
            .to_string();
        let expected = request
            .expected_seconds
            .filter(|seconds| *seconds > 0)
            .ok_or_else(|| {
                RequestError::BadRequest("begin needs expected_seconds > 0".to_string())
            })?;
        // Refresh first so a conflict is seen even right after start-up.
        let _ = self.sync_once(false).await;
        if let Some(active) = self.active_window(endpoint) {
            if active.window_id == window_id {
                return Ok(active);
            }
            return Err(RequestError::Conflict(active));
        }
        let now = now_ts();
        let max_window = self.inner.config.max_window_seconds.max(1) as f64;
        let drain = request
            .ack_timeout_seconds
            .filter(|seconds| *seconds > 0)
            .unwrap_or(self.inner.config.default_drain_timeout_seconds)
            .max(1) as f64;
        let admitted = admission.admit;
        let window = Window {
            window_id: window_id.clone(),
            endpoint: endpoint.to_string(),
            reason: request
                .reason
                .as_deref()
                .unwrap_or("maintenance")
                .chars()
                .take(160)
                .collect(),
            client_id: client_id.map(str::to_string),
            state: if admitted {
                WindowState::Draining
            } else {
                WindowState::Refused
            },
            revision: 0,
            begun_ts: now,
            expires_ts: now + (expected as f64).min(max_window),
            max_expires_ts: now + max_window,
            drain_deadline_ts: now + drain,
            acknowledged_ts: None,
            end_requested_ts: None,
            returning_since_ts: None,
            ended_ts: (!admitted).then_some(now),
            end_reason: None,
            refused_reason: (!admitted).then(|| admission.reason.clone()),
            admission,
            last_probe: None,
            updated_ts: now,
        };
        match self.inner.store.insert(&window).await {
            Ok(Insert::Inserted) => {}
            Ok(Insert::Conflict) => {
                let _ = self.sync_once(false).await;
                return match self.active_window(endpoint) {
                    Some(active) if active.window_id == window_id => Ok(active),
                    Some(active) => Err(RequestError::Conflict(active)),
                    None => Err(RequestError::BadRequest(format!(
                        "window_id {window_id} was already used"
                    ))),
                };
            }
            Err(error) => return Err(RequestError::Store(error)),
        }
        info!(
            endpoint = %endpoint,
            window_id = %window_id,
            admit = admitted,
            reason = %window.admission.reason,
            expires_in_s = window.expires_ts - now,
            drain_deadline_s = drain,
            "advisor maintenance: begin"
        );
        if let Ok(mut counters) = self.inner.counters.lock() {
            *counters
                .outcomes
                .entry((
                    endpoint.to_string(),
                    if admitted {
                        "begun"
                    } else {
                        "refused_admission"
                    }
                    .to_string(),
                ))
                .or_default() += 1;
        }
        // Stop assigning work here at once, then acknowledge and advance.
        let _ = self.sync_once(false).await;
        self.inner.wake.notify_one();
        Ok(window)
    }

    async fn mutate(
        &self,
        endpoint: &str,
        window_id: Option<&str>,
        apply: impl Fn(&mut Window, f64) -> Result<(), RequestError>,
    ) -> Result<Window, RequestError> {
        for _ in 0..3 {
            let _ = self.sync_once(false).await;
            let Some(mut window) = self.active_window(endpoint) else {
                return Err(RequestError::NotActive(self.latest_window(endpoint)));
            };
            if let Some(id) = window_id.map(str::trim).filter(|id| !id.is_empty())
                && id != window.window_id
            {
                return Err(RequestError::Conflict(window));
            }
            let revision = window.revision;
            let now = now_ts();
            apply(&mut window, now)?;
            window.revision = revision.saturating_add(1);
            window.updated_ts = now;
            match self.inner.store.update(&window, revision).await {
                Ok(true) => {
                    let _ = self.sync_once(false).await;
                    self.inner.wake.notify_one();
                    return Ok(window);
                }
                Ok(false) => continue,
                Err(error) => return Err(RequestError::Store(error)),
            }
        }
        Err(RequestError::Store(
            "window changed concurrently; retry".to_string(),
        ))
    }

    pub async fn extend(
        &self,
        endpoint: &str,
        request: &MaintenanceRequest,
    ) -> Result<Window, RequestError> {
        let expected = request
            .expected_seconds
            .filter(|seconds| *seconds > 0)
            .ok_or_else(|| {
                RequestError::BadRequest("extend needs expected_seconds > 0".to_string())
            })?;
        let window = self
            .mutate(endpoint, request.window_id.as_deref(), |window, now| {
                if window.end_requested_ts.is_some() || window.state == WindowState::Returning {
                    return Err(RequestError::BadRequest(
                        "the window is ending; it cannot be extended".to_string(),
                    ));
                }
                window.expires_ts = (now + expected as f64).min(window.max_expires_ts);
                Ok(())
            })
            .await?;
        info!(endpoint = %endpoint, window_id = %window.window_id, expires_ts = window.expires_ts, "advisor maintenance: extend");
        Ok(window)
    }

    pub async fn end(
        &self,
        endpoint: &str,
        request: &MaintenanceRequest,
    ) -> Result<Window, RequestError> {
        let window = self
            .mutate(endpoint, request.window_id.as_deref(), |window, now| {
                if window.end_requested_ts.is_none() {
                    window.end_requested_ts = Some(now);
                }
                Ok(())
            })
            .await?;
        info!(endpoint = %endpoint, window_id = %window.window_id, "advisor maintenance: end requested");
        Ok(window)
    }

    // -- measured inputs ---------------------------------------------------

    /// Ledger statistics, cached for a minute.
    pub async fn ledger_stats(&self) -> Option<LedgerStats> {
        let now = now_ts();
        let mut cache = self.inner.stats_cache.lock().await;
        if let Some((at, stats)) = cache.as_ref()
            && now - at < 60.0
        {
            return Some(stats.clone());
        }
        match self.inner.store.ledger_stats(&self.inner.config, now).await {
            Ok(stats) => {
                *cache = Some((now, stats.clone()));
                Some(stats)
            }
            Err(error) => {
                warn!(error = %error, "advisor maintenance: ledger statistics unavailable");
                cache.as_ref().map(|(_, stats)| stats.clone())
            }
        }
    }

    // -- status ------------------------------------------------------------

    /// Window fields of the status for `endpoint` (service-level fields are
    /// added by [`status_json`]).
    pub fn window_status(&self, endpoint: &str) -> Value {
        let view = self.inner.view.read().expect("maintenance view");
        let now = now_ts();
        let window = view
            .windows
            .iter()
            .filter(|window| window.endpoint.eq_ignore_ascii_case(endpoint))
            .max_by(|left, right| {
                left.state
                    .active()
                    .cmp(&right.state.active())
                    .then(left.updated_ts.total_cmp(&right.updated_ts))
            });
        let fresh = fresh_heartbeats(&view.heartbeats, now, self.stale_after());
        let mut status = json!({
            "endpoint": endpoint,
            "loaded": view.loaded,
            "current": self.view_current(&view),
            "last_sync_ts": view.last_sync_ts,
            "last_sync_error": view.last_error,
            "replicas_expected": fresh.len(),
            "replicas": fresh.iter().map(|heartbeat| json!({
                "replica_id": heartbeat.replica_id,
                "role": heartbeat.role,
                "image": heartbeat.image,
                "seen_ts": heartbeat.seen_ts,
            })).collect::<Vec<_>>(),
        });
        let Some(window) = window else {
            status["state"] = json!("serving");
            status["window_id"] = Value::Null;
            status["in_flight"] = json!(0);
            status["acknowledged_by"] = json!([]);
            return status;
        };
        let acked: Vec<Value> = fresh
            .iter()
            .filter_map(|heartbeat| {
                heartbeat.acks.get(&window.window_id).map(|ack| {
                    json!({
                        "replica_id": heartbeat.replica_id,
                        "role": heartbeat.role,
                        "image": heartbeat.image,
                        "acked_ts": ack.acked_ts,
                        "in_flight": ack.in_flight,
                    })
                })
            })
            .collect();
        let in_flight: usize = fresh
            .iter()
            .filter_map(|heartbeat| heartbeat.acks.get(&window.window_id))
            .map(|ack| ack.in_flight)
            .sum();
        let effective_state = if window.state.active() {
            window.state.as_str()
        } else {
            "serving"
        };
        let in_flight = if window.state.active() { in_flight } else { 0 };
        let fields = json!({
            "window_id": window.window_id,
            "state": effective_state,
            "window_state": window.state.as_str(),
            "maintenance_reason": window.reason,
            "admit": window.admission.admit,
            "admit_reason": window.admission.reason,
            "checks": window.admission.checks,
            "begun_ts": window.begun_ts,
            "acknowledged_ts": window.acknowledged_ts,
            "expires_ts": window.expires_ts,
            "max_expires_ts": window.max_expires_ts,
            "drain_deadline_ts": window.drain_deadline_ts,
            "end_requested_ts": window.end_requested_ts,
            "ended_ts": window.ended_ts,
            "end_reason": window.end_reason,
            "refused_reason": window.refused_reason,
            "in_flight": in_flight,
            "acknowledged_by": acked,
            "advisors_present": window.admission.advisors_present,
            "quorum_size": window.admission.quorum_size,
            "quorum_minimum": window.admission.quorum_minimum,
            "last_probe": window.last_probe,
        });
        if let (Some(target), Some(source)) = (status.as_object_mut(), fields.as_object()) {
            for (key, value) in source {
                target.insert(key.clone(), value.clone());
            }
        }
        status
    }

    /// Prometheus text for `/metrics`.
    pub fn prometheus(&self) -> String {
        if self.inner.allowed.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        out.push_str("# HELP gail_advisor_maintenance_loaded Whether this process holds a current copy of the maintenance window state (0: allow-listed endpoints are held out).\n");
        out.push_str("# TYPE gail_advisor_maintenance_loaded gauge\n");
        out.push_str(&format!(
            "gail_advisor_maintenance_loaded {}\n",
            u8::from(self.is_current())
        ));
        out.push_str("# HELP gail_advisor_maintenance_state Maintenance state of each allow-listed endpoint (1 for the current state).\n");
        out.push_str("# TYPE gail_advisor_maintenance_state gauge\n");
        let mut names: Vec<String> = self
            .inner
            .allowed
            .iter()
            .map(|endpoint| {
                self.inner
                    .providers
                    .get(endpoint)
                    .map(|endpoint| endpoint.name.clone())
                    .unwrap_or_else(|| endpoint.clone())
            })
            .collect();
        names.sort();
        for name in &names {
            let state = self
                .active_window(name)
                .map(|window| window.state.as_str())
                .unwrap_or("serving");
            for candidate in ["serving", "draining", "absent", "returning"] {
                out.push_str(&format!(
                    "gail_advisor_maintenance_state{{endpoint=\"{name}\",state=\"{candidate}\"}} {}\n",
                    u8::from(candidate == state)
                ));
            }
            out.push_str(&format!(
                "gail_advisor_maintenance_in_flight{{endpoint=\"{name}\",replica=\"{}\"}} {}\n",
                self.inner.replica_id,
                self.local_in_flight(name)
            ));
        }
        out.push_str(
            "# HELP gail_advisor_maintenance_events_total Window events seen by this process.\n",
        );
        out.push_str("# TYPE gail_advisor_maintenance_events_total counter\n");
        if let Ok(counters) = self.inner.counters.lock() {
            for ((endpoint, outcome), count) in &counters.outcomes {
                out.push_str(&format!(
                    "gail_advisor_maintenance_events_total{{endpoint=\"{endpoint}\",event=\"{outcome}\"}} {count}\n"
                ));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Service glue
// ---------------------------------------------------------------------------

/// Checks 2-4 for a window on `endpoint`, from the live advisor pool and the
/// interaction ledger.
pub async fn admission_for(
    service: &crate::orchestration::GailService,
    endpoint: &str,
) -> Admission {
    let registry = service.advisor_maintenance();
    let trading = &service.config().trading;
    let max = trading.max_parallel_advisors.max(1);
    let quorum_minimum = trading.advisor_early_quorum.min(max).max(1);
    let trading_enabled = service.trading_bridge().is_some();
    let present = crate::trading::advisor::advisors_present_without(service, endpoint, max).await;
    let stats = registry.ledger_stats().await;
    evaluate_admission(&AdmissionInputs {
        endpoint,
        present,
        quorum_minimum,
        trading_enabled,
        stats: stats.as_ref(),
        now: now_ts(),
        config: registry.config(),
    })
}

/// Full status of one endpoint: the window, every process's
/// acknowledgement, and each advisor's load and recent latency.
pub async fn status_json(service: &crate::orchestration::GailService, endpoint: &str) -> Value {
    let registry = service.advisor_maintenance();
    let mut status = registry.window_status(endpoint);
    let stats = registry.ledger_stats().await;
    let mut per_advisor = serde_json::Map::new();
    let mut queued = 0usize;
    for profile in service
        .config()
        .providers
        .iter()
        .filter(|profile| profile.allows_workload("trading"))
    {
        let (in_flight, waiting) = service.profile_load(profile).await;
        if registry.window_covers(endpoint, profile) {
            queued += waiting;
        }
        let latency = stats
            .as_ref()
            .and_then(|stats| stats.latency.get(&profile.name));
        per_advisor.insert(
            profile.name.clone(),
            json!({
                "in_flight": in_flight,
                "queued": waiting,
                "held_out_by": registry.exclusion_for_profile(profile).map(|excluded| excluded.endpoint),
                "latency_ms": {
                    "p50": latency.and_then(|latency| latency.recent_p50_ms),
                    "p90": latency.and_then(|latency| latency.recent_p90_ms),
                    "p99": latency.and_then(|latency| latency.recent_p99_ms),
                    "n": latency.map(|latency| latency.recent_n).unwrap_or(0),
                    "window_s": registry.config().latency_recent_seconds,
                },
            }),
        );
    }
    status["queued"] = json!(queued);
    status["per_advisor"] = Value::Object(per_advisor);
    if status.get("quorum_minimum").is_none_or(Value::is_null) {
        let trading = &service.config().trading;
        let max = trading.max_parallel_advisors.max(1);
        status["quorum_minimum"] = json!(trading.advisor_early_quorum.min(max).max(1));
    }
    status
}

/// Every allow-listed endpoint, for `/v1/trading/status`.
pub async fn status_all(service: &crate::orchestration::GailService) -> Value {
    let registry = service.advisor_maintenance();
    let mut names: Vec<String> = registry
        .inner
        .allowed
        .iter()
        .map(|endpoint| {
            registry
                .allowed_endpoint(endpoint)
                .unwrap_or_else(|| endpoint.clone())
        })
        .collect();
    names.sort();
    let mut endpoints = serde_json::Map::new();
    for name in names {
        let status = status_json(service, &name).await;
        endpoints.insert(name, status);
    }
    json!({
        "enabled": registry.is_enabled(),
        "loaded": registry.is_loaded(),
        "current": registry.is_current(),
        "replica_id": registry.replica_id(),
        "endpoints": endpoints,
    })
}

/// Body of `POST /v1/internal/advisors/{endpoint}/maintenance`.
#[derive(Clone, Debug, Default, Deserialize)]
pub struct MaintenanceRequest {
    pub action: String,
    pub window_id: Option<String>,
    pub reason: Option<String>,
    pub expected_seconds: Option<u64>,
    /// The caller's own acknowledgement deadline: the drain must finish
    /// within it or the window is refused.
    pub ack_timeout_seconds: Option<u64>,
}

#[derive(Debug)]
pub enum RequestError {
    BadRequest(String),
    Conflict(Window),
    NotActive(Option<Window>),
    Store(String),
}

/// Default return probe: `GET <root>/health`, then a one-token completion.
pub fn http_probe(client: reqwest::Client) -> ProbeFn {
    Arc::new(move |profile: ProviderProfile| {
        let client = client.clone();
        Box::pin(async move {
            let ts = now_ts();
            let Some(base) = profile
                .base_url
                .as_deref()
                .map(|base| base.trim().trim_end_matches('/').to_string())
                .filter(|base| !base.is_empty())
            else {
                return Probe {
                    ts,
                    ok: false,
                    detail: "endpoint has no base_url".to_string(),
                };
            };
            let root = base.strip_suffix("/v1").unwrap_or(&base).to_string();
            let authed = |builder: reqwest::RequestBuilder| match profile
                .api_key
                .as_deref()
                .map(str::trim)
                .filter(|key| !key.is_empty())
            {
                Some(key) => builder.bearer_auth(key),
                None => builder,
            };
            match authed(client.get(format!("{root}/health")))
                .timeout(Duration::from_secs(10))
                .send()
                .await
            {
                Ok(response) if response.status().is_success() => {}
                Ok(response) => {
                    return Probe {
                        ts,
                        ok: false,
                        detail: format!("/health returned {}", response.status()),
                    };
                }
                Err(error) => {
                    return Probe {
                        ts,
                        ok: false,
                        detail: format!("/health: {error}"),
                    };
                }
            }
            let body = json!({
                "model": profile.model.clone().unwrap_or_default(),
                "messages": [{"role": "user", "content": "Reply with OK."}],
                "max_tokens": 1,
                "stream": false,
            });
            match authed(client.post(format!("{base}/chat/completions")))
                .json(&body)
                .timeout(Duration::from_secs(120))
                .send()
                .await
            {
                Ok(response) if response.status().is_success() => Probe {
                    ts,
                    ok: true,
                    detail: "health and completion ok".to_string(),
                },
                Ok(response) => Probe {
                    ts,
                    ok: false,
                    detail: format!("completion returned {}", response.status()),
                },
                Err(error) => Probe {
                    ts,
                    ok: false,
                    detail: format!("completion: {error}"),
                },
            }
        })
    })
}

/// Constant-time comparison of a presented bearer token with a configured
/// one: both are hashed first, so neither length nor content leaks through
/// timing. An empty configured token (its environment variable unset)
/// matches nothing.
pub fn token_matches(expected: &str, presented: &str) -> bool {
    use sha2::{Digest, Sha256};
    use subtle::ConstantTimeEq;
    if expected.is_empty() {
        return false;
    }
    let expected = Sha256::digest(expected.as_bytes());
    let presented = Sha256::digest(presented.as_bytes());
    bool::from(expected.as_slice().ct_eq(presented.as_slice()))
}

/// Tests in other modules: a window on `endpoint` opened just now and
/// already in `state`.
#[cfg(test)]
pub(crate) fn test_window(window_id: &str, endpoint: &str, state: WindowState) -> Window {
    let now = now_ts();
    Window {
        window_id: window_id.to_string(),
        endpoint: endpoint.to_string(),
        reason: "test".to_string(),
        client_id: None,
        state,
        revision: 0,
        begun_ts: now,
        expires_ts: now + 600.0,
        max_expires_ts: now + 3_600.0,
        drain_deadline_ts: now + 60.0,
        acknowledged_ts: None,
        end_requested_ts: None,
        returning_since_ts: None,
        ended_ts: None,
        end_reason: None,
        refused_reason: None,
        admission: Admission {
            admit: true,
            ..Admission::default()
        },
        last_probe: None,
        updated_ts: now,
    }
}

#[cfg(test)]
mod tests;
