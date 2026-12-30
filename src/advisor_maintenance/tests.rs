use super::*;

const SM01: &str = "LlamaCppSM01";
const SM01_URL: &str = "http://advisor-a.example:18080/v1";
const SM01_TRAINED_URL: &str = "http://advisor-a.example:18081/v1";
const SM00_URL: &str = "http://advisor-b.example:18080/v1";

fn profile(name: &str, base_url: &str) -> ProviderProfile {
    ProviderProfile {
        name: name.to_string(),
        provider_type: "openai".to_string(),
        model: Some("qwen4:35b-a3b".to_string()),
        api_key: Some("llamacpp-local".to_string()),
        base_url: Some(base_url.to_string()),
        source: Some("ansible_llamacpp".to_string()),
        ..ProviderProfile::default()
    }
}

fn config_with(allowed: &[&str]) -> GailConfig {
    let mut config = GailConfig::default();
    config.providers = vec![
        profile(SM01, SM01_URL),
        profile("GailTrainedSM01", SM01_TRAINED_URL),
        profile("LlamaCppSM00", SM00_URL),
        profile("LlamaCppQC00", "http://advisor-c.example:18080/v1"),
    ];
    config.advisor_maintenance.allowed_endpoints =
        allowed.iter().map(|name| name.to_string()).collect();
    // Long enough that a slow test machine never ages the state out between
    // a sync and the assertion after it.
    config.advisor_maintenance.poll_interval_ms = 5_000;
    config.advisor_maintenance.startup_wait_seconds = 0;
    config
}

fn config() -> GailConfig {
    config_with(&[SM01])
}

fn window(id: &str, state: WindowState, now: f64) -> Window {
    Window {
        window_id: id.to_string(),
        endpoint: SM01.to_string(),
        reason: "training run".to_string(),
        client_id: Some("gail-advisor-maintenance".to_string()),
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
        admission: admitted(),
        last_probe: None,
        updated_ts: now,
    }
}

fn admitted() -> Admission {
    Admission {
        admit: true,
        reason: "checks passed".to_string(),
        checks: json!({}),
        advisors_present: vec!["LlamaCppSM00".to_string()],
        quorum_size: 3,
        quorum_minimum: 3,
    }
}

fn heartbeat(replica: &str, seen_ts: f64, acks: &[(&str, f64, usize)]) -> Heartbeat {
    Heartbeat {
        replica_id: replica.to_string(),
        role: replica.to_string(),
        image: "test".to_string(),
        seen_ts,
        loaded: true,
        acks: acks
            .iter()
            .map(|(id, acked_ts, in_flight)| {
                (
                    id.to_string(),
                    Ack {
                        acked_ts: *acked_ts,
                        in_flight: *in_flight,
                    },
                )
            })
            .collect(),
    }
}

fn begin_request(id: &str, expected: u64, ack_timeout: Option<u64>) -> MaintenanceRequest {
    MaintenanceRequest {
        action: "begin".to_string(),
        window_id: Some(id.to_string()),
        reason: Some("training run".to_string()),
        expected_seconds: Some(expected),
        ack_timeout_seconds: ack_timeout,
    }
}

fn changed_window(advance: Advance) -> Window {
    match advance {
        Advance::Changed(window) => window,
        other => panic!("expected a change, got {other:?}"),
    }
}

/// A registry with a window already stored and loaded (another process
/// opened it).
async fn loaded_with(state: WindowState) -> AdvisorMaintenance {
    let registry = AdvisorMaintenance::memory(&config(), "serve");
    registry.memory_put_window(window("w1", state, now_ts()));
    registry.sync_once(false).await.expect("sync");
    registry
}

// -- state machine ----------------------------------------------------------

#[test]
fn draining_becomes_absent_only_when_every_live_process_acknowledged_idle() {
    let open = window("w1", WindowState::Draining, 1_000.0);
    let busy = [
        heartbeat("serve", 1_010.0, &[("w1", 1_001.0, 0)]),
        heartbeat("mirror", 1_010.0, &[("w1", 1_002.0, 1)]),
    ];
    assert_eq!(advance(&open, &busy, 1_010.0, 6.0), Advance::Unchanged);

    // A live process that has not loaded the window yet holds the drain.
    let unaware = [
        heartbeat("serve", 1_010.0, &[("w1", 1_001.0, 0)]),
        heartbeat("trainer", 1_010.0, &[]),
    ];
    assert_eq!(advance(&open, &unaware, 1_010.0, 6.0), Advance::Unchanged);

    // An acknowledgement from before the window began does not count.
    let early = [heartbeat("serve", 1_010.0, &[("w1", 999.0, 0)])];
    assert_eq!(advance(&open, &early, 1_010.0, 6.0), Advance::Unchanged);

    // A process gone for longer than the stale limit is not waited for.
    let idle = [
        heartbeat("serve", 1_010.0, &[("w1", 1_001.0, 0)]),
        heartbeat("mirror", 1_010.0, &[("w1", 1_002.0, 0)]),
        heartbeat("old-pod", 900.0, &[]),
    ];
    let absent = changed_window(advance(&open, &idle, 1_010.0, 6.0));
    assert_eq!(absent.state, WindowState::Absent);
    assert_eq!(absent.acknowledged_ts, Some(1_010.0));
    assert_eq!(absent.revision, 1);
}

#[test]
fn a_drain_that_misses_its_deadline_is_refused_with_the_reason() {
    let open = window("w1", WindowState::Draining, 1_000.0);
    let heartbeats = [
        heartbeat("serve", 1_060.0, &[("w1", 1_001.0, 0)]),
        heartbeat("mirror", 1_060.0, &[("w1", 1_002.0, 2)]),
    ];
    let refused = changed_window(advance(&open, &heartbeats, 1_060.0, 6.0));
    assert_eq!(refused.state, WindowState::Refused);
    assert!(!refused.state.active(), "the endpoint returns to service");
    let reason = refused.refused_reason.expect("reason");
    assert!(reason.contains("within 60 s"), "{reason}");
    assert!(reason.contains("1 of 2 process(es)"), "{reason}");
    assert!(reason.contains("2 request(s) still in flight"), "{reason}");
    assert_eq!(refused.ended_ts, Some(1_060.0));
}

#[test]
fn end_or_expiry_while_draining_returns_the_endpoint_to_service() {
    let mut ended = window("w1", WindowState::Draining, 1_000.0);
    ended.end_requested_ts = Some(1_005.0);
    let next = changed_window(advance(&ended, &[], 1_006.0, 6.0));
    assert_eq!(next.state, WindowState::Serving);
    assert_eq!(next.end_reason.as_deref(), Some("ended while draining"));

    let open = window("w1", WindowState::Draining, 1_000.0);
    let next = changed_window(advance(&open, &[], open.expires_ts, 6.0));
    assert_eq!(next.state, WindowState::Serving);
    assert_eq!(next.end_reason.as_deref(), Some("expired while draining"));
}

#[test]
fn end_or_expiry_while_absent_starts_the_return() {
    let absent = window("w1", WindowState::Absent, 1_000.0);
    assert_eq!(advance(&absent, &[], 1_100.0, 6.0), Advance::Unchanged);

    let mut ended = absent.clone();
    ended.end_requested_ts = Some(1_100.0);
    let next = changed_window(advance(&ended, &[], 1_101.0, 6.0));
    assert_eq!(next.state, WindowState::Returning);
    assert_eq!(next.end_reason.as_deref(), Some("ended"));
    assert_eq!(next.returning_since_ts, Some(1_101.0));

    // A runner that crashed cannot keep the endpoint out: expiry returns it.
    let next = changed_window(advance(&absent, &[], absent.expires_ts, 6.0));
    assert_eq!(next.state, WindowState::Returning);
    assert_eq!(next.end_reason.as_deref(), Some("expired"));
}

#[test]
fn returning_probes_then_serves_or_hands_back_to_health_checks() {
    let mut returning = window("w1", WindowState::Returning, 1_000.0);
    returning.returning_since_ts = Some(1_100.0);
    returning.end_reason = Some("ended".to_string());
    assert_eq!(advance(&returning, &[], 1_101.0, 6.0), Advance::Probe);

    let probe = |ok| Probe {
        ts: 1_101.0,
        ok,
        detail: "probe".to_string(),
    };
    let back = after_probe(&returning, probe(true), 1_101.0, 300.0);
    assert_eq!(back.state, WindowState::Serving);
    assert_eq!(back.last_probe.as_ref().map(|probe| probe.ok), Some(true));

    let retry = after_probe(&returning, probe(false), 1_150.0, 300.0);
    assert_eq!(retry.state, WindowState::Returning, "keeps probing");
    assert_eq!(retry.revision, returning.revision + 1);

    let handed_back = after_probe(&returning, probe(false), 1_400.0, 300.0);
    assert_eq!(handed_back.state, WindowState::Serving);
    assert!(
        handed_back
            .end_reason
            .as_deref()
            .is_some_and(|reason| reason.contains("normal health checks resume")),
        "{:?}",
        handed_back.end_reason
    );
}

// -- admission ----------------------------------------------------------------

fn latency(p50: f64, baseline: f64) -> LatencyStats {
    LatencyStats {
        recent_n: 20,
        recent_p50_ms: Some(p50),
        recent_p90_ms: Some(p50 * 1.5),
        recent_p99_ms: Some(p50 * 2.0),
        baseline_n: 500,
        baseline_quantile_ms: Some(baseline),
    }
}

/// `per_hour` requests in each of the 24 hours before `now`, plus one
/// earlier hour at `peak`.
fn hours(now: f64, per_hour: u64, peak: u64) -> Vec<(f64, u64)> {
    let mut hours: Vec<(f64, u64)> = (1..=24)
        .map(|hour| (now - f64::from(hour) * 3_600.0, per_hour))
        .collect();
    hours.push((now - 3.0 * 86_400.0, peak));
    hours
}

fn stats(now: f64, sm01_per_hour: u64, others_per_hour: u64, others_peak: u64) -> LedgerStats {
    let mut stats = LedgerStats::default();
    stats
        .hourly
        .insert(SM01.to_string(), hours(now, sm01_per_hour, sm01_per_hour));
    for name in ["LlamaCppSM00", "LlamaCppN1SDP", "LlamaCppQC04"] {
        stats
            .latency
            .insert(name.to_string(), latency(1_000.0, 2_000.0));
        stats
            .hourly
            .insert(name.to_string(), hours(now, others_per_hour, others_peak));
    }
    stats
}

fn present(healthy: &[bool]) -> Vec<(String, bool)> {
    ["LlamaCppSM00", "LlamaCppN1SDP", "LlamaCppQC04"]
        .iter()
        .zip(healthy)
        .map(|(name, healthy)| (name.to_string(), *healthy))
        .collect()
}

fn admission(
    present: Vec<(String, bool)>,
    trading_enabled: bool,
    stats: Option<&LedgerStats>,
    now: f64,
) -> Admission {
    let config = AdvisorMaintenanceConfig::default();
    evaluate_admission(&AdmissionInputs {
        endpoint: SM01,
        present,
        quorum_minimum: 3,
        trading_enabled,
        stats,
        now,
        config: &config,
    })
}

#[test]
fn admission_passes_when_measured_quorum_latency_and_load_allow_it() {
    let now = 2_000_000.0;
    let stats = stats(now, 9, 5, 20);
    let decision = admission(present(&[true, true, true]), true, Some(&stats), now);
    assert!(decision.admit, "{}", decision.reason);
    assert_eq!(decision.quorum_size, 3);
    assert_eq!(decision.checks["quorum"]["pass"], true);
    assert_eq!(decision.checks["latency"]["pass"], true);
    assert_eq!(decision.checks["load"]["pass"], true);
    assert_eq!(decision.checks["load"]["measured"], true);
    // 9/h moves onto 3 x 5/h; the three sustained 3 x 20/h.
    assert_eq!(decision.checks["load"]["moved_requests_per_hour"], 9.0);
    assert_eq!(decision.checks["load"]["remaining_requests_per_hour"], 15.0);
    assert_eq!(
        decision.checks["load"]["remaining_peak_sustained_per_hour"],
        60.0
    );
}

#[test]
fn quorum_counts_only_healthy_advisors_and_applies_while_trading() {
    let now = 2_000_000.0;
    let stats = stats(now, 9, 5, 20);
    let short = admission(present(&[true, false, true]), true, Some(&stats), now);
    assert!(!short.admit);
    assert_eq!(short.quorum_size, 2);
    assert!(short.reason.contains("only 2 healthy"), "{}", short.reason);
    assert_eq!(short.advisors_present, vec!["LlamaCppSM00", "LlamaCppQC04"]);

    let idle = admission(present(&[true, false, true]), false, Some(&stats), now);
    assert!(idle.admit, "no trading, no advisor quorum to keep");
}

#[test]
fn an_advisor_slower_than_its_own_baseline_refuses_the_window() {
    let now = 2_000_000.0;
    let mut stats = stats(now, 9, 5, 20);
    stats
        .latency
        .insert("LlamaCppN1SDP".to_string(), latency(2_500.0, 2_000.0));
    let decision = admission(present(&[true, true, true]), true, Some(&stats), now);
    assert!(!decision.admit);
    assert_eq!(decision.checks["latency"]["slow"], json!(["LlamaCppN1SDP"]));
    assert!(
        decision.reason.contains("LlamaCppN1SDP"),
        "{}",
        decision.reason
    );

    // Without samples there is nothing to compare: the check does not block.
    stats.latency.remove("LlamaCppN1SDP");
    let decision = admission(present(&[true, true, true]), true, Some(&stats), now);
    assert!(decision.admit, "{}", decision.reason);
    assert_eq!(
        decision.checks["latency"]["advisors"]["LlamaCppN1SDP"]["verdict"],
        "insufficient_samples"
    );
}

#[test]
fn the_load_check_refuses_when_the_remaining_advisors_cannot_absorb_it() {
    let now = 2_000_000.0;
    // 30/h moves onto 3 x 5/h; the three never sustained more than 3 x 6/h.
    let stats = stats(now, 30, 5, 6);
    let decision = admission(present(&[true, true, true]), true, Some(&stats), now);
    assert!(!decision.admit);
    assert_eq!(decision.checks["load"]["pass"], false);
    assert!(
        decision.reason.contains("requests/h"),
        "{}",
        decision.reason
    );

    // No throughput measured: the check reports it and does not block.
    let decision = admission(present(&[true, true, true]), true, None, now);
    assert!(decision.admit, "{}", decision.reason);
    assert_eq!(decision.checks["load"]["measured"], false);
}

#[test]
fn admission_depends_on_measurements_not_on_the_hour_of_day() {
    // Owner rule: no hour is quiet. The same measurements give the same
    // decision whatever the clock says.
    let base = 2_000_000.0;
    for offset_hours in [0.0, 3.0, 7.5, 13.0, 21.0] {
        let now = base + offset_hours * 3_600.0;
        let pass = admission(
            present(&[true, true, true]),
            true,
            Some(&stats(now, 9, 5, 20)),
            now,
        );
        let fail = admission(
            present(&[true, true, true]),
            true,
            Some(&stats(now, 30, 5, 6)),
            now,
        );
        assert!(pass.admit && !fail.admit, "hour offset {offset_hours}");
        assert_eq!(
            pass.checks,
            admission(
                present(&[true, true, true]),
                true,
                Some(&stats(base, 9, 5, 20)),
                base
            )
            .checks
        );
    }
}

// -- registry: exclusion, start-up, in-flight counting -------------------------

#[tokio::test]
async fn a_window_holds_out_the_endpoint_and_every_endpoint_on_its_host() {
    let registry = loaded_with(WindowState::Absent).await;
    let config = config();
    let by_name = |name: &str| {
        config
            .providers
            .iter()
            .find(|profile| profile.name == name)
            .expect("profile")
            .clone()
    };
    assert!(registry.excludes_profile(&by_name(SM01)));
    assert!(
        registry.excludes_profile(&by_name("GailTrainedSM01")),
        "same host, same GPU"
    );
    assert!(!registry.excludes_profile(&by_name("LlamaCppSM00")));
    assert!(registry.excludes_url(SM01_TRAINED_URL));
    assert!(!registry.excludes_url(SM00_URL));
    assert!(registry.suppresses_telemetry(&by_name(SM01)));
    let excluded = registry
        .exclusion_for_profile(&by_name(SM01))
        .expect("held out");
    assert_eq!(excluded.state, Some(WindowState::Absent));
    assert!(is_maintenance_error(&excluded.message()));

    // Draining: held out of new work, but outcomes of calls still in flight
    // are real evidence.
    let draining = loaded_with(WindowState::Draining).await;
    assert!(draining.excludes_profile(&by_name(SM01)));
    assert!(!draining.suppresses_telemetry(&by_name(SM01)));
}

#[tokio::test]
async fn without_an_allow_list_nothing_is_loaded_or_excluded() {
    let config = config_with(&[]);
    let registry = AdvisorMaintenance::memory(&config, "serve");
    registry.memory_put_window(window("w1", WindowState::Absent, now_ts()));
    registry.load_before_routing().await;
    assert!(!registry.is_enabled());
    assert!(registry.is_loaded());
    assert!(!registry.excludes_profile(&config.providers[0]));
    assert!(registry.guard_profile(&config.providers[0]).is_ok());
    assert!(registry.prometheus().is_empty());
}

#[tokio::test]
async fn until_the_first_load_succeeds_allow_listed_endpoints_stay_out() {
    // A process restarted while the database is unreachable cannot know
    // whether a window is open: it must not route to the endpoint.
    let config = config();
    let registry = AdvisorMaintenance::memory(&config, "mirror-worker");
    registry.memory_fail_loads(true);
    registry.load_before_routing().await;
    assert!(!registry.is_loaded());
    let excluded = registry
        .exclusion_for_profile(&config.providers[0])
        .expect("held out until loaded");
    assert_eq!(excluded.state, None);
    assert!(
        excluded
            .message()
            .contains("until the maintenance state is read")
    );
    assert!(registry.suppresses_telemetry(&config.providers[0]));
    assert!(
        !registry.excludes_profile(&config.providers[2]),
        "endpoints no window can name keep routing"
    );

    registry.memory_fail_loads(false);
    registry.sync_once(false).await.expect("sync");
    assert!(registry.is_loaded());
    assert!(!registry.excludes_profile(&config.providers[0]));
}

#[tokio::test]
async fn a_process_that_cannot_reread_the_state_holds_the_endpoints_out() {
    // The controller stops waiting for a process whose heartbeat is stale;
    // by then that process must already have stopped routing to the
    // allow-listed endpoints, since it may not have seen a new window.
    let mut config = config();
    config.advisor_maintenance.poll_interval_ms = 100;
    config.advisor_maintenance.heartbeat_stale_polls = 3;
    let registry = AdvisorMaintenance::memory(&config, "mirror-worker");
    registry.sync_once(false).await.expect("sync");
    assert!(registry.is_current());
    assert!(!registry.excludes_profile(&config.providers[0]));
    registry.memory_fail_loads(true);
    tokio::time::sleep(Duration::from_millis(250)).await;
    assert!(registry.sync_once(false).await.is_err());
    assert!(!registry.is_current());
    assert_eq!(
        registry
            .exclusion_for_profile(&config.providers[0])
            .map(|excluded| excluded.state),
        Some(None),
        "held out while the state is stale"
    );
    assert!(!registry.excludes_profile(&config.providers[2]));
    assert_eq!(registry.window_status(SM01)["current"], false);
    registry.memory_fail_loads(false);
    registry.sync_once(false).await.expect("sync");
    assert!(!registry.excludes_profile(&config.providers[0]));
}

#[tokio::test]
async fn a_restarted_process_sees_an_open_window_before_its_first_routing_decision() {
    let config = config();
    let opener = AdvisorMaintenance::memory(&config, "serve");
    opener.memory_put_window(window("w1", WindowState::Absent, now_ts()));
    let restarted = opener.memory_peer(&config, "trainer-worker", "pod-t");
    assert!(
        restarted.excludes_profile(&config.providers[0]),
        "not loaded yet: held out"
    );
    restarted.load_before_routing().await;
    assert!(restarted.is_loaded());
    assert_eq!(
        restarted
            .exclusion_for_profile(&config.providers[0])
            .and_then(|excluded| excluded.state),
        Some(WindowState::Absent)
    );
}

#[tokio::test]
async fn guards_count_calls_in_flight_and_refuse_held_out_endpoints() {
    let config = config();
    let registry = AdvisorMaintenance::memory(&config, "serve");
    registry.sync_once(false).await.expect("sync");
    let first = registry
        .guard_profile(&config.providers[0])
        .expect("serving");
    let trained = registry.guard_url(SM01_TRAINED_URL).expect("serving");
    let other = registry
        .guard_profile(&config.providers[2])
        .expect("serving");
    assert_eq!(registry.local_in_flight(SM01), 2, "both calls use the host");
    drop(other);
    assert_eq!(registry.local_in_flight(SM01), 2);
    drop(trained);
    assert_eq!(registry.local_in_flight(SM01), 1);

    registry.memory_put_window(window("w1", WindowState::Draining, now_ts()));
    registry.sync_once(false).await.expect("sync");
    let refused = registry
        .guard_profile(&config.providers[0])
        .err()
        .expect("draining: no new work");
    assert_eq!(refused.state, Some(WindowState::Draining));
    assert_eq!(
        registry.local_in_flight(SM01),
        1,
        "the earlier call finishes"
    );
    drop(first);
    assert_eq!(registry.local_in_flight(SM01), 0);
}

// -- requests and the shared lifecycle -----------------------------------------

#[tokio::test]
async fn begin_drains_until_every_process_acknowledged_then_ends_through_a_probe() {
    let config = config();
    let serve = AdvisorMaintenance::memory(&config, "serve");
    let mirror = serve.memory_peer(&config, "mirror-worker", "pod-m");
    let trainer = serve.memory_peer(&config, "trainer-worker", "pod-t");
    let elm = serve.memory_peer(&config, "elm-trainer-worker", "pod-e");
    for process in [&serve, &mirror, &trainer, &elm] {
        process.sync_once(false).await.expect("sync");
    }
    // The mirror worker has a call in flight when the window opens.
    let in_flight = mirror.guard_url(SM01_TRAINED_URL).expect("serving");

    let opened = serve
        .begin(
            SM01,
            &begin_request("w1", 600, Some(120)),
            Some("gail-advisor-maintenance"),
            admitted(),
        )
        .await
        .expect("begin");
    assert_eq!(opened.state, WindowState::Draining);
    assert!((opened.drain_deadline_ts - opened.begun_ts - 120.0).abs() < 1e-6);
    assert!(serve.excludes_profile(&config.providers[0]), "no new work");

    for process in [&mirror, &trainer, &elm] {
        process.sync_once(false).await.expect("sync");
    }
    assert!(
        mirror.guard_url(SM01_URL).is_err(),
        "every process stops assigning"
    );
    assert!(trainer.excludes_url(SM01_URL));
    serve.sync_once(true).await.expect("control");
    let status = serve.window_status(SM01);
    assert_eq!(status["state"], "draining");
    assert_eq!(status["in_flight"], 1);
    assert_eq!(status["replicas_expected"], 4);
    assert_eq!(status["acknowledged_by"].as_array().map(Vec::len), Some(4));
    let roles: HashSet<&str> = status["acknowledged_by"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|ack| ack["role"].as_str())
        .collect();
    assert_eq!(
        roles,
        HashSet::from([
            "serve",
            "mirror-worker",
            "trainer-worker",
            "elm-trainer-worker"
        ])
    );

    // The in-flight call finishes: every process is idle, the window is absent.
    drop(in_flight);
    mirror.sync_once(false).await.expect("sync");
    serve.sync_once(true).await.expect("control");
    let absent = serve.memory_window("w1").expect("stored");
    assert_eq!(absent.state, WindowState::Absent);
    assert!(absent.acknowledged_ts.is_some());
    assert_eq!(serve.window_status(SM01)["state"], "absent");
    assert_eq!(serve.window_status(SM01)["in_flight"], 0);

    // extend is capped by max_window_seconds.
    let extended = serve
        .extend(
            SM01,
            &MaintenanceRequest {
                action: "extend".to_string(),
                window_id: Some("w1".to_string()),
                expected_seconds: Some(1_000_000),
                ..MaintenanceRequest::default()
            },
        )
        .await
        .expect("extend");
    assert_eq!(extended.expires_ts, extended.max_expires_ts);
    assert!(
        (extended.max_expires_ts
            - extended.begun_ts
            - config.advisor_maintenance.max_window_seconds as f64)
            .abs()
            < 1e-6
    );

    // end -> returning -> probe -> serving.
    serve
        .end(
            SM01,
            &MaintenanceRequest {
                action: "end".to_string(),
                window_id: Some("w1".to_string()),
                ..MaintenanceRequest::default()
            },
        )
        .await
        .expect("end");
    serve.sync_once(true).await.expect("control");
    assert_eq!(serve.window_status(SM01)["state"], "returning");
    assert!(serve.suppresses_telemetry(&config.providers[0]));
    serve.sync_once(true).await.expect("control: probe started");
    serve.sync_once(true).await.expect("control: probe applied");
    let status = serve.window_status(SM01);
    assert_eq!(status["state"], "serving", "{status}");
    assert_eq!(status["window_state"], "serving");
    assert_eq!(status["last_probe"]["ok"], true);
    assert!(!serve.excludes_profile(&config.providers[0]));
    mirror.sync_once(false).await.expect("sync");
    assert!(
        mirror.guard_url(SM01_URL).is_ok(),
        "back in routing everywhere"
    );

    let metrics = serve.prometheus();
    assert!(
        metrics.contains("gail_advisor_maintenance_loaded 1"),
        "{metrics}"
    );
    assert!(
        metrics.contains(
            "gail_advisor_maintenance_state{endpoint=\"LlamaCppSM01\",state=\"serving\"} 1"
        ),
        "{metrics}"
    );
    for event in ["begun", "absent", "returning", "ended"] {
        assert!(
            metrics.contains(&format!(
                "gail_advisor_maintenance_events_total{{endpoint=\"LlamaCppSM01\",event=\"{event}\"}} 1"
            )),
            "{event}: {metrics}"
        );
    }
}

#[tokio::test]
async fn a_failed_return_probe_hands_the_endpoint_back_to_health_checks() {
    let mut config = config();
    config.advisor_maintenance.return_probe_seconds = 0;
    let serve = AdvisorMaintenance::memory(&config, "serve");
    serve.set_probe(Arc::new(|_profile| {
        Box::pin(async {
            Probe {
                ts: now_ts(),
                ok: false,
                detail: "/health: connection refused".to_string(),
            }
        })
    }));
    let mut returning = window("w1", WindowState::Returning, now_ts());
    returning.returning_since_ts = Some(now_ts());
    returning.end_reason = Some("expired".to_string());
    serve.memory_put_window(returning);
    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    loop {
        serve.sync_once(true).await.expect("control");
        if serve.memory_window("w1").expect("stored").state == WindowState::Serving {
            break;
        }
        assert!(std::time::Instant::now() < deadline, "probe never applied");
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let ended = serve.memory_window("w1").expect("stored");
    assert_eq!(ended.last_probe.as_ref().map(|probe| probe.ok), Some(false));
    assert!(
        ended
            .end_reason
            .as_deref()
            .is_some_and(|reason| reason.starts_with("expired; return probe failed")),
        "{:?}",
        ended.end_reason
    );
}

#[tokio::test]
async fn a_drain_that_misses_the_ack_deadline_is_refused_and_the_endpoint_serves() {
    let config = config();
    let serve = AdvisorMaintenance::memory(&config, "serve");
    let mirror = serve.memory_peer(&config, "mirror-worker", "pod-m");
    mirror.sync_once(false).await.expect("sync");
    let _stuck = mirror.guard_url(SM01_URL).expect("serving");
    serve
        .begin(SM01, &begin_request("w1", 600, Some(1)), None, admitted())
        .await
        .expect("begin");
    mirror.sync_once(false).await.expect("sync");
    tokio::time::sleep(Duration::from_millis(1_100)).await;
    mirror.sync_once(false).await.expect("sync");
    serve.sync_once(true).await.expect("control");
    let status = serve.window_status(SM01);
    assert_eq!(status["state"], "serving", "{status}");
    assert_eq!(status["window_state"], "refused");
    let reason = status["refused_reason"].as_str().expect("reason");
    assert!(
        reason.contains("drain did not finish within 1 s"),
        "{reason}"
    );
    assert!(reason.contains("1 request(s) still in flight"), "{reason}");
    assert!(!serve.excludes_profile(&config.providers[0]));
    // A new window can be requested afterwards.
    assert!(
        serve
            .begin(SM01, &begin_request("w2", 600, None), None, admitted())
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn begin_validates_is_idempotent_and_refuses_a_second_window() {
    let serve = AdvisorMaintenance::memory(&config(), "serve");
    let missing_id = MaintenanceRequest {
        action: "begin".to_string(),
        expected_seconds: Some(60),
        ..MaintenanceRequest::default()
    };
    assert!(matches!(
        serve.begin(SM01, &missing_id, None, admitted()).await,
        Err(RequestError::BadRequest(_))
    ));
    assert!(matches!(
        serve
            .begin(SM01, &begin_request("w1", 0, None), None, admitted())
            .await,
        Err(RequestError::BadRequest(_))
    ));
    let first = serve
        .begin(SM01, &begin_request("w1", 600, None), None, admitted())
        .await
        .expect("begin");
    let again = serve
        .begin(SM01, &begin_request("w1", 600, None), None, admitted())
        .await
        .expect("same id: the open window");
    assert_eq!(again.begun_ts, first.begun_ts);
    match serve
        .begin(SM01, &begin_request("w2", 600, None), None, admitted())
        .await
    {
        Err(RequestError::Conflict(active)) => assert_eq!(active.window_id, "w1"),
        other => panic!("expected a conflict, got {other:?}"),
    }
    // extend/end must name the open window when they name one.
    let other_id = MaintenanceRequest {
        action: "end".to_string(),
        window_id: Some("w2".to_string()),
        ..MaintenanceRequest::default()
    };
    assert!(matches!(
        serve.end(SM01, &other_id).await,
        Err(RequestError::Conflict(_))
    ));
}

#[tokio::test]
async fn a_refused_admission_is_recorded_and_the_endpoint_keeps_serving() {
    let config = config();
    let serve = AdvisorMaintenance::memory(&config, "serve");
    let refusal = Admission {
        admit: false,
        reason: "only 2 healthy advisor(s) would remain; the minimum is 3".to_string(),
        ..admitted()
    };
    let window = serve
        .begin(SM01, &begin_request("w1", 600, None), None, refusal)
        .await
        .expect("a decision, not an error");
    assert_eq!(window.state, WindowState::Refused);
    assert!(!serve.excludes_profile(&config.providers[0]));
    let status = serve.window_status(SM01);
    assert_eq!(status["admit"], false);
    assert_eq!(status["state"], "serving");
    assert!(
        status["admit_reason"]
            .as_str()
            .is_some_and(|reason| reason.contains("only 2 healthy"))
    );
    assert!(matches!(
        serve.extend(SM01, &begin_request("w1", 60, None)).await,
        Err(RequestError::NotActive(Some(_)))
    ));
}

#[tokio::test]
async fn status_has_the_documented_fields() {
    let serve = AdvisorMaintenance::memory(&config(), "serve");
    let idle = serve.window_status(SM01);
    for key in [
        "endpoint",
        "loaded",
        "replicas_expected",
        "state",
        "window_id",
        "in_flight",
        "acknowledged_by",
    ] {
        assert!(idle.get(key).is_some(), "idle status lacks {key}: {idle}");
    }
    assert_eq!(idle["state"], "serving");
    serve
        .begin(SM01, &begin_request("w1", 600, None), None, admitted())
        .await
        .expect("begin");
    serve.sync_once(true).await.expect("control");
    let open = serve.window_status(SM01);
    for key in [
        "endpoint",
        "window_id",
        "state",
        "window_state",
        "maintenance_reason",
        "admit",
        "admit_reason",
        "checks",
        "begun_ts",
        "acknowledged_ts",
        "expires_ts",
        "max_expires_ts",
        "drain_deadline_ts",
        "in_flight",
        "replicas_expected",
        "replicas",
        "acknowledged_by",
        "advisors_present",
        "quorum_size",
        "quorum_minimum",
        "last_probe",
        "last_sync_ts",
        "last_sync_error",
    ] {
        assert!(open.get(key).is_some(), "status lacks {key}: {open}");
    }
    let ack = &open["acknowledged_by"][0];
    for key in ["replica_id", "role", "image", "acked_ts", "in_flight"] {
        assert!(ack.get(key).is_some(), "ack lacks {key}: {ack}");
    }
}

#[test]
fn token_comparison_matches_only_the_exact_token() {
    assert!(token_matches("maintenance-example", "maintenance-example"));
    assert!(!token_matches("maintenance-example", "maintenance-examplf"));
    assert!(!token_matches(
        "maintenance-example",
        "maintenance-example2"
    ));
    assert!(!token_matches("maintenance-example", ""));
    assert!(!token_matches("", ""), "an unset token matches nothing");
}

// -- start-up order: every role loads window state before it routes ------------

/// Source without whitespace, so the order checks survive reformatting.
fn compact(source: &str) -> String {
    source.chars().filter(|c| !c.is_whitespace()).collect()
}

/// The compacted `source` from the first `anchor` on.
fn from_anchor(source: &str, anchor: &str) -> String {
    let source = compact(source);
    let anchor = compact(anchor);
    let at = source
        .find(&anchor)
        .unwrap_or_else(|| panic!("{anchor} not found"));
    source[at..].to_string()
}

/// `first` occurs in `source` before `then` (both must occur).
fn occurs_before(source: &str, first: &str, then: &str) -> bool {
    match (source.find(&compact(first)), source.find(&compact(then))) {
        (Some(first), Some(then)) => first < then,
        _ => false,
    }
}

#[test]
fn serve_loads_window_state_before_the_trading_bridge_starts() {
    let source = include_str!("../orchestration.rs");
    let build = from_anchor(source, "async fn build(");
    let load = "advisor_maintenance.load_before_routing().await";
    assert!(occurs_before(&build, load, "let preliminary = Self {"));
    assert!(occurs_before(&build, load, "TradingBridge::start("));
    assert!(occurs_before(&build, load, "runtime.spawn();"));
    // Serve's constructors all go through `build`.
    let new = from_anchor(source, "pub async fn new_with_model_credential_key(");
    assert!(occurs_before(&new, "Self::build(", "async fn build("));
    let main = from_anchor(include_str!("../main.rs"), "RuntimeRole::Serve => {");
    assert!(occurs_before(&main, "GailService::new(", "build_router("));
}

#[test]
fn mirror_worker_loads_window_state_before_its_first_sample() {
    let run = from_anchor(include_str!("../mirror_worker.rs"), "pub async fn run(");
    let start = "AdvisorMaintenance::start_for_role(&config, \"mirror-worker\"";
    assert!(occurs_before(&run, start, "'worker: loop {"));
    assert!(occurs_before(&run, start, "validate_and_record("));
    assert!(occurs_before(&run, start, "active_trained_target("));
}

#[test]
fn trainer_worker_loads_window_state_before_choosing_a_serving_target() {
    let run = from_anchor(include_str!("../trainer_worker.rs"), "pub async fn run(");
    let start = "AdvisorMaintenance::start_for_role(&config, \"trainer-worker\"";
    assert!(occurs_before(&run, start, "acquire_training_worker_lock"));
    assert!(occurs_before(&run, start, "select_serving_target("));
}

#[test]
fn elm_trainer_worker_loads_window_state_before_it_starts_work() {
    let run = from_anchor(include_str!("../elm/worker.rs"), "pub async fn run(");
    let start = "AdvisorMaintenance::start_for_role(&config, \"elm-trainer-worker\"";
    assert!(occurs_before(&run, start, "ModelRegistry::open("));
    assert!(occurs_before(&run, start, "loop {"));
}
