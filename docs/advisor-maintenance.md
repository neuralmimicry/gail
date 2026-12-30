# Advisor maintenance windows

A training runner on a GPU host sometimes has to stop the host's llama.cpp server. A maintenance window tells Gail first. Gail then drains the endpoint and treats its absence as expected: callers wait for no timeouts, and the endpoint is not marked unhealthy, rescored or demoted afterwards.

The implementation is in `src/advisor_maintenance.rs`.

## Runner protocol

All calls use `Authorization: Bearer <token>`, where the token's `scopes` list `advisor_maintenance` explicitly (`*` does not count). The path is `/v1/internal/advisors/{endpoint}/maintenance`, and `{endpoint}` must be in `advisor_maintenance.allowed_endpoints`. Any other endpoint gets 403, and the refusal is logged.

1. **Begin.** `POST {"action":"begin","window_id":"<unique>","reason":"…","expected_seconds":N,"ack_timeout_seconds":T}`
   - The response carries `admit`, `reason` and `checks`.
   - With `admit: false` (`window_state: "refused"`), do not stop the server.
2. **Wait for absent.** Poll `GET` until `window_state` is `"absent"`; then stop the server.
   - If `window_state` becomes `"refused"`, the drain did not finish within `T` seconds. The endpoint is back in service and `refused_reason` says why.
3. **Extend.** If the work runs long, send `POST {"action":"extend","window_id":…,"expected_seconds":N}`. The new expiry is capped at `max_expires_ts`.
4. **End.** Start the server again and send `POST {"action":"end","window_id":…}`.
   - Gail probes `/health` and a one-token completion, then the endpoint returns to `"serving"`.
   - A runner that never sends `end` is covered by expiry at `expires_ts`, which has the same effect.

## States

| `state` | Routing | Telemetry |
|---|---|---|
| `draining` | no new work; calls in flight finish | recorded (real outcomes) |
| `absent` | skipped | not recorded |
| `returning` | skipped while Gail probes | not recorded |
| `serving` | normal | normal |

`absent` means every live Gail process has acknowledged the window with nothing in flight. The processes are serve, mirror-worker, trainer-worker and elm-trainer-worker; a process is live when it has sent a heartbeat within `heartbeat_stale_polls × poll_interval_ms`.

The window covers every provider whose `base_url` is on the named endpoint's host, for example a trained model served from the same GPU.

A process holds the allow-listed endpoints out in two cases:
- before its first successful read of the window state;
- whenever its last read is older than one poll less than the controller's heartbeat limit.

So a restarted process, or one cut off from Postgres, never routes to a server that may be stopped.

## Admission (measured data only)

The checks use measured data only. None of them treats any hour as quiet.

- **Quorum.** Without the endpoint, a round must still have at least `min(trading.advisor_early_quorum, trading.max_parallel_advisors)` distinct, healthy, admitted advisors. They are chosen as `select_providers` would choose them, so a twin serving the same model takes the free slot. This check does not apply while trading is off.
- **Latency.** Each remaining advisor's median `trading_advisory` latency over `latency_recent_seconds` must not exceed its own `latency_baseline_quantile` over `latency_baseline_seconds`.
- **Load.** The endpoint's mean hourly request rate over `load_lookback_seconds` is added to the remaining advisors' rate. The total must not exceed the sum of their highest hourly counts in the baseline window.

The checks read `gail_llm_interactions`. When an input has no data, the check passes and says so in `checks`.

## Configuration

```yaml
advisor_maintenance:
  allowed_endpoints: [LlamaCppSM01]
  max_window_seconds: 10800      # operational limit on one window, extensions included
  default_drain_timeout_seconds: 300
  return_probe_seconds: 300
  poll_interval_ms: 2000
  heartbeat_stale_polls: 3
  startup_wait_seconds: 30
  latency_recent_seconds: 3600
  latency_baseline_seconds: 604800
  latency_baseline_quantile: 0.9
  load_lookback_seconds: 86400
  history_seconds: 86400

security:
  api_tokens:
    - client_id: gail-advisor-maintenance
      token: ${GAIL_ADVISOR_MAINTENANCE_TOKEN}
      scopes: [advisor_maintenance]
```

Every Gail role needs the same `advisor_maintenance` block and `storage.postgres_dsn`. Only serve needs the token.

Gail creates two tables on first connect: `gail_advisor_maintenance_windows` and `gail_advisor_maintenance_heartbeats`. With no DSN, or with an empty `allowed_endpoints`, nothing is loaded, polled or excluded.

## Observability

- **Status.** `GET` on the endpoint path returns the status. `/v1/trading/status` carries the same object under `advisor_maintenance.endpoints`.
- **Metrics.** `gail_advisor_maintenance_loaded`, `gail_advisor_maintenance_state{endpoint,state}`, `gail_advisor_maintenance_in_flight{endpoint,replica}` and `gail_advisor_maintenance_events_total{endpoint,event}`.
- **Logs.** Gail logs one line per `begin`, `extend` and `end` request and one per state change.
