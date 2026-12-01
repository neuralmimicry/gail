# Gail Operations Runbook

## LLM/SNN Mirror Bridge

Detailed LLM<->SNN mirror flow, including text->spike->AER transformation,
candidate promotion gates, and mirror-worker replay behaviour:

- [LLM_SNN_MIRROR_WORKFLOW.md](./LLM_SNN_MIRROR_WORKFLOW.md)

## Trading Bridge

Detailed OctoBot integration behavior, endpoint fallback order, and reliability
rules are documented in:

- [OCTOBOT_CONNECTIVITY.md](./OCTOBOT_CONNECTIVITY.md)

## Key Runtime Checks

### Gail service health

- `GET /api/health`
- `GET /v1/status/api-issues`
- `GET /v1/status/api-schema`
- `GET /metrics`

### Trading bridge health

- `GET /v1/trading/status`
- `GET /v1/trading/portfolio`
- `GET /v1/trading/positions`
- `GET /v1/trading/exchanges`
- `GET /v1/trading/currencies`
- `GET /v1/trading/api-schema`

### Cluster logs (Kubernetes)

- `kubectl --kubeconfig ~/.kube/config-continuum-gail -n gail logs deployment/gail`
- `kubectl --kubeconfig ~/.kube/config-continuum-gail -n gail logs deployment/gail-mirror-worker`
- `kubectl --kubeconfig ~/.kube/config-continuum-gail -n gail logs deployment/gail-trainer-worker`

## Common Failure Modes

### Sell skipped due to missing balance

Expected behavior now:

1. Gail triggers `POST /api/refresh_portfolio`.
2. Gail re-fetches portfolio using API/controller fallback chain.
3. Sell is skipped only if the balance remains missing/non-positive.

### Missing symbol/universe data

Expected Gail fallback order:

1. `/api/get_config_currency`
2. `/api/get_all_symbols/<exchange>`
3. `/api/currency_list` (pair-like symbols)
4. `/dashboard/first_symbol`

### Trading paused after an unreadable state file

Symptom: after a restart `GET /v1/trading/status` shows `"paused": true` and a
`state_restore_failure` object, `GET /v1/status/api-issues` has a critical
`state_restore_failed` issue, and the log has `could not be restored`.

Cause: `trading.data_path` existed but could not be read, or was not a valid
trading state (corrupt, truncated or the wrong JSON). Only a missing file is a
fresh start. Gail moved the file to `<data_path>.corrupt-<unix ms>` (never
deleted) and started paused so no orders are placed from incomplete state.

Recovery:

1. Read `state_restore_failure.error` and `quarantined_path`.
2. If the quarantined file is recoverable (for example a truncated tail), stop
   Gail, repair it, copy it back to `data_path`, and start Gail again. The pause
   is kept either way.
3. Otherwise accept the fresh state. Note that in-flight execution leases, the
   paper-qualification window, quant shadow evidence and trade history from the
   old file are not loaded; OctoBot history is re-imported on startup.
4. `POST /v1/trading/resume`. This clears `state_restore_failure` and resolves
   the API issue.

If `quarantined_path` is null, the file could not be moved aside either
(`quarantine_error` says why, typically directory permissions). Gail refuses to
persist over it until the move succeeds; fix access to the directory and the
next persist moves it and continues.

## Post-change validation checklist

1. Confirm `cargo fmt` passes.
2. Run trading tests in `src/trading/tests.rs` (or targeted wiremock tests).
3. Confirm `GET /v1/trading/exchanges` returns non-empty symbols.
4. Confirm `GET /v1/trading/api-schema` shows endpoint observations.
5. Confirm no persistent `sell skipped` events caused only by stale cache.
