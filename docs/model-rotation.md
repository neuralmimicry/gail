# Model rotation

Gail keeps each local LLM endpoint (one host's `llama-cpp` unit) on the newest
release of its model family that fits the host. It finds new releases on the
Hugging Face Hub, chooses the best quantisation that fits each host, and
publishes the result as a plan. A oneshot on each host then downloads and
verifies the files, runs a canary and swaps the unit, with rollback if
anything fails.

Everything is off by default. `model_rotation.enabled: false` and
`mode: plan_only` mean that merging or deploying this code changes nothing
live until the configuration says so.

## Parts

| Part | Where | What it does |
|---|---|---|
| Catalog | `serve` role, `src/model_rotation/catalog.rs` | Polls the Hub (public API, unauthenticated, every `poll_interval_seconds`, at least 15 min apart). It lists the newest models from each family's `authors` and keeps chat LLMs only. It excludes ASR, image, SAE, aligner, drive, embedding, coder/maths/guard, VL/omni and `-Base` models, plus FP8/AWQ/GGUF derivatives. Candidates are ordered by generation (`Qwen4` > `Qwen3.8` > `Qwen3.5`), then size, then date. It finds the canonical `<Name>-GGUF` repo from a trusted publisher (`ggml-org`, then `Qwen`) and records every shard's size and LFS sha256, pinned to that repo's commit. It also records the llama.cpp PR the card requires. If a poll fails, the last good catalog stays in use (it is cached on disk too). |
| Planner | `serve` role, `planner.rs` | Plans each endpoint, newest generation only by default (`generation_fallback: false`). It picks the largest model, then the best quantisation in `preferred_quants` that fits the memory and disk budget. The fit uses the whole file size plus a KV allowance, unless a measured figure exists (see [Measured fit](#measured-fit)). GPU hosts get `-ngl 999 --n-cpu-moe N`, so attention, shared tensors and KV sit on the GPU and the experts of N layers stay in RAM. If nothing fits, the incumbent stays and the plan says why. |
| Plan | `plan_path` (default `/srv/gail-training/model-rotation/plan.json`) and `GET /v1/model-rotation/plan` | A versioned JSON contract, rewritten whenever its content changes. |
| Gate | `GET /v1/model-rotation/gate?host=H` | Reports whether H's endpoint is idle (no Gail request in flight or waiting on its profile) and covered by a healthy peer in the same `tier`. |
| Alias | `/v1/chat/completions` with model `qwen-latest` or `qwen` | Routes to a healthy endpoint serving the newest Qwen generation Gail has seen, rotating among equals. If none of those is healthy, older generations serve. Profiles with weight 0 (held out of the pool, e.g. qc01) are skipped, as are trained profiles that share a host group. Explicit model names keep their existing routes. |
| Executor | each host, `gail --role model-rotator` (oneshot, systemd timer), `executor.rs` | Moves the local unit toward the plan, as far as the mode allows. |
| Status | `<status_dir>/<host>.json`, read back by `serve` | Each executor run reports its state, the models served, the canary result (resident GiB, tok/s, JSON check) and any error. |

## Modes

The plan carries `model_rotation.mode`, and each executor carries
`model_rotation.executor.mode`. An executor acts on the lower of the two, so
either side can hold rotation back.

| Mode | Executor does |
|---|---|
| `plan_only` (default) | Reports `planned`. No downloads, no processes, no restarts. |
| `canary` | 1. Checks disk space, including `disk_margin_gib`.<br>2. Downloads from a LAN mirror (`mirror_dirs/<repo>/<file>`) or the Hub. Downloads resume, are pinned to the revision and are sha256-verified.<br>3. Reads `general.architecture` from the first GGUF shard and checks that the llama.cpp build knows it, so an old build is refused.<br>4. Starts a canary `llama-server` on `canary_port` with `--no-mmap`, so RSS is the true resident size.<br>5. Smoke-tests it: the reply must be a JSON object, and speed must be at least `min_tokens_per_second`.<br>6. Records the results. The production unit is never touched. |
| `rotate` | Everything in `canary`, then:<br>1. Takes the shared service-hook lock (`/run/lock/swarmhpc-service-hook.lock`, non-blocking).<br>2. Requires Gail's gate to be open.<br>3. Writes the drop-in `/etc/systemd/system/<unit>.service.d/60-gail-model-rotation.conf`, which replaces `ExecStart` with the model, alias, `serve_args` and the plan's extra args.<br>4. Runs `daemon-reload` and `try-restart`.<br>5. Waits for `/health`, requires `/v1/models` to list the new alias, and repeats the smoke test.<br>6. On any failure, restores the previous drop-in, restarts and re-checks health (`rolled_back`). |

If the host does not have enough free memory for a side-by-side canary:

- **`canary` mode** reports `canary_deferred_memory` and swaps nothing.
- **`rotate` mode, ordinary endpoint:** the swap itself is the canary, under
  the gate and with rollback.
- **`rotate` mode, unique-tier endpoint** (`unique_tier: true`, the n1sdp
  27B-class advisor): never swapped in place. It needs a side-by-side canary
  that passed, plus `allow_unique_tier_swap: true`. Without a healthy peer it
  is otherwise refused with exit 11.

Deleting the drop-in and restarting the unit returns the host to the model
Ansible rendered.

### Exit codes

These are the same codes the quiet-restart hooks use.

| Code | Meaning |
|---|---|
| 0 | Done or nothing to do: `keep`, `active`, `planned`, `canary_passed` or `rotated`. |
| 10 | Busy: the lock is held, or Gail has requests in flight. |
| 11 | No failover: no healthy peer covers the tier. |
| 12 | Refused: disk, a llama.cpp build without the architecture, a missing gate URL, lock or drop-in errors. |
| 13 | Unhealthy: the canary failed (incumbent untouched) or the unit was rolled back. |
| 14 | Pending: the plan is unavailable, a download is incomplete or failed its checksum, or the canary is deferred for memory. Retried on the next timer tick. |

## Measured fit

The conservative estimate counts every byte of every shard. Some releases
keep part of the file off-heap. The Qwen4-35B-A3B card says its 20B
per-layer-embedding n-gram table (IQ4_NL, about 10.5 GiB) is lazy-loaded
from disk. Every passed canary reports its RSS, and the planner uses the
largest RSS reported for that repo and quant. A canary on one big host can
therefore make the next plan fit smaller hosts. `measured_resident` in the
configuration can pin figures by hand.

## Configuration

```yaml
model_rotation:
  enabled: true                 # serve role: catalog, plan, probes, API, alias
  mode: plan_only               # plan_only | canary | rotate (written into plans)
  poll_interval_seconds: 21600  # Hub poll (>= 900)
  probe_interval_seconds: 60    # GET <profile base_url>/models per endpoint
  plan_path: /srv/gail-training/model-rotation/plan.json
  status_dir: /srv/gail-training/model-rotation/status
  catalog_cache_path: /srv/gail-training/model-rotation/catalog.json
  memory_headroom_gib: 4
  kv_cache_gib: 2
  disk_margin_gib: 10
  families:                     # default: one Qwen family as below
    - name: qwen
      authors: [Qwen]
      gguf_publishers: [ggml-org, Qwen]
      aliases: [qwen-latest, qwen]
      preferred_quants: [Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_K, Q3_K_M, Q2_K]
      generation_fallback: false
  endpoints:
    - host: qc00                # matches executor.host_id; profile defaults to host_group native-qc00
      tier: cpu-overflow        # failover peers share a tier
      ram_available_gib: 31
      current_resident_gib: 6   # freed by the swap
      disk_free_gib: 84
      current_model: "qwen3.5:9b"
      # gpu: true, vram_gib, vram_budget_gib, ram_budget_gib, unique_tier, allow_unique_tier_swap
  executor:                     # host side (gail --role model-rotator)
    host_id: qc00
    mode: plan_only
    plan_url: http://gail.../v1/model-rotation/plan   # or plan_path
    gail_base_url: http://gail...                       # for the gate
    gail_token_env: GAIL_MODEL_ROTATION_TOKEN           # bearer with the `status` scope
    models_dir: /var/lib/gail-models
    mirror_dirs: [/srv/gail-training/model-rotation/mirror]
    llama_server_bin: /opt/llama.cpp/build-centriq2400/bin/llama-server
    llama_service: llama-cpp
    serve_args: [--host, 0.0.0.0, --port, "18080", -c, "16384", --threads, "32", --metrics]
    service_port: 18080
    canary_port: 18089
    min_tokens_per_second: 2.0
```

`gail --config <file> --model-rotation-dry-run` fetches the live catalog once
and prints the catalog and plan as JSON. It does not need `enabled` and
publishes nothing.

## API and metrics

All routes need a bearer token with the `status` scope.

- `GET /v1/model-rotation`: catalog summary, plan, endpoint observations and
  host statuses.
- `GET /v1/model-rotation/plan`: the plan contract.
- `GET /v1/model-rotation/gate?host=H`: the gate decision.

Prometheus series:

- `gail_model_rotation_enabled{mode}`
- `gail_model_rotation_catalog_ok`
- `gail_model_rotation_catalog_age_seconds`
- `gail_model_rotation_latest_info{family,model}`
- `gail_model_rotation_endpoint_desired_info{host,action,desired,quant}`
- `gail_model_rotation_endpoint_up_to_date{host}`
- `gail_model_rotation_endpoint_served_generation{host}`
- `gail_model_rotation_endpoint_state_info{host,state}`

## Safety

- **Trading and advisors.** Rotation never edits trading gates, the advisor
  pool or the quorum (which equals the advisor count). The configured
  profiles stay as they are, so every advisor remains in the pool and an
  endpoint mid-swap is only briefly unhealthy. A rotated endpoint passes a
  canary (side by side, or in place with rollback) before it takes traffic
  again.
- **Quiet restarts.** Swaps happen only behind the shared service-hook lock,
  only when Gail reports the endpoint idle and covered by a healthy peer, one
  host at a time (the lock serialises hooks on a host; timers on different
  hosts each need their own peer coverage).
- **Secrets.** Hub access is unauthenticated, and no token is sent to the
  Hub. The executor's Gail token comes from an environment variable and is
  never logged.

## Evidence (10 December 2026)

`docs/model-rotation/evidence/plan-2026-12-10.json` is a live plan-only run.
It used the real Hub and the estate's measured capacities
(`estate-dry-run.yaml`).

- **Catalog:**
  - 14 Qwen candidates, 46 skipped.
  - Newest runnable: `Qwen/Qwen4-35B-A3B` (`qwen4_moe`, 40 layers, 3B
    active), from `ggml-org/Qwen4-35B-A3B-GGUF`.
  - Quants: Q2_K 26.0, Q4_K_M 30.6 and Q8_0 45.6 GiB.
  - The card requires llama.cpp PR 33626.
- **Conservative plan:**

  | Host | Plan |
  |---|---|
  | qc00 | Q4_K_M |
  | qc01 | Q8_0 |
  | sm00 | Q8_0, `--n-cpu-moe 35` |
  | n1sdp | Q2_K, `--n-cpu-moe 20` (unique tier: swap held) |
  | qc02–qc05, sm01 | Keep incumbent (does not fit) |

`plan-2026-12-10-if-ple-lazy.json` is a what-if run. It assumes the card's
lazy-loaded table is not resident; these figures are not measured.

| Host | What-if plan |
|---|---|
| qc00 | Q4_K_M |
| qc01 | Q8_0 |
| qc05 | Q2_K |
| sm00 | Q8_0 |
| sm01 | Q2_K |
| n1sdp | Q4_K_M |
| qc02, qc04 | Keep: disk (35 and 30 GiB free; Q2_K needs 36 GiB with margin) |
| qc03 | Keep: 0.5 GiB RAM short |

Every estate llama.cpp build is b11670 or older (built 15 October). They
predate `qwen4_moe`, so the executor refuses Qwen4 until the hosts'
llama.cpp is rebuilt (`refused_llama_cpp`, exit 12).
