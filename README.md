# Gail

Gail can enforce AI governance through [Aria](docs/aria.md), including request and response checks, incident monitoring and runtime policy controls. The integration uses HTTP and a dedicated assessment credential; no cyclic project dependency is introduced.

## Sponsor NeuralMimicry

Gail is the open-source shared AI middleware for NeuralMimicry services — consolidating multi-provider LLM routing, neuromorphic specialist access, AER translation, continuous fine-tuning, and an autonomous crypto-trading bridge in a single non-blocking Rust service. NeuralMimicry is an independent open-source initiative and we rely on community support to sustain this work.

**[☕ Support us on Crowdfunder](https://www.crowdfunder.co.uk/p/qr/aWggxwPW?utm_campaign=sharemodal&utm_medium=referral&utm_source=shortlink)**

---

Gail is the shared AI middleware for NeuralMimicry services. It consolidates LLM routing, provider orchestration, neuromorphic specialist access, AER translation, transcription, orchestration-status surfaces, and a live crypto-trading bridge — all in one non-blocking Rust service.

The service is designed so Refiner can delegate immediately, while Tracey and Continuum/NMC can consume the same HTTP contract without re-implementing provider selection or neuromorphic transport glue.

End-to-end implementation workflows are documented in [docs/PROJECT_WORKFLOWS.md](./docs/PROJECT_WORKFLOWS.md).
Context budgeting, queue backpressure, Ollama recovery, and trading intent
deduplication are documented in
[docs/INFERENCE_TRADING_RELIABILITY.md](./docs/INFERENCE_TRADING_RELIABILITY.md).

## Goals

- Remove duplicated LLM and neuromorphic service-interface code from product repositories.
- Keep high-level workflow logic in each product and move cross-cutting provider/service routing into one Rust service.
- Preserve Refiner features such as concurrent provider selection, persisted metrics, Ollama inventory visibility, transcription, and neuromorphic specialist routing.
- Improve latency and efficiency centrally so optimisations benefit every Gail client.
- Allow additional OpenAI-compatible providers, including NVIDIA NIM-hosted model families, without changing client integrations.
- Provide an intelligent, autonomous, observable crypto-trading bridge using multi-AI consensus and Type-2 fuzzy logic.

## Runtime Surface

Gail exposes the following endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /healthz` | Service health |
| `POST /v1/integrations/alexa` | "Alexa, ask Aaron" custom-skill endpoint (Amazon-signed, no bearer token; 404 unless `alexa.enabled`). See [integrations/alexa](integrations/alexa/README.md) |
| `POST /v1/llm/complete` | Workflow-aware multi-provider orchestration |
| `POST /v1/llm/direct-complete` | Direct provider invocation without orchestration |
| `POST /v1/messages` | Anthropic Messages API passthrough (non-streaming), recorded and mirrored to AARNN. See [Anthropic (Claude)](#anthropic-claude) |
| `POST /v1/llm/transcribe` | Speech-to-text proxy |
| `POST /v1/neuromorphic/analyze` | Specialist-engine task analysis |
| `POST /v1/neuromorphic/predict` | Neuromorphic score/prediction |
| `POST /v1/aer/encode` | Encode spikes/events into `AER1` payloads |
| `POST /v1/aer/decode` | Decode `AER1` payloads into spikes/events |
| `GET /v1/status/orchestration` | Provider, engine, and metrics status |
| `GET /v1/status/training?limit=10` | Bounded active trainer/Slurm state and recent result metadata (limit 1–25) |
| `GET /v1/status/api-schema` | Global adaptive API registry for remote integrations |
| `GET /v1/status/api-issues` | Active provider/API issues and Gail's current mitigations |
| `GET /metrics` | Prometheus text metrics for Gail API issue and provider health |
| `GET /v1/trading/status` | Trading bridge status snapshot |
| `GET /v1/trading/portfolio` | OctoBot portfolio holdings |
| `GET /v1/trading/positions` | Open OctoBot orders |
| `GET /v1/trading/history` | Recent executed trades |
| `GET /v1/trading/logs` | Activity log ring buffer |
| `GET /v1/trading/api-schema` | Adaptive OctoBot API schema and feedback reference |
| `GET /v1/trading/exchanges` | Available exchanges from OctoBot |
| `GET /v1/trading/currencies` | Available trading pairs |
| `GET /v1/trading/config` | Current trading configuration |
| `POST /v1/trading/config` | Update runtime trading configuration |
| `POST /v1/trading/pause` | Pause the evaluation loop |
| `POST /v1/trading/resume` | Resume the evaluation loop |
| `POST /v1/trading/override` | Inject an operator trade override |
| `POST /v1/trading/evaluate` | Trigger an immediate evaluation cycle |

Completion responses include `processing_time_estimate_ms` when Gail has prior
observations. Gail persists unified `llm`, `snn`, and `all` response-time
averages, and exposes the same buckets through orchestration status and
Prometheus metrics. The estimate is captured before routing begins, so callers
such as Refiner can show users an expected processing duration.

## What Moved From Refiner

| Capability | Gail | Refiner |
| --- | --- | --- |
| Direct provider HTTP adapters | Owns | Delegates |
| Concurrent provider orchestration | Owns | Delegates |
| Provider scoring and early-success selection | Owns | Delegates |
| Provider metrics persistence | Owns | Delegates |
| Ollama inventory and local-model visibility | Owns | Delegates |
| Transcription proxying | Owns | Delegates |
| Neuromorphic specialist routing | Owns | Delegates |
| AER encode/decode | Owns | Delegates |
| Workflow prompting and business logic | Shared input only | Owns |
| Jobs, UI, RAG, MCP, Jira, Confluence workflows | Not moved | Owns |

## Security Model

- Bearer-token authentication with per-client IDs.
- Route scopes: `health`, `llm`, `neuromorphic`, `aer`, `status`, `trading`, `trading_admin`, `teacher`.
- `POST /v1/internal/teacher/completions` requires the `teacher` scope and answers 403 unless `trainer.teacher.enabled` is set. It serves the trainer's teacher stage at the lowest priority. See [docs/trainer-teacher-distillation.md](docs/trainer-teacher-distillation.md).
- `/healthz` can be configured to allow or deny unauthenticated probes.
- `/v1/integrations/alexa` is the only public LLM route. It is disabled by default and, when enabled, accepts only requests carrying a valid Amazon `Signature-256` from the `echo-api.amazon.com` certificate, a fresh timestamp and a configured skill id. Answers run through `gail-auto` with Aria governance and ledger auditing under client id `alexa`.
- All `/v1/trading/*` read endpoints require the `trading` scope.
- All `/v1/status/*` endpoints require the `status` scope. Training status
  reports the active snapshot marker, its latest Slurm status-file state and
  heartbeat age, plus at most 25 recent result summaries. It does not scan
  historical snapshots or return trainer logs.
- Data from Binance and Bitget, and every dataset, manifest and model derived from it, is `personal_trading_only`: it serves the operator's own trading and is never published, exported or used for another principal ([details](docs/operations/elm.md#personal-trading-data)).
- All `/v1/trading/*` write endpoints (pause, resume, override, config POST, evaluate) additionally require either the `trading_admin` scope or a `client_id` listed in `trading.admin_client_ids` (default: `["pbisaacs"]`).
- When `aarnn_bridge` is enabled, Gail should call AARNN with its own Customers-issued service-account bearer token rather than a browser-style session.
- The supplied Ansible role publishes Gail behind TLS ingress and injects per-client bearer tokens for Refiner, Tracey, and Continuum/NMC.
- OctoBot credentials (password, API keys) are stored in Kubernetes Secrets and never logged.

## Local Development

Run Gail API service:

```bash
cargo run -- --config gail.yaml --role serve
```

Run the Rust tests:

```bash
cargo test
```

Run trading tests in CI-safe mode (no libtorch / no `tch` build):

```bash
scripts/test-trading-ci-safe.sh
# equivalent:
# cargo test --locked --lib trading:: --no-default-features --features ci-trading-tests
```

Run the dedicated workers:

```bash
cargo run -- --config gail.yaml --role mirror-worker
cargo run -- --config gail.yaml --role trainer-worker
```

The bundled [`gail.yaml`](./gail.yaml) is an example configuration. It supports `${ENV_VAR}` interpolation so secrets can stay outside the file.

## Container Image

Build the container image locally:

```bash
podman build \
  -t ghcr.io/neuralmimicry/gail:local .
```

By default, the Containerfile builds a local architecture-correct Gail `.deb` from the checked-out source and installs that package into the runtime image. This keeps source-based Ansible rollouts independent of GitHub Release availability while still exercising the same Debian package layout as published releases.

To build an image from a published GitHub Release package instead, pass a release selector:

```bash
podman build \
  --build-arg GAIL_VERSION=0.2.0 \
  -t ghcr.io/neuralmimicry/gail:0.2.0 .
```

`TARGETARCH` is mapped to Debian's `amd64` or `arm64` package names, with `dpkg --print-architecture` as a fallback for local Podman builds. Set `GAIL_VERSION=latest` to resolve the newest release asset, or set `GAIL_DEB_URL` to install a specific package URL directly.

For private GitHub repositories, set `GAIL_RELEASE_TOKEN` (for example via `--build-arg GAIL_RELEASE_TOKEN` with a token that has `repo` access). Gail then resolves release assets through the authenticated GitHub API instead of public release URLs.

The image keeps the existing container contract: it expects a config file at `/app/config/gail.yaml` unless `GAIL_CONFIG` is overridden, and it stores runtime data under `/app/data`.

## Debian Releases

The release workflow builds native Debian packages on the repo's self-hosted Linux runners for both X64 and ARM64:

- `gail_<version>_amd64.deb`
- `gail_<version>_arm64.deb`
- `SHA256SUMS`

Create a release by pushing a SemVer tag:

```bash
git tag v0.2.0
git push origin v0.2.0
```

The same workflow can be run manually from GitHub Actions with a `version` input. On each release run, the workflow derives the Gail version from the tag or manual input, updates `Cargo.toml` and `Cargo.lock` inside the runner workspace before building, and publishes the `.deb` files to a GitHub Release. This keeps the binary's `CARGO_PKG_VERSION`, the Debian package version, and the release tag aligned without requiring generated release edits to be committed back to the branch.

The package installs:

- `/usr/bin/gail`
- `/etc/gail/gail.yaml`
- `/etc/gail/gail.env`
- `/etc/gail/ai-routing-profiles.json`
- `/lib/systemd/system/gail.service`
- `/var/lib/gail/data`

Install and start a release package with:

```bash
sudo apt install ./gail_0.2.0_amd64.deb
sudo systemctl enable --now gail
```

Provider credentials, Gail bearer tokens, Ollama endpoints, and trading defaults belong in `/etc/gail/gail.env`. Persistent runtime state is written under `/var/lib/gail` because the systemd unit starts Gail with that working directory.

## Runtime model-provider credentials

The authenticated model-intake page is available at `/admin/model-intake`. The page itself contains no secrets; its API requires a Gail bearer token with the dedicated `model-admin` scope. The page keeps that token in memory only and does not put provider credentials in browser storage. Saved values are write-only: the API returns provider names and configured-field flags, never credential values.

Set `GAIL_MODEL_CREDENTIALS_ENCRYPTION_KEY` to a persistent 32-byte key encoded as 64 hexadecimal characters before enabling the page. Keep this key in the deployment secret manager and back it up securely; changing or losing it makes existing encrypted entries unreadable. Gail stores credentials at `storage.model_credentials_path` (default `./data/model_credentials/credentials.enc`) using AES-256-GCM, mode `0600`, atomic updates and a separate lock file. The storage directory must be on a durable volume shared by Gail API replicas and the trainer worker. Credential updates and revocations take effect without a deployment restart.

For Hugging Face downloads, save the access token as the `huggingface` provider token. Gail supplies it to local model-download children without redeployment. Slurm jobs retrieve the current token over TLS just before a download through a separate Gail API credential limited to `model-download`; the provider token is passed directly to `huggingface_hub` and never placed in a Slurm request, environment export, scheduler record, shared cache or durable log. Downloads use an immutable commit revision and record the model ID, revision and cache path with the training snapshot. Username and password fields are accepted and encrypted for providers that require them, while the current Hugging Face integration uses the access token. Use a narrowly scoped provider token and rotate or revoke it from the page when needed.

## Configuration Notes

- `providers`: shared LLM backends Gail can orchestrate.
- `providers` can include `openai`, `gemini`, `ollama`, `anthropic`, and OpenAI-compatible `nvidia` profiles backed by custom `base_url` values.
- Provider-level resource routing knobs are available per profile: `priority_bias`, `usage_penalty_decay_seconds`, `max_concurrent_requests`, `resource_cost_cpu`, `resource_cost_ram_mb`, `resource_cost_vram_mb`, and shared-host budgets (`host_group`, `host_cpu_budget`, `host_ram_budget_mb`, `host_vram_budget_mb`). Use the same `host_group` across Ollama instances on one physical host so Gail can avoid overcommitting CPU/RAM/VRAM.
- `orchestration.interactive_pool_max_in_flight` and `orchestration.solver_pool_max_in_flight` split global concurrency by workload class, so UI/direct/trading traffic cannot starve solver workflows (and vice versa). `orchestration.workload_pool_wait_timeout_ms` bounds global waits, while `candidate_queue_wait_timeout_ms` provides event-driven backpressure for provider/shared-host capacity.
- Oversized local-model histories are compacted before dispatch using the configured provider context window (or `default_local_context_window_tokens`). Gail preserves system policy and recent context, reserves output/safety tokens, and records an explicit omitted-history summary.
- Workflow model floors are configurable with `orchestration.interactive_model_floor_b` and `orchestration.solver_model_floor_b`. When `orchestration.strict_no_downgrade` is enabled, Gail rejects responses that fall below the configured/requested model size floor.
- Trading advisories use a reserved `orchestration.trading_pool_max_in_flight` capacity (or `GAIL_TRADING_POOL_MAX_IN_FLIGHT`) and are classified ahead of solver/research work. This keeps long Refiner/Conductor requests from consuming the advisory queue while candidate-level limits still enforce one request per native node.
- Admission waits are workload-specific: `interactive_pool_wait_timeout_ms` is kept short, while `solver_pool_wait_timeout_ms` and `trading_pool_wait_timeout_ms` provide long-lived independent queues. The class-specific `GAIL_*_POOL_WAIT_TIMEOUT_MS` variables override these values without changing per-candidate/native-host concurrency.
- Trading live execution can be safety-gated with `trading.live_execution_auto_gate_enabled`: the current build must have a valid paper-qualification window and a profitable latest backtest before Gail promotes paper intents to orders. A missing, expired, or failed gate leaves execution in paper/hold mode.
- Provider profiles can also bind to Tracey/NMC telemetry with `nmc_agent_id` and/or `nmc_host`, so Gail can down-rank or skip constrained hosts reported by NMC `/tracey/adaptive`.
- Gail keeps an Ollama local fallback candidate available when configured provider lists omit it, using `GAIL_OLLAMA_BASE_URL`/`GAIL_OLLAMA_MODEL` or the Continuum Ollama defaults. Ollama health checks use `/api/tags` by default to avoid false negatives on slower local models; enable `GAIL_OLLAMA_HEALTH_GENERATE_PROBE=true` when you need bounded generation probes in health checks.
- Ollama endpoint selection is adaptive. Gail tries the request/profile endpoint first, derives an HTTPS variant for public HTTP endpoints, and then tries `GAIL_OLLAMA_FALLBACK_BASE_URLS` plus the cluster-local Ollama service when the configured endpoint is not local. These attempts share one request budget instead of multiplying the timeout by the number of endpoints.
- When a request includes an explicit Ollama `base_url` (such as a provider profile bound to one integration pod), Gail keeps fallback scoped to that endpoint by default and does not fan out across other Ollama integration endpoints unless `GAIL_OLLAMA_ALLOW_CROSS_ENDPOINT_FALLBACK=true` is set.
- Local Ollama generation is tuned for higher-latency local inference by default: host-scoped `GAIL_OLLAMA_MAX_CONCURRENT_REQUESTS` (one limiter per `scheme://host:port`, capped at 256 hosts) defaults to `1`, `GAIL_OLLAMA_QUEUE_TIMEOUT_SECONDS` defaults to `20`, `GAIL_OLLAMA_SATURATION_BACKOFF_SECONDS` defaults to `20`, `GAIL_OLLAMA_TIMEOUT_SECONDS` defaults to `90`, `GAIL_OLLAMA_MAX_RETRIES` defaults to `0`, and `GAIL_OLLAMA_MAX_PREDICT` defaults to `512`. Queue-saturation signals place the affected endpoint into cooldown (and the whole Ollama family only when `GAIL_OLLAMA_FAMILY_SATURATION_BACKOFF=true`), while unrelated Ollama hosts continue in parallel. Runner exits receive one bounded respawn retry without extending the original request deadline.
- Ollama model resolution now excludes embedding/rerank models for `/api/generate` requests, so Gail will not route generation traffic to models such as `nomic-embed-text`.
- Ollama responses now emit local usage telemetry (`queue_wait_ms`, `inference_ms`, token estimates) inside response metadata. Gail feeds these metrics into candidate routing weights so queue-bound or slow local paths are down-ranked automatically.
- `gail-auto` dispatches providers in ranked waves. If a candidate reports quota, rate-limit, upstream HTTP 429, or transient upstream failures such as 502/503/504, Gail marks that provider family throttled for the request, records health and an API issue mitigation, and tries the next suitable provider family instead of surfacing the first failure.
- When every candidate is in transient cached backoff, Gail forces a bounded re-probe before degrading; tune probe width with `GAIL_TRANSIENT_BACKOFF_PROBE_CANDIDATES` (or `REFINER_AI_TRANSIENT_BACKOFF_PROBE_CANDIDATES`) to trade recovery speed vs. request fan-out.
- When every orchestrated non-interactive candidate fails or is in adaptive backoff, Gail records the issue and returns a degraded safety response instead of an upstream 502. Explicit JSON prompts and routing-tagged `json`/`structured_data` requests use `GAIL_AUTOMATION_CANDIDATE_TIMEOUT_SECONDS`/`automation_candidate_timeout_cap_seconds` to reach that fallback quickly, returning a valid hold/no-trade JSON payload so OctoBot and Refiner-style automation can continue safely while provider health recovers. Explicit single-provider requests still surface their real provider error.
- When OctoBot requests an `ExecutionPlan` JSON schema and every provider is unavailable, Gail returns a schema-valid empty plan (`{"steps":[]}`) instead of a trading-decision object, so OctoBot can fall back without Pydantic validation failures.
- Provider retirements, missing account functions, and authentication failures are classified separately from transient upstream failures, so Gail can stop repeating dead model/account paths while still trying healthy cloud or local alternatives.
- Gail records active API/provider issues without calling back into Refiner during Refiner-originated Gail failures. This prevents cyclic retry loops while still exposing the active mitigation and next retry window.
- Gail Trading's OctoBot and Refiner clients feed remote API failures and recoveries into the same issue registry, alongside the adaptive schema registry, so dashboard/Prometheus status covers trading dependencies as well as LLM providers.
- `specialists`: explicit neuromorphic engines. Use this when you have named SNN/AARNN backends to register.
- `aarnn_bridge`: mirrored Gail-to-AARNN LLM I/O bridge. Gail mirrors prompt-side and response-side text plus translated AER payloads to `POST /api/llm/mirror` and can optionally promote a future AARNN reply.
- `aarnn_bridge` queue controls (`queue_capacity`, `worker_count`, `enqueue_timeout_ms`, `candidate_wait_timeout_ms`) keep LLM↔SNN mirroring non-blocking while still allowing short bounded waits for candidate reply promotion.
- `docs/LLM_SNN_MIRROR_WORKFLOW.md`: end-to-end transform reference for how Gail maps LLM text to sensory spikes/AER payloads and processes AARNN candidate responses.
- `llm_ledger`: bounded non-blocking ledger queue for persisting every LLM interaction to JSONL and (optionally) Postgres.
- `mirror_worker`: separate polling worker that reads pending interactions from Postgres and mirrors them to AARNN/SNN.
- `trainer`: separate polling worker that snapshots interaction datasets, runs an external training command, and can rotate/register snapshots in Ollama.
- `trainer.exclude_providers` (default `["anthropic"]`): providers whose ledger rows never become training data. They are still recorded and mirrored to AARNN. Anthropic's terms do not allow its outputs to train other models, so keep `anthropic` in this list.
- `trainer.command_template` placeholders: `{snapshot}`, `{dataset}`, `{output}`, `{algorithm}`, `{device}`, `{cpu_threads}`, `{gpu_count}`.
- `scripts/trainer/qlora_sft.py`: reference QLoRA SFT trainer command for GPU nodes (requires Python ML dependencies in the runtime image).
- `trainer.teacher` (off by default): a larger teacher model (default `qwen-latest`) answers ledger prompts. Accepted answers become training targets for the small base, either replacing the recorded responses (`relabel`) or added next to them (`augment`). Teacher calls run only while Gail is idle and never enter the ledger. Every dataset line records its source. An invalid section never fails loading: it turns the teacher off (warning on serve, error on the trainer, which keeps training on recorded responses). See [docs/trainer-teacher-distillation.md](docs/trainer-teacher-distillation.md).
- `nmc_telemetry`: optional NMC/Tracey feed (`/tracey/adaptive`) that contributes live host pressure and constraint signals to provider ranking/execution decisions.
- `config/ai-routing-profiles.json`: shared workflow/keyword/provider routing contract used by Gail and mirrored in Refiner for offline fallback.
- `GAIL_ROUTING_PROFILES_PATH`: optional override for the routing contract path.
- `GAIL_AARNN_*` env vars: optional legacy auto-attach path for an AARNN backend, mirroring Refiner's previous automatic fallback behaviour.
- `storage.metrics_path`: persisted provider quality/latency metrics.
- `storage.adaptive_schema_path`: persisted adaptive API registry for provider, Refiner, AARNN, specialist, OctoBot, and trading feedback observations.
- `storage.api_issues_path`: persisted issue registry for provider/API failures, mitigations, recoveries, and Prometheus/dashboard visibility.
- `storage.postgres_dsn` or `GAIL_POSTGRES_DSN`: optional Postgres persistence for `gail_api_issues` and `gail_api_issue_snapshots`.
- `storage.llm_ledger_path`: local JSONL ledger path for recorded LLM interactions.
- `storage.trainer_output_path`: root directory for trainer datasets/snapshots/pipeline reports.
- `security.allow_unauthenticated_metrics`: allows Prometheus to scrape `/metrics` without sharing a bearer token. Keep it enabled only on trusted network paths.
- `security.allowed_request_endpoints` (default `[]`): extra provider endpoints that API callers may name in a request `base_url`. See [Request `base_url` policy](#request-base_url-policy).
- `orchestration.health_ttl_seconds`: cached provider-health TTL. Runtime quota health remains in backoff until this TTL expires, so later requests skip rate-limited candidates before probing them again.
- `storage.ollama_model_store_path`: cached Ollama model inventory summary.

## Anthropic (Claude)

Gail reaches Claude in two ways. Both use the key from an `anthropic` provider profile, or else `ANTHROPIC_API_KEY`. Callers send their Gail bearer token, never an Anthropic key.

- **Native passthrough: `POST /v1/messages`.** The body is an Anthropic Messages API request. Gail forwards it to `https://api.anthropic.com/v1/messages` unchanged, so every Messages API feature works (tools, images, documents, thinking, structured outputs, prompt caching). Gail passes on the caller's `anthropic-version` (default `2023-06-01`) and `anthropic-beta` headers, and returns Anthropic's status and body as they are. It retries 429, 5xx and 529 responses up to `LLM_MAX_RETRIES` times. `stream: true` is not supported yet and gets HTTP 400. Without a key the route returns 503. Point an Anthropic SDK or client at Gail by setting its base URL to Gail's address and its auth token to a Gail client token with the `llm` scope.
- **OpenAI-compatible routes.** Ask for model `anthropic/<model>`, or any `claude-*` model, on `/v1/chat/completions`, `/v1/responses` or `/v1/llm/direct-complete`. Gail converts the request to the Messages API: system and developer messages, tools and tool calls, images and PDFs (data URLs), JSON schema output and reasoning effort. It converts the reply back, with `reasoning_content` for thinking summaries.

Anthropic joins `gail-auto` orchestration only when you add an `anthropic` profile to `providers`. Each `/v1/messages` exchange is written to the LLM ledger as text, with `[image]` and `[document]` markers in place of media, and mirrored to AARNN like any other exchange. `trainer.exclude_providers` keeps these rows out of training data.

Optional environment settings for the OpenAI-compatible conversion: `ANTHROPIC_MAX_TOKENS` (default 16000), `ANTHROPIC_PROMPT_CACHE` (default on), `ANTHROPIC_SERVER_FALLBACKS` (default on; adds Anthropic's server-side refusal fallbacks on models that support them). `ANTHROPIC_TIMEOUT_SECONDS` (default 600) bounds each upstream call.

## Request `base_url` policy

`/v1/llm/complete`, `/v1/llm/direct-complete`, `/v1/chat/completions`, `/v1/responses`, `/v1/llm/transcribe` and `/v1/audio/transcriptions` accept an optional `base_url` that names the provider endpoint for that request. Gail holds provider credentials: profile `api_key` values and the `OPENAI_API_KEY`/`NVIDIA_API_KEY`/`ANTHROPIC_API_KEY` environment fallbacks. It therefore admits a request `base_url` only when the URL is one of these:

- exactly a configured provider endpoint: a `providers[].base_url`, the Ollama local fallback endpoint, or a provider's built-in default (`https://api.openai.com/v1`, `https://integrate.api.nvidia.com/v1`, `https://api.anthropic.com`);
- below an entry of `security.allowed_request_endpoints`. Scheme, host and port must be equal, and the path must equal the entry path or sit below it on a `/` boundary. For example, `https://llm.example.com/v1` admits `https://llm.example.com/v1/team-a`, but not `https://llm.example.com/v10` or `https://llm.example.com:8443/v1`.

Any other `base_url` gets HTTP 400 before Gail makes an outbound request. This includes URLs with user credentials (`user:pass@`), schemes other than `http`/`https`, and paths with percent-encoded `/`, `\` or `.`. Before use, Gail strips query strings, fragments and trailing slashes from admitted URLs. A scheme-less `host:port` means `http://host:port`.

Credentials follow configuration, not the request:

- An endpoint configured for the request's provider type keeps that profile's key, or the provider's environment key when the profile has none.
- An allow-listed endpoint receives only the `api_key`/`access_token` the caller sent, or no `Authorization` header at all. Gail never attaches its own provider keys to it, including to an endpoint configured for a different provider type.

Make allow-list entries as specific as possible. Each distinct URL under an entry is a separate routing candidate for metrics and health. The list is empty by default, so callers can then name only configured provider endpoints. Requests that omit `base_url` are unaffected.

```yaml
security:
  allowed_request_endpoints:
    - "https://llm.example.com/v1"
```

## Distributed CPU training with Slurm

Gail can hand a snapshot to an external, secret-free Slurm dispatcher through a
shared NFS spool. The deployment can start one rank on each of seven eligible
native nodes, assigning eight CPUs per rank (up to 56 training CPUs total).
The controller is excluded from training placement, and Slurm selects only
nodes that are idle at the start of each attempt.

`gail-qlora-sft` detects `SLURM_PROCID` and `SLURM_NTASKS`, deterministically
shards the dataset by rank, and writes rank-local adapters and reports to an
NFS coordination directory. Rank zero validates every tensor shape and creates
one sample-count-weighted federated average, then publishes the coherent
adapter, aggregate report, manifest, and `_SUCCESS` marker. Before launching
the ranks, the batch wrapper downloads the configured Hugging Face commit to a
shared cache and gives every rank that local snapshot in offline mode. Gail's
provider token is fetched just in time with the dedicated `model-download`
scope; the immutable source revision is recorded in rank and aggregate reports.
A snapshot is not marked trained in Postgres until that aggregate output
exists. Infrastructure
and Ollama-registration failures remain retryable. A LoRA/QLoRA row is marked
`trained` only after Ollama accepts the adapter and the serving alias is copied.
Gail never promotes an unchanged base-model fallback: rejected or unsupported
adapters retain their snapshot artifacts and return to the bounded retry queue.

The deployed TorchScript artifact must expose the real model's trainable LoRA
parameters and an adapter mapping compatible with the serving runtime. The
small bootstrap artifact used by deployment validation is only a pipeline
fixture: it is not a complete Qwen 3.5 4B training graph, and CPU execution
falls back from requested QLoRA SFT to unquantized LoRA SFT. Replace that
artifact before treating the output as production Qwen 3.5 QLoRA training.

Ollama's Safetensors adapter importer does not support the Qwen3.5 hybrid
or Qwen4 MoE architectures. A production adapter for either must therefore be converted to a
GGUF LoRA adapter with a pinned llama.cpp converter and configured through
`trainer.ollama_adapter_conversion_command`, or be served by a compatible
Transformers/vLLM node. Gail refuses the incompatible Safetensors request
before `/api/create`; it never promotes the unchanged base model as a
training result.

The production image ships `gail-convert-lora-to-gguf`, backed by the pinned
llama.cpp revision recorded in `/opt/gail-llama-converter/COMMIT`. The wrapper
requires a genuine PEFT adapter with paired `lora_A`/`lora_B` Safetensors
tensors, converts it with llama.cpp's architecture-aware exporter, and
verifies the GGUF header before `/api/create`. Set `GAIL_GGUF_BASE_MODEL_ID`
when the adapter records an Ollama tag instead of a Hugging Face model ID (the
Ansible deployment defaults this to `Qwen/Qwen3.5-4B`); the wrapper refuses an
ID from a different model family than the serving tag. Base-model families,
the Qwen4 LoRA targets and why a Qwen4-35B-A3B LoRA is heavy are described in
[docs/trainer-base-models.md](./docs/trainer-base-models.md). The legacy Rust
TorchScript development fixture is not a Qwen adapter and is deliberately
rejected; use the Python PEFT trainer or another genuine model-compatible
exporter to produce the input adapter.

## AARNN Bridge

Use `aarnn_bridge` when Gail should mirror every LLM input and output into an AARNN instance.

Detailed data-flow and transform documentation is in:

- [LLM_SNN_MIRROR_WORKFLOW.md](./docs/LLM_SNN_MIRROR_WORKFLOW.md)

- `endpoint` points at the AARNN web UI base URL; Gail appends `POST /api/llm/mirror`.
- `access_token` should be the Gail Customers-issued service-account bearer token.
- `response_preference` defaults to `llm_preferred`.
- `prefer_aarnn_when_confident` is available, but the current AARNN candidate reply is a deliberately low-confidence bootstrap echo until network-output decoding is mature.
- Mirroring runs through an internal bounded bus with parallel workers; when the queue is saturated, exchanges are dropped quickly instead of blocking the request path.

## Product Integration

### Refiner

Refiner now keeps its `LLMProvider` interface stable while routing direct and workflow-mode requests through Gail when `REFINER_GAIL_ENABLED=1` is set.

### Tracey

Tracey can consume Gail's neuromorphic and AER endpoints as a stable HTTP contract instead of embedding its own cross-service adapters. The service boundary is documented and tokenised so Tracey can attach later without copying Refiner internals.

### Continuum / NMC

NMC already owns AARNN and cloud-control orchestration concerns. Gail sits alongside that stack as the shared AI middleware layer for LLM, neuromorphic scoring, and AER translation so Continuum-facing tooling can call one service contract instead of product-specific glue. When `nmc_telemetry` is enabled, Gail also consumes NMC `/tracey/adaptive` pressure/constraint signals to steer provider ranking and avoid overloaded agents/hosts.

New-model discovery, comparative qualification and Continuum's staged model
deployment boundary are documented in
[the model intake and evaluation skill](./docs/operations/model-intake.md).

### AARNN

The AARNN bridge lets Gail mirror both prompt-side and response-side LLM traffic into AARNN so the attached network can be stimulated over time and, later, provide a candidate reply back into Gail's selection logic.

## Trading Bridge

The trading bridge (`src/trading/`) is a self-contained module that runs a background tokio evaluation loop alongside all existing Gail capabilities. It is disabled by default (`trading.enabled: false`) and can be enabled without restarting or touching any other Gail functionality.

The live safety model, economics assumptions, tuning guidance, and deployment
runbook are documented in [Trading effectiveness and execution safety](docs/trading-effectiveness.md).
Persistent shadow comparison, automatic quant parameter selection, promotion
guards, and operator log markers are documented in
[Quant shadow migration](docs/quant-shadow-migration.md).

### Architecture

```
Gail HTTP Server
  /v1/trading/* ←→ TradingBridge (Arc-shared state)
                         │
              ┌──────────┼───────────────────┐
              ▼          ▼                   ▼
        OctobotClient  RefinerClient   GailService
        (market data,  (RAG research)  (all AI providers)
         order mgmt)
              │                              │
              └─────── Background loop ──────┘
                  Every N seconds (default 60):
                  1. Fetch market snapshots + portfolio
                  2. Query Refiner for market research
                  3. Resolve paired LLM/quant USDT markouts
                  4. Use LLM primary + quant shadow, or restored quant primary
                  5. Run Type-2 fuzzy inference and risk gates
                  6. Apply confidence + net-edge gates
                  7. Reprice, lease intent, execute exact venue
                  8. Resolve fixed-horizon outcomes; persist state
```

### Evaluation Pipeline (one cycle)

Each evaluation runs the following pipeline steps in sequence:

**Step 1 — Market data** (`octobot.rs`)
OctoBot is queried for market snapshots (price, 24 h change %, 24 h volume), portfolio totals where available, and open orders. The client probes `/api/ping` at startup; Continuum deployments normally keep OctoBot native web auth disabled behind shared ingress auth, so Gail does not attempt the old non-existent JSON password-login endpoint. Up to 20 snapshots are fetched across all configured exchanges and currency filters. Gail records each OctoBot endpoint's observed shape, status, failures, and log-derived semantic hints in an adaptive API schema; optional routes that prove missing or temporarily bad are skipped for a short TTL while fallback routes are used. Each fetched snapshot is then ingested into Gail's incremental market datalake (JSONL + optional Postgres upsert) so historical context accumulates over time without re-pulling full datasets every cycle. On startup, Gail can run a one-time historical bootstrap/backfill when it detects a new build/schema state in datalake metadata, then return to normal incremental ingestion.

**Step 2 — Research** (`refiner.rs`)
The highest-signal market snapshot (scored by `|Δ%| × ln(volume+1)`) is used to build a Refiner RAG query from the `research_query_template`. Gail queries the configured RAG index (`research_index_name`) and can fan out additional source-biased queries in parallel using `site:<domain>` hints (for example `bloomberg.com`) from `research_site_hints`. Refiner's `/api/rag/query` endpoint returns ranked context passages (default top 5). Gail merges the contexts, de-duplicates matches, extracts publication dates from metadata/citations/URLs where available, and hands the texts to the AI advisors in one block of at most 1,800 bytes (`research_block.rs`):

- News texts are taken from all sources in turn, newest first within each, and share the room equally. One source is one feed address (`metadata.feed_url`) that Refiner reports; texts without it count as one unknown source. A date in the future counts as no date, and undated texts come last.
- The names of the sources are treated as foreign text, like the texts themselves: cleaned, on one line, short, and inside the marked block.
- A text that Refiner pins (`metadata.evidence_pinned`) comes first. Only such a text supplies the Fear & Greed value of the regime tags.
- If all news texts come from one source, or Refiner does not say from which, the question and the log say so. `/metrics` has the counts as `gail_trading_news_*`.

A missing or refused collection (404) and a service that is not ready (503) mean a round without news. Gail never writes to the collection: in a new installation, name its owner in Refiner's `REFINER_RESEARCH_FEEDS_OWNERS`.

**Step 3 — Multi-AI advisory** (`advisor.rs`)
`TradingAdvisor::consult_all()` deterministically validates, de-duplicates, ranks, and reduces market rows before firing a bounded set of Gail provider profiles in parallel. One wall-clock round deadline covers provider ranking, the first wave, and fallbacks. Completed responses are always retained; a valid early quorum cancels stragglers, while deadline expiry records unfinished work as failed coverage. Each provider receives a compact structured prompt containing market data, portfolio state, and research context, and is asked to respond with:
```json
{
  "action": "buy|sell|hold|strong_buy|strong_sell",
  "confidence": 0.0–1.0,
  "reasoning": "...",
  "suggested_amount_usd": null,
  "risk_score": 0.0–1.0,
  "risk_flags": [],
  "target_symbol": "BTC/USDT"
}
```
Providers are selected by quality weight and provider-family diversity, so a single rate-limited cloud family does not crowd out OpenAI/Gemini/Ollama alternatives. Prompts include datalake-derived symbol history (short/mid/long momentum, volatility, drawdown, and volume regime) alongside current snapshots. Responses are parsed defensively, schema-echo responses are rejected, and `AiConsensus` uses weighted voting with agreement, response coverage, and risk penalties before producing a signal in `[−1, +1]`.

**Step 4 — Type-2 fuzzy inference** (`fuzzy.rs`)
Five linguistic input variables are encoded from the gathered data:

| Variable | Range | Derivation |
| --- | --- | --- |
| `price_trend` | −1 to +1 | Blend of live `clamp(Δ% / 5, -1, 1)` and datalake momentum signal |
| `volume_ratio` | 0 to 2 | 24 h volume relative to its usual level (1 = normal), blended with the datalake volume regime |
| `ai_consensus` | −1 to +1 | Aggregated AI signal |
| `research_sentiment` | −0.25 to 0 | `−0.25 ×` the datalake's risk pressure. Research match scores measure relevance, not tone, so they do not move it |
| `portfolio_exposure` | 0 to 1 | Non-stablecoin fraction of portfolio |

Each variable has three linguistic terms with **interval Type-2 Gaussian membership functions** (lower/upper bounds encoding epistemic uncertainty). A rule base of 25 Mamdani rules fires against the five inputs and activates output terms (`strong_sell, sell, hold, buy, strong_buy`). Type reduction uses a simplified **Karnik-Mendel centroid** over the interval-weighted output terms to produce a crisp signal in `[−1, +1]` plus a confidence score.

**Step 5 — Decision blending** (`decision.rs`)
The fuzzy signal and AI consensus signal are blended with configurable weights (default: fuzzy 40%, AI 60%):
```
blended_signal     = fuzzy.signal × fuzzy_weight + ai.signal × ai_weight
blended_confidence = fuzzy.confidence × fuzzy_weight + ai.confidence × ai_weight
```

The rules cannot buy without the advisors. Each buy rule needs a bullish advisor signal or positive research, and the research input is never above 0. When the advisors hold, the rules' signal is at most 0.

Only advice about the traded coin counts. An advisor that recommends another coin, or none, counts as a hold without confidence for this one: it weakens the signal and adds nothing to the confidence.

Before risk gates run, Gail optionally applies **directional ROI feedback** from fixed-horizon markouts. Each outcome compares its fill/reference price with the exact exchange/symbol observation at `markout_horizon_seconds`, applies buy/sell direction, and subtracts modelled round-trip costs. Strong provider/symbol/regime performance can provide a bounded signal/confidence and expected-edge boost; weak performance dampens them.

Four sequential risk gates are applied before a trade is placed:
1. **Confidence gate**: `blended_confidence < fuzzy_confidence_threshold` → hold
2. **Position gate**: held non-cash assets ≥ `max_open_positions` and signal is buy → hold
3. **Cooldown gate**: time since last trade < `min_trade_interval_seconds` → hold
4. **Economics gate**: calibrated expected gross edge − round-trip fees/slippage < `minimum_net_edge_bps` → hold

Trade size scales with `signal_strength × confidence × net-edge strength` between `micro_trade_min_usd` and `micro_trade_max_usd`.

Action thresholds on the blended signal:
- `signal ≥ 0.65` → `strong_buy`
- `signal ≥ 0.20` → `buy`
- `signal ≤ −0.65` → `strong_sell`
- `signal ≤ −0.20` → `sell`
- otherwise → `hold`

**Second round** (`second_round.rs`)
What the advisors say first only names a coin and a side. Before an order, or its record on paper, the same advisors are asked again with new prices, without the news, and without anything of their first answer. The order comes from that answer alone: the full quorum has to answer, and the result has to be the same trade. Orders of the trend overlay do not wait for it. See [`docs/trading-maintenance-cadence.md`](docs/trading-maintenance-cadence.md).

**Step 6 — Execution** (`mod.rs`)
Gail evaluates decisions and has live execution enabled by default. Before any order it expires stale snapshots/advisories, refreshes the exact exchange/symbol price, rejects adverse drift, and rechecks expected net edge. It then refreshes exchange-scoped balances and, in strict mode, refuses venue fallback. An authority-tagged economic intent lease is atomically persisted before any mutating OctoBot endpoint. Each order is one request to OctoBot, whatever the answer; a sale names its quantity, from the holding that was just read.

Every order (signal, regime overlay, maker grid, BGB float) is first checked against the venue's minimum order size (`src/trading/venue_order_rules.rs`). The quantity is rounded down to the venue's step at the reference price, and the order is held when that quantity is zero, below the venue's minimum quantity, or costs less than the effective minimum: the largest of the venue's published minimum cost (Bitget `minTradeUSDT`, Binance `NOTIONAL`), its minimum quantity at the price, and the configured floor `venue_min_order_cost_usd` (Bitget 10 USDT). A held order never reaches OctoBot; it ends like OctoBot's own below-minimum refusal (`checked_by: "gail"`, lease released) and is logged once at info. An OctoBot refusal keeps the larger of OctoBot's minimum and Gail's. The rules are read from the public venue APIs per pair and cached for an hour; when a venue cannot be read, the last rules read, or else the floor alone, apply.

**Override mechanism**: if `TradingState.pending_override` is set via `POST /v1/trading/override`, the next evaluation bypasses the decision pipeline and prepares the override decision with `confidence = 1.0`. The override still requires `trading.live_execution_enabled: true` before Gail submits anything to OctoBot. The override is attempted once and then cleared and persisted whatever the outcome: filled, skipped by an execution gate, blocked by paper mode, a failed or unacknowledged order, `hold`, or `cancel` (which withdraws a pending override without placing an order). The outcome is logged in the `override` activity-log category (`filled`, `not_filled`, `hold` or `cancelled`, with the execution step's reason). A failed order is not retried; queue a new override to try again. An override queued while another is being attempted stays pending for the next evaluation.

### State and Persistence

`SharedTradingState` (`state.rs`) is an `Arc<Mutex<TradingState>>` shared between the background loop and all HTTP handlers. It holds:

- `paused` / `enabled` flags
- `evaluation_count` / `trade_count` counters
- `last_evaluation_at` / `last_trade_at` Unix timestamps
- `current_portfolio` — latest OctoBot portfolio snapshot
- `open_positions` — latest open orders
- `in_flight_order_intents` — durable authority-tagged idempotency leases
- `outcome_ledger` — pending and resolved fixed-horizon fee-adjusted markouts
- `quant_migration` — durable mode, parameter arms, paired shadow markouts, tuning state, and promotion evidence
- `recent_trades` — `VecDeque` ring buffer (default 200 entries)
- `activity_log` — `VecDeque` ring buffer (default 1000 entries) with level, category, message, and JSON context
- `api_schema` — adaptive OctoBot endpoint/reference schema, semantic hints, and recent automatic adjustments
- `available_exchanges` — populated from OctoBot on each cycle
- `pending_override` — operator-injected trade override
- `config_overrides` — runtime-mutable subset of config
- `last_error` — most recent error string
- `state_restore_failure` — set when startup could not restore the state file (see below); cleared when an operator resumes trading
- `order_hold` — orders that wait until the holdings show what an earlier order did (see below); in memory only, shown as `waiting_orders` in the trading status

State is persisted to `data_path` (default `./data/trading_state.json`) after each evaluation, immediately after fills, before order submission when a lease is claimed, and on shutdown. It is restored at startup.

**One order at a time.** After an order request Gail holds back further orders until the holdings show what it did: only those of the same coin on that venue if the answer was clear (accepted with an order id, or proven not created), every order on that venue if it was not (a timeout, an error, no id). At the start of each cycle Gail has OctoBot read the holdings from the exchanges again. The wait ends when the coin's holding moved as ordered, or when a second reading, a full cycle later, shows no change, provided that no market order of the coin is open there that was not open before the request. After an unclear answer the orders of other coins that waited go first, for at most two cycles, so that a coin the venue refuses every time does not keep the others waiting. Each cycle that does not end a wait logs one warning, and `waiting_orders` in `GET /v1/trading/status` lists the venue, the coin, the reason, since when, and the trend rule's sales that wait. After a restart every order waits for one such reading.

**Only pairs that OctoBot trades.** Right before an order Gail reads OctoBot's trading page and sends the order only if the page lists the pair on that venue. If the page lists the venue without the pair, OctoBot does not trade it; if the page cannot be read or does not list the venue, for example while OctoBot starts, it is not known. In both cases the order is skipped with a warning that names the pair, the venue and which of the two it was. Gail does not add pairs to OctoBot and does not restart it, because a restart cuts off the requests that are under way there, orders included. Add new pairs in OctoBot's configuration.

**Limits from the holdings.** The number of positions, "not held yet" for a reviewed purchase, and the size of a repurchase all come from the holdings OctoBot lists. Gail reads the holdings once more right before each purchase and applies these limits again; a purchase they no longer allow is dropped with the reason, and a repurchase is reduced to what is still missing. A reading that misses something never makes a coin look as if it were not held:

- After a failed or empty reading the evaluation uses the last known holdings, and its records carry `holdings: "old"`.
- If one venue fails while OctoBot reads the holdings from the exchanges, OctoBot goes on listing the old amounts of every venue without saying so. If that happens right before a purchase, the purchase is dropped, live or on paper, and the next cycle plans it anew. A sale goes on, because the venue that failed may be another one, and so does an evaluation; the records of both carry `holdings: "old"`.
- If OctoBot does not list a venue, for example while it starts, or lists it without any amount, not even cash, the holdings last read there still count as positions, and no coin held there is bought on any venue. Other purchases and all sales go on. The venues Gail expects are `target_exchanges`, or if that is empty every venue it has read before.
- After a restart nothing is bought until each expected venue was read once. If a venue stays away for good, for example because its account was emptied, or never holds anything, list the others in `target_exchanges`; as a runtime setting (`POST /v1/trading/config`) this needs no restart.
- A coin with an amount and no value keeps its last known price, and counts as held for its own purchase.

Each evaluation logs one warning for every venue that is not listed. `holdings` in `GET /v1/trading/status` shows when the holdings were read, whether they are old or without values, why OctoBot could not read them from the exchanges (`not_refreshed`), and the venues that are not listed. The maker grid and the BGB fee float have their own order loops and do not use this check.

**Fail-safe restore.** Only a missing state file means a fresh, unpaused start. If the file exists but cannot be read (after three attempts, to ride out brief shared-storage errors) or is not a valid trading state (corrupt, truncated, wrong shape), Gail does not start from empty state, because the next persist would overwrite the operator's pause, in-flight execution leases, paper/quant evidence and trade history. Instead it:

1. moves the file aside to `<data_path>.corrupt-<unix ms>` (it is never deleted);
2. starts with trading **paused**, so no orders are placed until an operator resumes;
3. logs an error and sets `last_error` naming the quarantined file, raises a critical `state_restore_failed` issue in `GET /v1/status/api-issues`, and reports the details as `state_restore_failure` in `GET /v1/trading/status`.

If the file cannot be moved aside either (for example a read-only directory), Gail stays paused and refuses to persist over it; each later persist retries the move first. The pause and `state_restore_failure` survive restarts. Review the quarantined file (restore it manually with Gail stopped if it is recoverable), then `POST /v1/trading/resume`, which also clears `state_restore_failure` and resolves the API issue. See `docs/OPERATIONS.md`.

Incremental market history is persisted separately in `market_datalake_file_path` (default `./data/market_datalake.jsonl`) and, when `storage.postgres_dsn` is configured, mirrored into `gail_market_snapshots` with retention pruning. Bootstrap metadata is persisted in a sidecar metadata file and optional Postgres metadata row so new-build/schema bootstrap runs only when needed. Set `GAIL_BUILD_ID` in deployment if you need deterministic build-change detection across identical package versions.

Every market a trading advisory reads is also snapshotted every `market_sampler_interval_seconds` (default 240 s; `0` disables it) for `market_sampler_advised_window_seconds` after its last advisory (default one day), at most `market_sampler_max_pairs` markets a tick. The evaluation cycle alone saw each advised pair about once an hour, which left the 60-minute momentum unavailable in about half the prompts and lost most one-hour outcome labels. The sampler uses the evaluation's OctoBot route, freshness filter, venue statistics and lake ingest, never consumes its rotation cursor, and is read-only. The advised markets persist in the trading state, so a restart resumes dense sampling at once. `volatility_pct` is the standard deviation of one-hour returns, so it does not change with sampling density.

### Module Layout

| File | Responsibility |
| --- | --- |
| `src/adaptive_schema.rs` | Generic adaptive API registry shared by Gail providers, Refiner, AARNN, specialists, and trading |
| `src/api_issues.rs` | Persistent provider/API issue registry, mitigation log, Postgres sync, and Prometheus metric rendering |
| `src/llm_ledger.rs` | Durable LLM interaction ledger (JSONL + optional Postgres) used by mirror/trainer workers |
| `src/mirror_worker.rs` | Postgres-backed LLM→SNN mirror worker runtime |
| `src/trainer_worker.rs` | Postgres-backed trainer/snapshot/rotation worker runtime |
| `src/hardware.rs` | Runtime CPU/GPU detection and scheduling hints |
| `src/trading/mod.rs` | `TradingBridge`, background loop, evaluation pipeline, execution |
| `src/trading/config.rs` | `TradingConfig`, `TradingConfigOverride` |
| `src/trading/datalake.rs` | Incremental market snapshot persistence and historical feature extraction |
| `src/trading/market_sampler.rs` | Dense snapshots of the markets trading advisories read, off the evaluation loop |
| `src/trading/state.rs` | `TradingState`, `SharedTradingState`, ring buffers, persistence |
| `src/trading/octobot.rs` | `OctobotClient` — OctoBot web API probe, market data, portfolio totals, orders |
| `src/trading/venue_order_rules.rs` | Venue minimum order size (public API rules + configured floor), checked before every order |
| `src/trading/refiner.rs` | `RefinerClient` — RAG research queries |
| `src/trading/research_block.rs` | The news part of an advisor's question: sources in turn, cleaned names, one byte budget |
| `src/trading/second_round.rs` | The second question without news before every advised order, beside the evaluation loop |
| `src/trading/fuzzy.rs` | `FuzzyEngine` — Type-2 interval fuzzy logic, 25 rules, Karnik-Mendel |
| `src/trading/advisor.rs` | `TradingAdvisor` — parallel multi-AI advisory, consensus aggregation |
| `src/trading/decision.rs` | `DecisionEngine` — signal blending, risk gates, trade sizing |
| `src/trading/economics.rs` | Pure fee/slippage expected-edge gate and drift calculation |
| `src/trading/outcomes.rs` | Fixed-horizon markout ledger and bounded live calibration |
| `src/trading/quant.rs` | Deterministic signal engine, paired shadow ledger, parameter selection, and guarded LLM replacement |

OctoBot endpoint and fallback details are documented in:
- `docs/OCTOBOT_CONNECTIVITY.md`

### Configuration Reference

```yaml
storage:
  metrics_path: "./data/provider_metrics.json"
  adaptive_schema_path: "./data/adaptive_api_schema.json"
  api_issues_path: "./data/api_issues.json"
  llm_ledger_path: "./data/llm_interactions.jsonl"
  trainer_output_path: "./data/training"
  postgres_dsn: "${GAIL_POSTGRES_DSN}"
  ollama_model_store_path: "./data/ollama_model_inventory.json"

llm_ledger:
  enabled: true
  queue_capacity: 4096
  enqueue_timeout_ms: 25
  max_prompt_chars: 65536
  max_response_chars: 65536

mirror_worker:
  enabled: true
  poll_interval_ms: 2000
  batch_size: 64
  max_attempts: 6
  retry_backoff_seconds: 60

trainer:
  enabled: false
  poll_interval_seconds: 300
  min_samples: 128
  max_samples_per_snapshot: 1024
  include_degraded: false
  max_attempts: 6
  retry_backoff_seconds: 300
  recover_infrastructure_failures: false # bounded startup recovery for missing trainer executable failures
  recovery_batch_size: 20000
  algorithm: "qlora_sft"
  command_template: ""                  # optional external trainer command
  command_timeout_seconds: 86400
  model_prefix: "gail-inhouse"
  model_alias: "gail-inhouse:latest"
  ollama_base_model: "qwen2.5-coder:1.5b"
  rotate_keep: 6
  register_with_ollama: true
  ollama_cli: "ollama"
  ollama_host: null
  ollama_adapter_conversion_command: null # e.g. pinned llama.cpp convert_lora_to_gguf.py command
  output_root: "./data/training"
  teacher:                              # distillation; see docs/trainer-teacher-distillation.md
    enabled: false
    model: "qwen-latest"

trading:
  enabled: false                          # master switch
  octobot_base_url: "${GAIL_TRADING_OCTOBOT_URL}"
  octobot_password: null                   # only for native OctoBot web auth
  refiner_base_url: "${GAIL_TRADING_REFINER_URL}"
  refiner_api_token: "${GAIL_TRADING_REFINER_TOKEN}"
  admin_client_ids: ["pbisaacs"]          # write-access list
  evaluation_interval_seconds: 900        # no overlapping slow-advisor cycles
  max_parallel_advisors: 3               # parallel first-valid-response race
  max_parallel_symbol_evaluations: 2     # bounded map/reduce fan-out
  advisor_timeout_seconds: 840           # measured 12m EWMA plus headroom
  advisor_round_timeout_seconds: 900     # provider timeout + orchestration margin
  advisor_early_quorum: 1                # first parsed response wins
  advisory_candidate_limit: 8            # deterministic top-N prompt rows
  advisor_prompt_variant: v1             # v1 = original prompt; v2 adds horizon, costs, n/a rule
  advisor_prompt_variant_overrides: []   # one-advisor A/B: [{provider: <profile name>, variant: v2}]
  micro_trade_max_usd: 25.0              # per-trade ceiling
  micro_trade_min_usd: 1.0               # per-trade floor
  max_open_positions: 5                  # 1–50
  min_trade_interval_seconds: 120        # cooldown between trades
  target_exchanges: []                   # empty = all available
  target_currencies: []                  # empty = all available
  excluded_base_assets: []               # never bought on any venue, e.g. [RNVDA]
  venue_asset_metadata_endpoints:        # identifies tokenized stocks/ETFs (never bought)
    binance: "https://www.binance.com"
    bitget: "https://api.bitget.com"
  venue_max_quote_volume_btc_multiple: 2.0  # implausible-volume bound vs venue BTC/USDT
  venue_order_rules_enabled: true        # read each pair's minimum order size from the venue API
  venue_min_order_cost_usd:              # unpublished venue minimums; the largest minimum wins
    bitget: 10                           # safety floor above the venue's published minimum
  fuzzy_confidence_threshold: 0.65       # minimum blended confidence to trade
  market_snapshot_ttl_seconds: 900
  advisory_ttl_seconds: 120
  max_reprice_drift_bps: 35
  estimated_fee_bps: 10                 # one-way
  estimated_slippage_bps: 12            # one-way
  expected_move_bps: 250                # perfect signal/confidence gross move
  minimum_net_edge_bps: 15
  strict_exchange_selection: true
  execution_authority: "gail"
  execution_lease_seconds: 180
  markout_horizon_seconds: 900
  markout_ledger_size: 2000
  markout_calibration_min_samples: 8
  quant_shadow_enabled: true
  quant_shadow_horizon_seconds: 900
  quant_shadow_expiry_seconds: 3600
  quant_shadow_ledger_size: 2000
  quant_tuning_min_samples: 24
  quant_tuning_min_actionable_samples: 6
  quant_tuning_interval_samples: 8
  quant_tuning_min_outperformance_bps: 5
  quant_migration_min_samples: 96
  quant_migration_min_actionable_samples: 16
  quant_migration_window_samples: 240
  quant_migration_min_outperformance_bps: 10
  quant_migration_max_downside_regression_bps: 25
  quant_migration_required_streak: 3
  quantitative:
    enabled: true
    native_backtest_enabled: true
    native_backtest:
      holding_horizon_seconds: 3600
      minimum_training_frames: 96
      validation_frames: 48
      embargo_frames: 4
      minimum_validation_trades: 16
      maximum_pbo: 0.20
    calibration:
      horizons_seconds: [900, 3600, 14400, 86400]
      minimum_samples: 24
      require_calibrated_edge: true
    selection:
      cash_parameter_id: "cash-v1"
      require_native_validation_for_promotion: true
      native_validation_max_age_seconds: 86400
    portfolio:
      top_k: 3
      minimum_quote_volume_usd: 1000000
      maximum_spread_bps: 40
      minimum_depth_usd: 5000
      maximum_asset_weight: 0.45
      maximum_cluster_weight: 0.65
    execution_telemetry:
      enabled: true
      minimum_empirical_samples: 8
    alpha_sleeves:
      enabled: true
      pairs:
        shadow_only: true
        atomic_hedge_execution_supported: false
      carry:
        shadow_only: true
        atomic_hedge_execution_supported: false
    llm_risk_overlay:
      enabled: true
      time_to_live_seconds: 21600
      dampening_risk_score: 0.55
      veto_risk_score: 0.85
  fuzzy_weight: 0.4                      # fuzzy vs AI blend weight
  decision_roi_feedback_enabled: true
  decision_roi_feedback_lookback_trades: 120
  decision_roi_feedback_min_samples: 8
  decision_roi_feedback_target_roi_pct: 1.0
  decision_roi_feedback_max_signal_adjustment: 0.2
  decision_roi_feedback_max_confidence_penalty: 0.35
  decision_roi_feedback_max_confidence_boost: 0.1
  live_execution_enabled: false          # paper qualification is mandatory
  paper_qualification_required: true
  paper_qualification_min_evaluations: 100
  paper_qualification_min_validated_intents: 5
  paper_qualification_validity_seconds: 604800
  research_query_template: "cryptocurrency market sentiment {currency} {exchange} {date}"
  research_index_name: "crypto"
  research_site_hints: ["bloomberg.com", "reuters.com", "cnbc.com"]
  research_max_parallel_queries: 3
  research_top_k: 5
  log_ring_size: 1000
  trade_ring_size: 200
  data_path: "./data/trading_state.json"
  octobot_timeout_seconds: 10.0
  refiner_timeout_seconds: 15.0
  advisor_timeout_seconds: 30.0
  market_datalake_enabled: true
  market_datalake_file_path: "./data/market_datalake.jsonl"
  market_datalake_retention_days: 365
  market_datalake_bucket_seconds: 60
  market_datalake_short_window_minutes: 60
  market_datalake_mid_window_hours: 24
  market_datalake_long_window_days: 60
  market_datalake_min_samples: 8
  market_datalake_feature_weight: 0.45
  market_datalake_bootstrap_enabled: true
  market_datalake_bootstrap_symbol_limit: 120
  market_datalake_bootstrap_time_frames: ["1h", "4h", "1d"]
  market_datalake_bootstrap_retry_seconds: 1800
  # Dense snapshots of every market an advisory read in the last day
  # (0 disables); keeps each advised pair under 5 minutes between samples.
  market_sampler_interval_seconds: 240
  market_sampler_advised_window_seconds: 86400
  market_sampler_max_pairs: 160
  backtesting_enabled: true              # requires OctoBot .data files
  backtest_data_files: []                # explicit .data files, or auto-discovered when enabled
  backtest_data_catalog_path: "./data/backtest_data_catalog.json"   # persistent discovered-file cache
  backtest_data_catalog_refresh_seconds: 1800  # refresh discovery cache from OctoBot at this cadence
  backtest_data_collection_enabled: true  # auto-trigger OctoBot collector when files are missing
  backtest_data_collection_exchange: "binance"
  backtest_data_collection_time_frames: ["1h", "1d"]
  backtest_data_collection_cooldown_seconds: 3600
```

The quantitative settings above are conservative operational defaults, not a
claim of positive returns. See [Quantitative trading architecture](docs/quantitative-trading.md)
for the data flow, validation gates, sleeve mathematics, rollout sequence and
ROI measurement guidance. The book-level trend overlay
(`trading.quantitative.regime_overlay`, off by default) holds a coin only while
its daily close is above its own 50-day SMA and otherwise moves it to USDT; see
[Trading regime overlay](docs/trading-regime-overlay.md) for the rule, risks,
enablement and rollback.

For the credential rotation, immutable-image, trainer recovery, AARNN decoder,
and mandatory paper-to-live sequence, see
[Secure production rollout](docs/SECURE_PRODUCTION_ROLLOUT.md).

Runtime-mutable fields (via `POST /v1/trading/config`, no restart required):
`evaluation_interval_seconds`, `micro_trade_max_usd`, `micro_trade_min_usd`, `max_open_positions`, `fuzzy_confidence_threshold`, `target_exchanges`, `target_currencies`, `regime_overlay_excluded_assets`.
A POST replaces the whole override set, so send back the current `overrides`
from `GET /v1/trading/config` with your change. `regime_overlay_excluded_assets`
(base-asset codes such as `["ZEC"]`; `[]` excludes nothing) replaces
`trading.quantitative.regime_overlay.excluded_assets`, the coins the regime
overlay leaves alone; an invalid list is refused with HTTP 400. See
[Leaving coins alone](docs/trading-regime-overlay.md#leaving-coins-alone).

### NMC / Continuum Integration

The NMC server proxies all `/v1/trading/*` Gail endpoints at `/gail/trading/*`. The NMC dashboard shows a live **Trading Bot** card (status, trade count, last trade time) and a detail modal with portfolio holdings, recent trades table, activity log, and admin controls (pause, resume, force-evaluate). All card data auto-refreshes on the 15-second polling cycle. The NMC CLI exposes the full surface via `nmc gail trading <subcommand>`:

```
nmc gail trading status
nmc gail trading portfolio
nmc gail trading positions
nmc gail trading history [--limit N]
nmc gail trading logs [--limit N]
nmc gail trading api-schema
nmc gail trading exchanges
nmc gail trading currencies
nmc gail trading config
nmc gail trading config-set --json '{"micro_trade_max_usd":15.0}'
nmc gail trading pause
nmc gail trading resume
nmc gail trading override --action buy --symbol BTC/USDT --amount 10.0 --exchange binance
nmc gail trading evaluate
```

### Ansible Variables

The Ansible role (`roles/continuum_tenant_gail`) exposes the following defaults for the trading bridge (all off by default):

| Variable | Default | Description |
| --- | --- | --- |
| `continuum_tenant_gail_trading_enabled` | `false` | Enable the bridge |
| `continuum_tenant_gail_trading_octobot_url` | cluster-local OctoBot | OctoBot base URL |
| `continuum_tenant_gail_trading_octobot_api_key` | secret file lookup | OctoBot API key |
| `continuum_tenant_gail_trading_octobot_password` | env / secret / API key fallback | Native OctoBot web-auth password, only passed when native web auth is enabled |
| `continuum_tenant_gail_trading_octobot_native_web_auth_enable` | OctoBot role auth flag | Whether to pass an OctoBot native web-auth password to Gail |
| `continuum_tenant_gail_trading_refiner_url` | cluster-local Refiner | Refiner base URL |
| `continuum_tenant_gail_trading_refiner_token` | secret file lookup | Refiner API token |
| `continuum_tenant_gail_trading_admin_token` | env / secret file | `pbisaacs` bearer token with `trading` + `trading_admin` scopes |
| `continuum_tenant_gail_trading_eval_interval_seconds` | `900` | Evaluation interval aligned to slow local providers |
| `continuum_tenant_gail_trading_max_parallel_advisors` | `3` | Parallel first-valid-response advisors |
| `continuum_tenant_gail_trading_live_execution_enabled` | `false` | Enable external order mutation after paper qualification |
| `continuum_tenant_gail_trading_paper_qualification_required` | `true` | Require current-build paper evidence before live orders |
| `continuum_tenant_gail_trading_micro_trade_max_usd` | `25.0` | Per-trade ceiling (USD) |
| `continuum_tenant_gail_trading_micro_trade_min_usd` | `1.0` | Per-trade floor (USD) |
| `continuum_tenant_gail_trading_max_open_positions` | `40` | Max simultaneous positions |
| `continuum_tenant_gail_trading_fuzzy_confidence_threshold` | `0.65` | Minimum trade confidence |
| `continuum_tenant_gail_trading_admin_client_ids` | `["pbisaacs"]` | Admin client list |

Secrets are looked up from `continuum_tenant_gail_secret_store_dir` files (`trading_octobot_api_key`, `trading_refiner_token`, `trading_admin_token`) or from environment variables.

## Deployment

The Ansible role in `swarmhpc/swarmhpc/ansible/roles/continuum_tenant_gail`:

- builds or syncs the Gail source tree,
- builds and pushes the container image,
- renders the Gail config (including trading section) into a Kubernetes Secret,
- ships the shared AI-routing contract with the Gail runtime image,
- persists Gail metrics, adaptive API schema, API issue registry, Ollama inventory, and trading state on shared storage,
- optionally mirrors API issue state into the shared Postgres service and exposes Gail issue/provider metrics to Prometheus,
- exposes Gail via ingress/TLS, and
- injects a matching bearer-token configuration into Refiner.
