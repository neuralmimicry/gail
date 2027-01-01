# Inference and Trading Reliability Workflow

This document describes Gail's context budgeting, load-shedding, local-provider
recovery, trading request deduplication, and state durability workflow. These
controls were introduced after a 24-hour production audit found that most LLM
failures were deterministic context/capacity failures and that exchange-level
decisions could converge on duplicate orders after balance-aware rerouting.

## Reliability invariants

Gail enforces the following invariants:

1. A provider request is compacted before it occupies network or inference
   capacity when its estimated input exceeds the provider context window.
2. Equivalent models are not invoked twice in one normal orchestration wave or
   trading advisory round. `fastest` mode is the explicit exception because its
   contract is to race endpoint replicas.
3. Provider/host capacity waits are bounded and event-driven. Waiting does not
   block a Tokio worker and does not create a polling loop.
4. Ollama concurrency is limited per endpoint, allowing independent machines to
   run in parallel without overcommitting any single machine.
5. One market-level trading consensus can create at most one market action.
6. Equivalent buy intents are exchange-independent because rerouting can move
   several source-market decisions to the same funded account.
7. A filled order is persisted immediately and atomically before another cycle
   can rely on its cooldown or ROI history.

## Inference workflow

```mermaid
flowchart LR
    A[Client request] --> B[Resolve configured provider profile]
    B --> C[Apply provider context budget]
    C --> D[Rank health, load and observed latency]
    D --> E[Deduplicate equivalent models]
    E --> F[Wait for workload and host capacity]
    F --> G[Endpoint-scoped provider queue]
    G --> H[Provider inference]
    H --> I[Metrics, ledger and response]
    H -->|runner exited| J[Bounded respawn retry]
    J -->|still unavailable| K[Endpoint cooldown and fallback]
```

### Context budgeting

`src/prompt_budget.rs` is transport-independent and is called by both direct and
orchestrated completion paths.

- `providers[].context_window_tokens` is authoritative when configured.
- Local Ollama and local/private OpenAI-compatible endpoints use
  `orchestration.default_local_context_window_tokens` when no explicit value is
  present.
- The requested output allowance and `prompt_safety_margin_tokens` are reserved
  before computing the available input budget.
- System policy is retained with a bounded share of the context.
- Newest messages are retained first.
- Omitted history is replaced with a deterministic summary containing omitted
  message, role, character and estimated-token counts.
- A single oversized message is shortened in the middle, retaining its opening
  objective and latest trailing context.

The compactor deliberately does not call another LLM. A summarisation request
would consume the same saturated capacity and introduce another failure path.

### Candidate deduplication and endpoint selection

Two identities are used intentionally:

- Attempt identity includes provider, model and endpoint. It allows a later
  fallback wave to try another host after the first host fails.
- Model-work identity includes provider and model but excludes endpoint. It
  prevents equivalent work from running concurrently in a normal wave.

Trading always deduplicates by model-work identity. Among equivalent endpoints,
it reuses Gail's live routing score, which includes health, NMC pressure,
resource saturation, recent usage, latency and queue telemetry. This allows the
faster endpoint to win without issuing the same advisory to every equivalent
endpoint simultaneously.

`selection_mode: fastest` retains replica racing because callers explicitly ask
for lowest observed response time. `best` and `round_robin` avoid duplicate
model work.

### Backpressure and parallelism

There are three bounded concurrency layers:

1. Workload pools isolate interactive/trading work from solver work.
2. Provider and shared-host resource reservations enforce configured CPU, RAM,
   VRAM and request limits.
3. Ollama endpoint semaphores enforce local generation concurrency independently
   for each base URL.

When a provider/host reservation is unavailable, tasks await a Tokio `Notify`
event until `candidate_queue_wait_timeout_ms`. Releasing capacity wakes waiters.
No OS thread or Tokio worker is blocked.

Ollama queue time is measured separately from inference time and returned in
local usage telemetry. Endpoint saturation causes endpoint-local cooldown and
fallback; it does not idle unrelated Ollama hosts.

### Ollama runner recovery

The messages `llama-server process no longer running`, `runner process has
terminated`, and `runner process exited` identify a runner failure rather than a
bad prompt. Gail:

1. waits for `GAIL_OLLAMA_RUNNER_RESTART_BACKOFF_MS` (750 ms by default),
2. retries once within the original endpoint/request deadline,
3. cools down the failed endpoint and tries a fallback if the retry fails.

The overall timeout is not increased. This preserves trading-data freshness.

## Trading workflow

```mermaid
flowchart TD
    A[Market/portfolio snapshot] --> B[Bounded parallel provider ranking]
    B --> C[Unique-model advisory fan-out]
    C --> D[Consensus plus fuzzy/ROI gates]
    D --> E[Resolve one validated target market]
    E --> F[Batch economic-intent deduplication]
    F --> G[Balance-aware exchange routing]
    G --> H[In-flight and recent-fill claim]
    H --> I[OctoBot order]
    I --> J[Immediate atomic state persistence]
```

### Book-level regime overlay

The book-level trend overlay acts on the whole book: hold a coin only while its
last completed daily close is above its own 50-day SMA, otherwise hold USDT. It
is off by default and starts in paper mode. When it is enabled:

- it blocks buys of `off` coins on every path;
- it plans staged exits through the pruning review;
- it re-buys up to the recorded pre-exit size when a coin turns back `on`.

In live mode, overlay exits (never re-entries) skip the backtest-profitability
gate; every other live gate still applies. See
[Trading regime overlay](trading-regime-overlay.md) for the following:

- the rule and the research evidence;
- the risks;
- the configuration and how to enable it;
- status, logs and metrics;
- rollback.

### One consensus, one target

A consensus built from a collection of markets is not copied onto every market
row. Gail resolves one target using provider `target_symbol` support, live market
availability, direction, portfolio holdings and the effective trade floor.
Unresolvable high-confidence targets are converted to `hold` rather than being
executed against a fallback symbol with an unrelated rationale.

Below the target lock the cycle keeps its own best-ranked market. An order for
that market goes on only when an advisor named its coin with the same direction;
otherwise it becomes `hold`, and the activity log says which coins the advisors
named. The coin is the base asset, so the same coin on another venue counts.
Advice about other coins counts as a hold without confidence: it weakens the
signal and adds nothing to the confidence, so support for one coin never helps
another.

This is why every evaluation cycle logs `Evaluated 1 markets`. The advisers see
up to `trading.advisory_candidate_limit` ranked rows from the cycle's market
sample, and the cycle resolves the single target their consensus supports. The
count is the number of resolved targets, not the number of markets considered.
Breadth comes from the advisory rows, the rolling market sample and the
independent discovery and pruning reviews.

Discovery and pruning remain symbol-specific. Their independent Refiner and LLM
calls use `buffer_unordered` with
`trading.max_parallel_symbol_evaluations`, providing bounded parallelism without
serial head-of-line delay.

### Economic intent keys

Deduplication happens twice: once before execution and once immediately before a
mutating OctoBot request.

| Action | Intent key | Reason |
| --- | --- | --- |
| Buy / strong buy | `BUY\|SYMBOL` | Different source exchanges may reroute to the same funded account. |
| Sell / strong sell | `SELL\|EXCHANGE\|SYMBOL` | Separate exchange holdings may legitimately require separate reductions. |

The runtime claim rejects an equivalent in-flight request and an equivalent fill
within `min_trade_interval_seconds`. Explicit operator overrides may repeat a
recent fill, but never collide with an in-flight order. Each override is
attempted once and then cleared, so a failed or unacknowledged override order is
not re-submitted when its intent lease expires.

### Durable state

Trading state is persisted:

- immediately after every filled order,
- after the primary evaluation,
- after maintenance/backtest work,
- during graceful shutdown.

Persistence writes a unique temporary sibling file and atomically renames it
over the target. A process failure therefore leaves either the previous complete
snapshot or the new complete snapshot, not a partially written JSON document.

Restore fails safe. A missing file is a fresh start; a file that exists but
cannot be read or parsed is moved to `<data_path>.corrupt-<unix ms>` and the
bridge starts paused, with the failure in `/v1/trading/status`
(`state_restore_failure`) and `/v1/status/api-issues`, until an operator
resumes trading. See `docs/OPERATIONS.md`.
In-flight claims are intentionally runtime-only; filled trades are the durable
cross-restart deduplication record.

### Advisor starvation alerting

A round with no advisor response does not fail. The execution gate records
`No advisor responses available` and every decision becomes Hold. From 13 to
28 November 2026, every trading round ended that way for 14.5 days without
an alert. Each `TradingAdvisor::consult_all` call is one advisory round: an
evaluation cycle, a discovery review or a pruning review. Every round is
exported on the unauthenticated `/metrics` endpoint:

| Metric | Type | Meaning |
| --- | --- | --- |
| `gail_trading_advisory_cycles_total` | counter | Rounds completed, with or without a response. |
| `gail_trading_no_advisor_cycles_total` | counter | Rounds with no advisor response. |
| `gail_trading_no_advisor_cycle_streak` | gauge | Consecutive no-response rounds; 0 after any responding round. |
| `gail_trading_last_advisory_cycle_timestamp_seconds` | gauge | Unix time of the last round; 0 if none. |
| `gail_trading_last_advisor_response_timestamp_seconds` | gauge | Unix time of the last round with a response; 0 if none. |

These values persist with the other provider metrics, so a restart loop cannot
reset the streak. A responding round resets it. Gail also logs
`trading: N consecutive advisory rounds returned no advisor response` at warn
level every 20 consecutive rounds, which is about hourly at the 3-minute cycle.

This repository holds no Prometheus alert rules. SwarmHPC's Prometheus stack
(`swarmhpc/ansible/roles/continuum_tenant_k8s_app/templates/prometheus-stack.yaml.j2`)
has a `gail` scrape job, enabled by `prometheus_gail_targets`, but only BMC
rules. The following pair can be added there as a Gail rule group. It covers
both a starved advisor pool and a stalled trading loop:

```yaml
- alert: GailTradingNoAdvisorResponses
  expr: gail_trading_no_advisor_cycle_streak >= 20
  for: 10m
  annotations:
    summary: Gail trading advisors returned nothing for 20+ consecutive rounds; every decision is Hold.
- alert: GailTradingAdvisorSilent
  expr: >
    (time() - gail_trading_last_advisor_response_timestamp_seconds) > 3600
    and increase(gail_trading_advisory_cycles_total[1h]) > 0
  annotations:
    summary: No Gail trading advisory round has had a response for over an hour.
```

When either alert fires, compare `gail_requests_in_progress` with
`gail_requests_unaccounted_total` and the llama.cpp `/slots` activity before
assuming the providers are down. Leaked load reservations look like idle slots
and a matching in-progress count.

## Configuration reference

| Setting | Default | Purpose |
| --- | ---: | --- |
| `orchestration.prompt_compaction_enabled` | `true` | Compact oversized inputs before dispatch. |
| `orchestration.default_local_context_window_tokens` | `16384` | Fallback context for local endpoints. |
| `orchestration.prompt_chars_per_token` | `3` | Conservative estimate for dense JSON, tool schemas, and Qwen chat prompts. |
| `orchestration.prompt_safety_margin_tokens` | `1024` | Chat-template/tokeniser safety reserve. |
| `providers[].context_window_tokens` | unset | Explicit per-provider/model context. |
| `orchestration.deduplicate_model_candidates` | `false` | Allow equivalent llama.cpp endpoints to share a parallel wave; health and capacity still gate selection. |
| `orchestration.workload_pool_wait_timeout_ms` | `30000` | Global workload-pool wait. |
| `orchestration.candidate_queue_wait_timeout_ms` | `30000` | Provider/host reservation wait. |
| `trading.max_parallel_symbol_evaluations` | `2` | Bounded discovery/pruning parallelism. |
| `trading.venue_tickers_enabled` | `true` | Read the venues' public price lists: every price, the 24h statistics and the discovery ranking. `false` means no prices, and so no orders, not even on paper. See [Prices](trading-history-validation.md#prices). |
| `trading.venue_ticker_endpoints` | binance, bitget | Exchange name to public market-data API base URL. |
| `trading.venue_ticker_refresh_seconds` | `300` | Reuse a venue ticker list this long for statistics and ranking (clamped 10-300). A price is never reused. |
| `trading.venue_ticker_timeout_seconds` | `10` | HTTP timeout for one bulk ticker request (also used for listing metadata). |
| `trading.venue_max_quote_volume_btc_multiple` | `2` | Reject a ticker's 24h quote volume above this multiple of the venue's BTC/USDT volume from discovery ranking and snapshot volumes (clamped 1-1,000; `0` disables). |
| `trading.venue_asset_metadata_endpoints` | binance (www.binance.com), bitget (api.bitget.com) | Public listing metadata that identifies tokenized stocks and ETFs. Nothing on a listed venue may be bought until its metadata has loaded; `""` disables a venue. See [Crypto-only universe](trading-history-validation.md#crypto-only-universe-tokenized-stocks-and-etfs). |
| `trading.excluded_base_assets` | `[]` | Further base assets no path may buy, on any venue (1-32 letters or digits; pairs are rejected). Held ones can still be sold. |
| `trading.excluded_markets` | `[]` | Single markets left alone, as `exchange/BASE/QUOTE`: never observed, advised on or bought there. A pair missing from the venue's own ticker list is dropped without an entry. |
| `trading.paper_qualification_require_ungated_intent` | `false` | Also demand one paper intent that the advisor gate did not stop. See [The advisor risk gate](trading-effectiveness.md#the-advisor-risk-gate). |
| `trading.risk_gate.enabled` | `true` | Calibrate the advisor risk gate from outcomes; `false` keeps the raw score against 0.72. |
| `trading.risk_gate.ledger_size` | `4000` | Resolved risk samples kept (clamped 100-20,000). |
| `trading.risk_gate.refit_interval_seconds` | `21600` | How often the gate is refitted and the evidence report rebuilt (clamped 600-604,800). |
| `trading.reversal.shadow_enabled` | `true` | Follow the mean-reversion arms on paper. There is no live mode. |
| `trading.reversal.ledger_size` | `5000` | Resolved reversal trades kept (clamped 100-50,000). |
| `trading.min_trade_interval_seconds` | `120` | Recent equivalent-fill cooldown. |
| `trading.quantitative.regime_overlay.enabled` | `false` | Book-level trend overlay; see [Trading regime overlay](trading-regime-overlay.md). |
| `trading.quantitative.regime_overlay.rule` | `close_above_sma` | `close_above_sma` or `tsmom`. |
| `trading.quantitative.regime_overlay.lookback_days` | `50` | SMA or momentum lookback in completed daily bars (clamped 2-365). |
| `trading.quantitative.regime_overlay.cadence` | `daily` | `daily` or `weekly` (Monday close). |
| `trading.quantitative.regime_overlay.mode` | `paper` | `paper` keeps overlay orders as paper intents; `live` lets them reach OctoBot through the normal gates. |
| `trading.quantitative.regime_overlay.exit_order_max_usd` | `60` | Largest single overlay exit order (clamped 1-10,000). |
| `trading.quantitative.regime_overlay.reentry` | `restore` | Re-buy up to the recorded pre-exit size when back `on`; `off` disables. |
| `trading.quantitative.regime_overlay.data_refresh_seconds` | `900` | Daily-bar refresh interval (clamped 60-21,600). |
| `trading.quantitative.regime_overlay.live_exits_exempt_from_backtest_gate` | unset (`true` when live) | Live overlay exits skip the backtest-profitability gate. |
| `trading.quantitative.regime_overlay.excluded_assets` | `[]` | Coins the overlay leaves alone (no exit, no re-entry, shown as `excluded`); runtime override `regime_overlay_excluded_assets`. See [Leaving coins alone](trading-regime-overlay.md#leaving-coins-alone). |

Environment overrides are available as
`GAIL_PROMPT_COMPACTION_ENABLED`, `GAIL_LOCAL_CONTEXT_WINDOW_TOKENS`,
`GAIL_PROMPT_CHARS_PER_TOKEN`, `GAIL_PROMPT_SAFETY_MARGIN_TOKENS`,
`GAIL_DEDUPLICATE_MODEL_CANDIDATES`,
`GAIL_CANDIDATE_QUEUE_WAIT_TIMEOUT_MS`, and
`GAIL_OLLAMA_RUNNER_RESTART_BACKOFF_MS`.

## Operational verification

After deployment, verify:

1. `compacted oversized provider prompt before dispatch` appears instead of
   upstream context-overflow errors for oversized histories.
2. Trading advisory rounds contain only one endpoint for each provider/model.
3. Separate endpoints can show simultaneous inference while each respects its
   own concurrency limit.
4. `duplicate_intents_dropped` remains visible in decision log context and no
   cross-exchange duplicate buys reach OctoBot.
5. Every successful `order placed` record is present in `trading_state.json`
   immediately, without waiting for five evaluations.
6. Evaluation duration approaches the slowest bounded symbol/advisor group
   instead of the sum of all symbol timeouts.

Run the CI-safe regression suite with:

```bash
cargo test --locked --lib --no-default-features --features ci-trading-tests
```
