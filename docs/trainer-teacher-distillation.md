# Teacher distillation (`trainer.teacher`)

Gail's LoRA trainer stays on the small `qwen3.5:4b` base. A LoRA on
Qwen4-35B-A3B needs about 101 GiB, which nothing in the estate can hold. The
teacher stage takes another route to the same goal: the larger model writes
training targets, and the 4B adapter is trained on them.

The stage is **off by default**. With it off, the trainer writes exactly the
dataset it wrote before (each line now also records `"source": "original"`).

## What it does

When the trainer worker builds a snapshot, it takes the rows of that snapshot
in ledger order. It sends up to `max_examples_per_snapshot` of their prompts
to the teacher. Each teacher answer is then judged against the recorded
response:

- `relabel` (default): an accepted answer replaces the recorded response as
  the training target for that prompt.
- `augment`: the recorded example stays, and the accepted answer is added as a
  second example for the same prompt.

Every row that is not sent, and every row whose answer is not accepted, keeps
its recorded response. Whatever happens to the teacher, the snapshot goes on.

## How a teacher call travels

```
trainer worker ──POST /v1/internal/teacher/completions──▶ Gail serve role
   (trainer.teacher)        bearer token, scope `teacher`     │
                                                              ├─ refuses or preempts while live traffic runs
                                                              ├─ resolves `model` like /v1/chat/completions
                                                              ▼
                                                   one endpoint (for example qwen-latest)
```

The model string resolves through Gail's own routing, exactly as on
`/v1/chat/completions`. With model rotation (gail PR #49) deployed,
`qwen-latest` follows the newest healthy Qwen generation. No endpoint is
hard-coded. An orchestrated name (`gail-auto`, `auto`, specialist aliases)
is refused, because it fans out to several candidates. A teacher call is
also limited to one candidate.

## Gail comes first

Teacher work has the lowest priority in Gail. These rules enforce that:

| Where | Rule |
|---|---|
| Gateway | Refused with 503 (`live_traffic`) while any other completion is in flight. HTTP callers, the trading advisor (including the 27B advisor) and every other in-process caller all count. |
| Gateway | A running teacher call is **preempted** with 503 (`preempted`) as soon as another completion starts. Its future is dropped. That closes the upstream request, and llama.cpp cancels a task whose client disconnects. The advisor never waits behind a teacher answer, and the quorum is untouched. |
| Gateway | At most `concurrency` teacher calls run at once (default 1). The next one gets 429 (`teacher_slot_taken`). |
| Gateway | An upstream 429/503, or an all-candidates-throttled result, returns 503 (`upstream_busy`). |
| Trainer | Calls are spaced by `min_interval_ms`. Every busy answer (429/503) puts the row back in the queue and backs off: `busy_backoff_initial_ms`, doubling up to `busy_backoff_max_ms`. A longer `Retry-After` wins, within that cap. |
| Trainer | A row preempted twice keeps its recorded response, so partial work is not wasted a third time. |
| Trainer | The stage ends when `stage_budget_seconds` runs out, after `max_consecutive_errors` failures in a row, or at once if the gateway is missing, disabled or refuses the token (404/403/401). |
| Trainer | The stage runs only inside the trainer worker's snapshot cycle, never on the request path. A shutdown signal ends it immediately. |

Teacher calls are not user traffic. They skip:

- request-flow and response-time metrics (`gail_requests_*`, per-source
  response times);
- per-candidate routing scores and endpoint health, so long teacher
  generations cannot push live traffic away from an endpoint;
- the AARNN specialist analysis and the AARNN mirror.

## No feedback loop

A teacher call runs without learning: no ledger row, no AARNN mirror, no
content audit. A teacher answer therefore never reaches the ledger, so it can
never become training data or comparative-validation input later. As a second
guard, the trainer never writes a ledger row whose workflow is
`gail_teacher` into a dataset.

## Quality: when the teacher wins

A teacher answer is used only if all of these hold. The checks run in this
order, and the first one that fails names the reason the original was kept:

1. It is a model answer (`final_source == "llm"`). A degraded placeholder or
   an AARNN reply is not (`not_model_answer`).
2. The model that answered matches `require_resolved_model` (default
   `["qwen4"]`). If `qwen-latest` has fallen back to an older generation, the
   answer is not recorded as coming from Qwen4 (`model_mismatch`).
3. It is not empty (`empty`).
4. It is not truncated (`truncated`). The finish reason is `length`, or no
   finish reason was reported and the token count reached `max_tokens`, or a
   code fence was left open.
5. It is usable under the existing `provider_admission::response_quality`
   score: no refusal, placeholder or reasoning-only text, and valid non-empty
   JSON when the exchange is a JSON exchange (`unusable`).
6. Its score is at least `quality_floor` (`below_floor`).
7. Its score is at least the score of the recorded response
   (`worse_than_original`).

The validation and admission gates do not change. The adapter must still pass
`qualify_training_snapshot`, the serving health checks, and the mirror
worker's comparative validation against its baseline before Gail admits it.

## Provenance and lineage

| Where | What |
|---|---|
| `datasets/<snapshot>.jsonl` | Every line has `metadata.source` (`original` or `teacher`) and `metadata.ledger_id`. A teacher line also has `metadata.teacher`: `teacher_model` (configured string), `resolved_model`, `served_model` and `system_fingerprint` (when the endpoint reports them), `provider`, `request_id`, `mode`, `quality`, `original_quality`, `finish_reason`, `completion_tokens` and `latency_ms`. The trainers read only `messages`. |
| `datasets/<snapshot>.lineage.json` | `examples`, `original_examples`, `teacher_examples`, `distilled`, and the full stage report: `sent`, `calls`, `busy_responses`, `preemptions`, `kept_original` by reason, `resolved_models`, `served_models`, `system_fingerprints`, `stopped`, `budget_exhausted` and `elapsed_ms`. |
| `snapshots/<snapshot>/dataset_lineage.json` and `pipeline.json` → `dataset_lineage` | A copy, kept with the trained artefacts. |
| `active_snapshot.json` → `dataset_lineage` | A summary for the promoted adapter: `teacher_examples`, `distilled`, `teacher_model`, `teacher_mode`, `teacher_resolved_models` and `teacher_served_models`. |

## Configuration

```yaml
trainer:
  teacher:
    enabled: false                 # both roles read it; see "Enabling"
    model: "qwen-latest"           # resolved by Gail routing; never gail-auto
    mode: relabel                  # or augment
    gail_base_url: "http://gail.gail.svc.cluster.local:8080"
    gail_token_env: "GAIL_TEACHER_TOKEN"
    max_examples_per_snapshot: 32
    concurrency: 1                 # 1..4; also the gateway's teacher slot count
    request_timeout_seconds: 300
    stage_budget_seconds: 1800
    max_tokens: 2048
    temperature: 0.2
    max_prompt_chars: 24000
    min_interval_ms: 2000
    busy_backoff_initial_ms: 5000
    busy_backoff_max_ms: 300000
    max_consecutive_errors: 3
    quality_floor: 0.75            # response_quality is 0.75 for short valid answers, 0.9 from 40 chars
    require_resolved_model: ["qwen4"]
```

Values are clamped when the configuration is loaded. `concurrency` is clamped
to 1..4. `quality_floor` cannot drop below 0.05, so a refused or empty answer
can never pass.

### An invalid section never stops Gail

The serve role runs live traffic and trading and usually shares its file with
the trainer, so a mistake in `trainer.teacher` must not take it down. An
invalid section never fails configuration loading (nor `--check-config`).
Instead the teacher is treated as disabled on every role:

| Problem | Example |
|---|---|
| The section does not parse | `mode: relable`, `concurrency: many`, `teacher: true` |
| The stage is enabled with a fan-out model | `model: gail-auto` (also `auto`, `orchestrated`) |

| Role | What happens |
|---|---|
| Serve, mirror worker, ELM trainer | One warning at start-up (`trainer.teacher is invalid; the teacher is treated as disabled …`). Everything else runs as configured. The gateway answers every teacher call with 403 `teacher_config_invalid` and the reason. |
| Trainer worker | One error at start-up and one per snapshot. Training continues on the recorded responses, exactly as without a teacher, and the snapshot lineage records `"stopped": "config_invalid: <reason>"`. |

The trainer keeps training rather than exiting: the result is the same
dataset it built before the teacher stage existed, and the reason is visible
in the logs and in every snapshot's lineage until the section is fixed.

## Enabling it once `qwen-latest` serves Qwen4

1. **Check that Qwen4 is really served.** Model rotation must be deployed and
   must have rotated at least one endpoint. `GET /v1/model-rotation` must show
   `qwen-latest` resolving to a Qwen4 endpoint. Until then,
   `require_resolved_model` rejects every answer, and teacher calls only waste
   idle time. Which hosts serve Qwen4 changes as the rotation proceeds, so
   read it from `GET /v1/model-rotation` at the time rather than from a host
   list.
2. **Token.** Add a serve-role token with the `teacher` scope (and nothing
   else) to `security.api_tokens`. Give the same token to the trainer worker
   as the environment variable named by `gail_token_env`. The token is never
   read from the YAML file or logged.
3. **Serve role.** Set `trainer.teacher.enabled: true` in the serve role's
   configuration. The gateway answers 403 while it is false. The serve role
   also uses `concurrency`, `max_tokens`, `request_timeout_seconds`,
   `max_prompt_chars` and `busy_backoff_initial_ms` from this section as
   gateway caps.
4. **Trainer worker.** Set `trainer.teacher.enabled: true` and
   `gail_base_url` (the serve role's in-cluster URL).
5. **First run.** Watch for the `teacher stage finished` log line and the
   lineage file of the next snapshot. Start with the defaults and raise
   `max_examples_per_snapshot` only after a distilled adapter has passed
   comparative validation.

To switch it off, set `enabled: false` on either role. The serve-role flag
works as a kill switch without touching the trainer.

## Expected load

Per snapshot, the stage makes at most `max_examples_per_snapshot` accepted
calls on one teacher endpoint, one at a time. Busy retries add calls that are
refused at admission and cost nothing upstream. Preempted calls cost partial
generations, at most two per row. The wall-clock time is capped at
`stage_budget_seconds`. With the defaults, that is up to 32 answers of up to
2,048 tokens each, inside a 30-minute budget, in idle windows only.

Throughput depends on how long Gail stays idle. Trading advisor rounds count
as live traffic. A teacher answer needs an idle window as long as its own
generation time. If Gail is rarely idle for that long, the stage mostly ends
at its budget with `budget_exhausted: true`, and the snapshot trains on its
recorded responses as before. This is intended.

The decode speed of Qwen4-35B-A3B on the estate hosts has not been measured
here. Take it from the model-rotation canary reports before raising the
limits.

## Licence

Qwen/Qwen4-35B-A3B and ggml-org/Qwen4-35B-A3B-GGUF are published under
Apache-2.0 (`license: apache-2.0` on both model cards; the `LICENSE` file is
the unmodified Apache License 2.0 text, "Copyright 2026 Alibaba Cloud"). The
licence places no restriction on the use of model outputs, including training
other models. Section 2 grants "a perpetual, worldwide, non-exclusive,
no-charge, royalty-free, irrevocable copyright license to reproduce, prepare
Derivative Works of, publicly display, publicly perform, sublicense, and
distribute the Work and such Derivative Works". Checked on 10 Dec 2026.
Check again if the model card or licence changes.

## Verifying lineage

```bash
# Did the snapshot use the teacher, and which model answered?
jq '{teacher_examples, distilled, model: .teacher.model,
     resolved: .teacher.resolved_models, kept: .teacher.kept_original,
     stopped: .teacher.stopped}' \
  data/training/datasets/<snapshot>.lineage.json

# Teacher lines and their provenance
jq -c 'select(.metadata.source == "teacher") | .metadata.teacher' \
  data/training/datasets/<snapshot>.jsonl | head

# The promoted adapter's lineage
jq '.dataset_lineage' data/training/active_snapshot.json
```

## Code

- `src/trainer_teacher.rs`: the stage (selection, judging, throttle and
  back-off, provenance, gateway client).
- `src/teacher_gateway.rs`: the serve-role gateway, the live-versus-teacher
  gate and the teacher-traffic marker.
- `src/orchestration.rs`: live completions mark Gail busy. Teacher traffic
  skips user metrics, candidate telemetry, specialists, the mirror and the
  ledger.
