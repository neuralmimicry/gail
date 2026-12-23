# Model rotation

Gail keeps each local LLM endpoint (one host's `llama-cpp` unit) on the newest
release of its model family that fits the host. It finds new releases on the
Hugging Face Hub, works out how each release would sit in each host's memory
tiers, and publishes the result as a plan. A oneshot on each host then
measures the host, downloads and verifies the files, puts a canary through
Gail's eval set and swaps the unit, rolling back on a functional failure.

Everything is off by default. `model_rotation.enabled: false` and
`mode: plan_only` mean that merging or deploying this code changes nothing
live until the configuration says so.

## Policy

The owner's direction (23 December 2026) is that moving to a newer version of
a model is a necessity, because it always improves the intelligence
available. Comparing vendors is still valid, to find a more intelligent and
performant choice. In practice:

- **Newest generation is the desired state.** Within a family, the newest
  generation that fits a host is planned. With `generation_fallback` (now on
  by default), when the newest generation does not fit, the newest one that
  does, provided it is still newer than the incumbent. A host is never
  planned an older generation than it runs.
- **Speed affects routing only.** A slow host is never a reason to keep the
  old model. Measured speed sets the endpoint's routing hint: its pool weight,
  whether long prompts may go there, and whether it is usable at all. It also
  chooses `llama-server` arguments (micro-batch, op offload). It never blocks
  or reverts an upgrade.
- **Only functional failures roll back.** A canary fails, and a swap is
  undone, only when the model:
  - does not load;
  - fails the chat/JSON check;
  - scores below `policy.min_quality_score` (0.5) on Gail's eval set; or
  - scores more than `policy.max_quality_regression` (0.15) below the
    incumbent on the same host.

  A failed candidate is remembered on that host and not planned there again
  at the same revision for `policy.retry_failed_after_seconds` (7 days).
- **The unusable floor is a routing state.** An endpoint whose *measured*
  generation speed is below `policy.unusable_below_tokens_per_second` (0.5)
  is marked unusable. Family-alias routing then skips it while any other
  endpoint can serve. It keeps the newer model and is not rolled back.
  Estimates never mark an endpoint unusable.
- **Bigger beats newer-but-smaller.** `policy.prevent_downsize` (on) keeps a
  newer model with fewer total parameters from replacing a bigger incumbent,
  unless Gail's own eval scores it at least as well.
- **Vendors are compared; switching is opt-in.** Challenger families are
  discovered from ollama.com and the Hub, ranked by downloads summed over each
  family's versions (see [Challenger discovery](#challenger-discovery)). Each
  endpoint's plan ranks the incumbent, its own family's pick and every other
  family's pick by intelligence and performance.
  `policy.cross_family.switch` (off) lets a challenger replace the family. It
  needs Gail's own eval behind it, and a combined score at least
  `min_score_margin` (0.05) above the family's pick.

## Parts

| Part | Where | What it does |
|---|---|---|
| Catalog | `serve` role, `catalog.rs` | Polls the Hub (public API, unauthenticated, every `poll_interval_seconds`, at least 15 min apart) for each family's `authors`. It keeps chat LLMs and finds the trusted `<Name>-GGUF` repo, pinned to a commit, with shard sizes and sha256s. For each preferred quant it reads the GGUF header with HTTP range requests (first 256 KiB, growing to 64 MiB) and classifies the tensors. Those classes are cached per revision, so headers are read once. It also reads public eval results from the model card's `model-index`. If a poll fails, the last good catalog stays in use. |
| Vendors | `serve` role, `vendors.rs` | Once a day, ranks model families by downloads on ollama.com and the Hub, summed over all versions and sizes, and nominates the top eligible ones as challenger families (see [Challenger discovery](#challenger-discovery)). |
| Facts | each executor run, `facts.rs` | Measures the host: MemTotal and MemAvailable; the unit's cgroup `memory.max`/`memory.high` (tightest along its ancestry); disk free and the storage class under `models_dir`; each GPU's VRAM and PCIe link; CPU model and count; the llama.cpp build and which architectures it knows; and the serving process's RSS (anonymous and file-backed), VRAM, and `/metrics` speeds. |
| Tiering | `planner`, `tiering.rs` | Places a model's tensor classes in GPU, RAM and disk tiers, and estimates generation and prompt speed (see [MoE-aware fit](#moe-aware-fit)). |
| Eval | executor canary, `eval.rs` | Gail's fixed eval set `gail-eval-v1`: a JSON object, three short reasoning tasks, two code tasks and a trading advisory in the advisor schema (weighted 2). The result is a weighted score from 0 to 1, plus measured speeds. |
| Planner | `serve` role, `planner.rs` | Builds each endpoint's capacity from fresh facts, falling back to configuration. It picks the newest-generation candidate that fits, records the placement, speed, intelligence, routing hint, build requirement and cross-family comparison, and labels where each figure came from. |
| Plan | `plan_path` and `GET /v1/model-rotation/plan` | A versioned JSON contract, rewritten whenever its content changes. |
| Gate | `GET /v1/model-rotation/gate?host=H` | Reports whether H's endpoint is idle and covered by a healthy peer in the same `tier`. |
| Lease | `POST`/`DELETE /v1/model-rotation/lease` | Serialises canaries, swaps and incumbent evals across hosts (see [Leases](#leases)). |
| Alias | `/v1/chat/completions` with model `qwen-latest` or `qwen` | Routes to the newest generation served by a healthy endpoint. See [Routing](#routing). |
| Executor | each host, `gail --role model-rotator` (oneshot, systemd timer), `executor.rs` | Moves the local unit toward the plan, as far as the mode allows. |
| Status | `<status_dir>/<host>.json` on the host, and `POST /v1/model-rotation/status` | Each run's state, facts, canary, eval baselines and failed candidates. Gail persists the reports to its own `status_dir` and replans from them. |

## Live capacities

Executors report facts on every run. The planner uses a host's facts while
they are younger than `policy.facts_max_age_seconds` (6 h), and falls back to
the endpoint's configuration otherwise. The plan labels each figure in
`budget.basis` as `measured`, `config` or `conservative`, and gives
`facts_age_seconds`. A host without fresh facts gets a `facts_missing` action
item.

- **RAM budget.** Measured `MemAvailable`, plus the incumbent's anonymous RSS
  (freed by the swap; its page cache already counts as available), minus
  `memory_headroom_gib`. When the unit is not running (no MainPID when the
  facts were gathered), nothing is added: `MemAvailable` already holds that
  memory. A configured `ram_budget_gib` is a cap: a live report can lower the
  budget but never raise it. Without one, the budget never exceeds installed
  memory minus the headroom, nor `policy.max_ram_budget_gib` (384). The
  unit's cgroup limit caps it too (page cache is charged to the cgroup).
- **VRAM budget.** Measured free VRAM, plus what the incumbent holds, minus
  `vram_reserve_gib` (0.5 by default; set more where the display or other jobs
  use the GPU, e.g. sm00 ≥ 4, sm01 ≥ 6). Capped by `vram_budget_gib`.
- **Disk.** Measured free space. Bytes of the candidate already on the host
  (complete or `.part`, at the same repo and revision) count as allotted to
  it, so a deferred swap does not turn the plan into a permanent Keep.
- **KV cache.** Sized from the production context and sequences (the running
  unit's own `-c` and `--parallel`, else `serve_args`, else the endpoint's
  `ctx_size`/`parallel`, else `tiering.default_ctx_size` 16384 and
  `default_parallel` 4) and the model's KV geometry from the GGUF header (see
  [MoE-aware fit](#moe-aware-fit)). `-ctk`/`-ctv` cache types are honoured.
  Without a header the `kv_cache_gib` allowance applies.
- **Storage, PCIe, CPU, llama.cpp build.** Measured; configuration is
  the fallback (`storage`, `pcie_gbps`, `llama_cpp_build`, bandwidth and FLOP
  overrides on the endpoint).

The planner applies these rules wherever they apply. For example, qc04 is
configured with 31 GiB but has 128 GB; its first report replaces the stale
figure.

## MoE-aware fit

A mixture-of-experts model reads only a few experts per token.
Qwen4-35B-A3B has 256 experts, 8 of them used, so about 3 GiB of its weights
are active per token. That cuts compute and memory bandwidth per token. It
does not cut the footprint: every expert must be reachable. On n1sdp the
Q4_K_M uses 18.0 GiB of RAM (14.6 of it file pages) plus 14.2 GiB of VRAM,
against 5.9 GiB in total for the 9B.

The GGUF header of Qwen4-35B-A3B Q4_K_M (`qwen4exp`, 30.6 GiB) splits into:

| Class | Tensors | GiB |
|---|---|---|
| Dense | Attention, norms, router, shared experts (`_shexp`) | 2.0 |
| Experts | `blk.N.ffn_{gate,up,down}_exps` | 16.9 |
| Lazy tables | `per_layer_token_embd` (the PLE n-gram table, read a few rows per token) | 10.7 |
| Embedding and output | | 1.0 |

The planner places them per tier:

1. Dense tensors, the output head, the KV cache and a compute buffer go to the
   GPU first.
2. Then as many whole expert layers as the remaining VRAM holds. The rest
   stay in RAM (`--n-cpu-moe N`, or `--fit on --fit-target <reserve>` on
   builds ≥ b13141).
3. Storage decides what must be resident.
   - **NVMe, SSD or RAM:** pages well, so lazy tables (all but
     `lazy_hot_fraction`, 10 %) and cold experts (`cold_expert_fraction`,
     15 %) stay on disk and page in through mmap.
   - **HDD, network or unknown:** every byte the model touches must fit in
     RAM or the page cache.

   On a CPU host with a 30 GiB budget, Q4_K_M fits from NVMe (about 21 GiB
   resident, 12 GiB paged) but not from an HDD (33 GiB resident).

The header also gives the KV geometry. Qwen4-35B-A3B has 40 blocks with
full attention every 4th layer: 10 attention layers with 2 KV heads of 256
(key and value) plus a 128-wide sparse-attention indexer key, and 30
recurrent layers whose state is about 2.1 MiB per sequence. At f16 that is
23 040 bytes per token, about 0.7 GiB at `-c 32768`, and 5.9 GiB at
`-c 262144 --parallel 4`. Dense models without recurrent layers use
`head_count_kv × (key_length + value_length)` on every layer.

Speed estimates use the same placement:

- **Generation:** the active bytes per token over the bandwidth of the tier
  that holds them, plus paging and lazy-row reads.
- **Prompt:** compute per token. When experts sit on the CPU with op offload,
  it adds streaming those experts over PCIe once per micro-batch. This is
  why sm00, an RTX 3060 on a PCIe Gen3 x1 riser (about 1 GB/s), manages
  about 41 tok/s on prompts. The planner compares op offload at micro-batch
  512, 1024 and 2048 (if VRAM allows) with `--no-op-offload`, and emits the
  faster option.

The incumbent's measured speed calibrates the CPU-side estimates only when
it is a dense model running from RAM (the qc hosts today). Two kinds of
incumbent would inflate the calibration, so they leave the estimate
uncalibrated until a canary measures the new model:

- A GPU-offloaded incumbent keeps host buffers resident that it never reads
  per token. sm01's 9B holds 8.3 GiB of host memory and 5.3 GiB of VRAM at
  46 tok/s.
- A MoE incumbent reads only its active share per token.

Estimates steer routing and arguments only; they never block an upgrade.

Measurements replace the estimate's fit decision:

- **A canary on this host:** its RSS and VRAM decide whether the model fits
  here. The canary runs at `-c 4096 --parallel 1`, so the planner adds the
  production shape's extra KV cache (to VRAM when the dense tensors sit on
  the GPU, else RAM).
- **A `--no-mmap` canary on any host:** holds every weight, so its total
  stands in for the whole file on every host.
- **Storage that does not page well:** the planner takes the larger of the
  measurement and the tier model, because a short run does not touch every
  expert.

The canary runs with mmap where storage pages well (as production does) and
with `--no-mmap` elsewhere.

Without tensor classes (header unreadable, or `tiering.fetch_tensor_headers:
false`), the old conservative estimate applies: whole files plus the KV
allowance, or a measured total (`measured_resident` pins figures by hand).

## Routing

The plan gives each endpoint a routing hint for what it serves now:

| Field | Meaning |
|---|---|
| `usable` | False only when measured generation speed (from llama-server `/metrics`, or the incumbent's eval) is below `policy.unusable_below_tokens_per_second`. |
| `weight_hint` | Measured or estimated generation speed divided by `policy.target_tokens_per_second` (10), clamped to 0.1–1. 0 when unusable. |
| `prefill_heavy_ok` | Prompt speed at or above `policy.slow_prompt_tokens_per_second` (50), or unknown. |

The `qwen-latest` and `qwen` aliases work as follows:

1. Skip unusable endpoints while any usable one remains.
2. Take the newest generation among those left.
3. Send prompts estimated above `policy.prefill_heavy_prompt_tokens` (3000,
   at four characters a token) to `prefill_heavy_ok` endpoints when there
   are any.
4. Share requests between equals in proportion to their weight hints
   (weighted round robin).

Profiles with weight 0 (held out of the pool, e.g. qc01) and trained profiles
that share a host group are skipped. Explicit model names keep their
existing routes.

The advisor pool weights and the trading quorum are not changed by these
hints. Whether they should feed the advisor pool is an open question for the
owner.

## Intelligence and vendors

A candidate's intelligence score comes from one of two sources:

1. **Gail's own eval** (`own_eval`). The average score of every comparable
   `gail-eval-v1` run of that model alias: executor canaries, and the
   incumbent baselines that executors refresh every
   `incumbent_eval_max_age_seconds` (7 days) in canary and rotate modes.
   A run with an unanswered task is not comparable.
2. **Trusted public results** (`public`). The mean of the model card's
   `model-index` results for `policy.public_benchmarks` (MMLU-Pro, GPQA,
   LiveCodeBench, IFEval, BBH, MATH). Only results the Hub marks `verified`
   count, unless `trust_unverified_public_evals` is on.

The combined score is `(1 - performance_weight) × intelligence +
performance_weight × performance`, where performance is the generation speed
over `target_tokens_per_second`. The default weights are 0.75 and 0.25.

### Challenger discovery

Other vendors are the model families on ollama.com and the Hugging Face Hub.
How much a family is used is a good guide to which ones to compare, but only
when it is counted per family. A release from last week has few downloads of
its own, while its earlier versions have many. So a family is ranked by its
downloads summed over **all** its versions and sizes, and a new release
inherits its family's rank. Its own count is never used.

A background task in the serve role reads two sources, at most once a day
(`vendor_discovery.refresh_seconds`, at least 86400):

- the Hub's `/api/models` text-generation listing and its GGUF listing, both
  sorted by downloads (`hf_listing_limit` entries each, default 500);
- the ollama.com library page (`/library?sort=popular`) with each model's
  pull count.

Each model maps to a family key. `Qwen/Qwen4-35B-A3B`, `qwen2.5-coder` and
`unsloth/Qwen3.8-27B-GGUF` are all `qwen`; `gpt-oss-20b` is `gpt-oss`;
`Mistral-Small-3.2-24B` is `mistral`. A fine-tune or a quantisation counts
toward its `base_model`. Embedding, reranker, OCR, speech and vision-only
models are left out. A family's score is its share of the Hub total plus its
share of the ollama.com total, because the Hub counts the last 30 days and
ollama.com counts all time.

A family is nominated as a challenger only if all of these hold:

- its licence (that of its most downloaded original repo) is in
  `eligible_licences` (Apache-2.0 and MIT, since the product is commercial);
- its organisation is known: `family_orgs` maps each family to its own Hub
  organisations (`qwen: [Qwen]`, `gpt-oss: [openai]`, `glm: [zai-org,
  THUDM]` and so on). Download tallies never decide who the family's
  publisher is, so a popular repacker (even one whose repos carry no
  `base_model` tag) never becomes one. A family missing from `family_orgs` is
  listed with a flag naming the key to add;
- GGUF builds exist from `ggml-org`, one of the family's organisations, or a
  `trusted_gguf_publishers` entry (unsloth, bartowski, lmstudio-community).
  Nobody else is trusted (`gguf_seen` lists every publisher observed, as
  evidence only);
- it released an original repo within `recent_release_days` (365);
- it is not configured already and not in `exclude_families`.

At most `max_challengers` (3) are nominated, in rank order. Families under any
other licence, or an unknown one, are listed in the plan with a `flag` and a
plan note for the owner's review. They are never nominated.

The family's licence only decides nomination. Every release of a challenger
is then checked under its own `license:` tag (`eligible_licences` on the
challenger family): a release under another licence, or none, is skipped with
the reason, even if the family's earlier releases were Apache-2.0.

Nominations are never taken from a cache as they were written. Loading
`cache_path` (at start or in the dry run), every fetch, and every
`with_challengers` call re-derive trust and nomination from the stored counts
under the current configuration (`exclude_families`, `eligible_licences`,
`family_orgs`, `trusted_gguf_publishers`, `max_challengers`). A cache from
before `gguf_seen` existed trusts nobody until the next refresh. A ranking
older than `stale_after_days` (7), because refreshes keep failing, sets
`vendors_stale` in the plan, adds a note, and nominates nothing until a
refresh succeeds.

Every Hub and ollama.com response body is read with a cap of 8 MiB (checked
against `Content-Length`, then while streaming). A larger body fails that
fetch, which keeps the last good list.

A nominated family joins the catalog like a configured one, with four
differences:

- every file of a quant must carry a sha256 (`require_sha256`), or the quant
  is dropped;
- a Hub failure for a challenger leaves it at its last good entry, or empty
  with the reason. It never fails the catalog for the configured families;
- a challenger gets no routing aliases;
- its generation is read from the model name after the organisation, where a
  size is never a version and an unversioned first release (`gpt-oss-20b`)
  is generation 1.

Requests send `User-Agent: gail-model-rotation/<version>` and nothing about
the user, the estate or the host. The report is cached at `cache_path`, so a
restart does not refetch. A failed fetch keeps the last good list and shows
its error as `vendors_error` in `GET /v1/model-rotation/status`. Nothing is
fetched on the request path.

The plan's `vendors` lists the top `show_top` (15) families with their
totals, licence and flag. Every `comparison` row carries `family_downloads`:
rank, Hub downloads (30 days), ollama.com pulls, licence and eligibility.

Downloads only nominate and rank. Switching an endpoint to another family
still needs `policy.cross_family.switch` (off by default), Gail's own eval
behind the challenger, and the score margin below.

### Configured families

Families can also be configured by hand, each with its own trusted
publishers:

```yaml
model_rotation:
  families:
    - name: qwen                # the default family
    - name: gemma
      authors: [google]
      gguf_publishers: [ggml-org, unsloth]
      aliases: [gemma-latest]
    - name: mistral
      authors: [mistralai]
      gguf_publishers: [ggml-org, mistralai]
  policy:
    cross_family:
      switch: false             # report only (default)
      min_score_margin: 0.05
      families: []              # [] = all configured families
```

Each endpoint stays in its own `family`, where newest-generation rotation is
on. The plan's `comparison` lists:

- the incumbent (`current`);
- the endpoint's family pick (`pick`);
- every other family's pick (`challenger`).

Each row gives intelligence (with its source), measured or estimated speed,
and the combined score.

With `switch: true`, a challenger replaces the family pick only if:

- it has Gail's own eval behind it; and
- its combined score is at least `min_score_margin` above the family pick
  (or above the incumbent, when the family has no pick).

A public score alone never switches vendors.

## llama.cpp builds

New architectures need new llama.cpp builds. Qwen4 (`qwen4exp`) needs b13141
or later; the estate's qc hosts run b11670/b11370. `llama_cpp.min_builds`
maps architectures to minimum builds (`qwen4exp` and `qwen4_moe` are
13141); `fit_min_build` is the first build with `--fit`.

- **The plan.** A host whose reported build is too old for the desired model
  stays `rotate`, because the newer model is still the target. It also gets:
  - `blocked_by: llama_cpp`;
  - an action item: "needs llama.cpp >= b13141 for `qwen4exp` (host has
    b11670): install the prebuilt centriq2400 artefact, built where it fits",
    with a `build` request for the build scheduler (below).

  A reported build number decides, because an architecture name can predate
  the implementation a release needs. The estate's b11670 `libllama.so`
  already contains an early `qwen4exp`. Only without a build number does the
  architecture check decide. An unknown build gives a `llama_cpp_unknown`
  item.
- **The executor never builds llama.cpp.** Before downloading, it refuses
  (`refused_llama_cpp`, exit 12) in either case:
  - the reported build is below the plan's `min_llama_cpp_build`;
  - the binary (and the `libllama*.so` next to it) does not know the GGUF
    architecture.

  After the download it checks the file's own architecture again.

### Build requests (for the build scheduler)

The rotator never builds. Each `llama_cpp_upgrade` item carries a `build`
request, and the plan's `builds` merges them into one per target:

| Field | Meaning |
|---|---|
| `target` | `centriq2400` (qc hosts), `neoverse-n1-cuda` (n1sdp), `broadwell-cuda` (sm00, sm01); from the host's CPU and GPU |
| `arch`, `cuda` | `aarch64` or `x86_64`; whether the build needs CUDA |
| `min_build`, `architecture` | the oldest build that serves the model (`13141`), and the GGUF architecture that needs it |
| `est_cores`, `est_peak_ram_gib` | the estimate the scheduler places by: 4 jobs, about 5 GiB CPU-only, 14 GiB with CUDA |
| `min_ram_gib`, `ram_per_job_gib` | peak RAM at one job, and per extra job, so a scheduler can cut `-j` to fit |
| `hosts` | hosts waiting for the artefact |
| `cross_compile` | for aarch64 targets: an x86_64 builder with the `aarch64-linux-gnu` toolchain and `-mcpu` tuning, plus the CUDA cross toolkit (sbsa) for `-cuda` |
| `native_builders` | estate hosts of the same architecture with their spare RAM, cores, the jobs that fit and `fits_now` |
| `never_on` | `llama_cpp.never_build_on` (`qc*`) |

CUDA builds cost several times more than CPU-only builds, because nvcc
compiles the ggml-cuda kernel instances. The estimates come from
`llama_cpp.build_cpu` and `llama_cpp.build_cuda` (`jobs`, `base_ram_gib`,
`ram_per_job_gib`). Peak RAM is `base + per_job x jobs`.

A builder's spare RAM is its MemAvailable, minus the running server's
file-backed resident set (its mmap'd weights; evicting them slows
production), minus `memory_headroom_gib`. It is measured from the executor's
facts, or configured when no facts are fresh (`basis`).

A builder's spare CPU is its logical CPUs minus its 5-minute load average
(the 1-minute one if that is all there is), rounded down, from fresh facts
only (`spare_cores`). `jobs` is the smallest of the cost's `jobs`, the jobs
that fit in spare RAM, and `spare_cores`, so a build never defaults to all
cores. A host whose spare CPU is unknown gets 0 jobs (`note` says why). A
host that serves an advisor (`advisor: member` or `primary`, or no role set)
is not listed at all unless it has at least one measured spare core, and it
lends at most `llama_cpp.advisor_build_core_fraction` (0.5) of its cores,
however idle the 5-minute load looks: the advisor needs them the moment a
request arrives.

**The scheduling rule** (owner, 23 December 2026). ARM64 builds can run on
n1sdp, but n1sdp has only 32 GB and 4 cores and serves Qwen4.

- Build on n1sdp only if the build fits beside its running server
  (`native_builders[].fits_now`, with that many `jobs`).
- Otherwise, schedule the build elsewhere by spare capacity, for example as
  an x86_64-to-aarch64 cross-compile (`cross_compile`).
- Never build on the Centriq qc hosts (`never_on`). Heavy aarch64 builds
  crashed qc01 and qc00.
- Never pin a target to one builder. `native_builders` lists candidates, not
  a choice.
- GitHub-hosted runners are not allowed.

### Proposed delivery (for swarmhpc)

1. **Schedule** each request in the plan's `builds` by the rule above,
   pinned to a llama.cpp tag at or above `min_build`. Typical outcomes:

   | Artefact | Hosts | Likely builder |
   |---|---|---|
   | `centriq2400` | qc00–qc05 | n1sdp when it fits (CPU-only, about 5 GiB), else an x86_64 cross-compile (`-mcpu=falkor`) |
   | `neoverse-n1-cuda` | n1sdp | An x86_64 cross-compile with the sbsa CUDA toolkit (about 14 GiB does not fit beside n1sdp's Qwen4) |
   | `broadwell-cuda` | sm00, sm01 | Any x86_64 host with spare capacity, under a capped slice, with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` |

2. **Publish** each artefact (tarball plus `sha256`) to the qc01 NFS mirror
   at `/srv/gail-training/llama.cpp/<tag>/<target>/`.
3. **Install** with the swarmhpc `llama_cpp` role:
   - verify the sha256;
   - unpack to `/opt/llama.cpp/<tag>-<target>`;
   - switch the `/opt/llama.cpp/current` symlink;
   - leave a restart-pending marker.

   The running unit is restarted only by the quiet-restart hooks or the
   rotation executor, one host at a time. Keep the previous tag for rollback.
4. Point `executor.llama_server_bin` at
   `/opt/llama.cpp/current/bin/llama-server`, so the next executor run sees
   the new build and the plan's block clears.

## Modes

The plan carries `model_rotation.mode`, and each executor carries
`model_rotation.executor.mode`. An executor acts on the lower of the two, so
either side can hold rotation back.

| Mode | Executor does |
|---|---|
| `plan_only` (default) | Measures and reports the host (facts), and reports `planned`. No downloads, no processes, no restarts, no requests to the production unit. |
| `canary` | 0. Removes stranded downloads (see [Stranded downloads](#stranded-downloads)).<br>1. Refreshes the incumbent's eval baseline if it is missing or stale (7 requests to the production unit), only under the lease and while the endpoint is idle.<br>2. Refuses a llama.cpp build that does not know the GGUF architecture, before downloading.<br>3. Checks disk space, including `disk_margin_gib`.<br>4. Downloads from a LAN mirror (`mirror_dirs/<repo>/<file>`) or the Hub. Downloads resume, are pinned to the revision and are sha256-verified.<br>5. Checks the downloaded file's architecture against the build again.<br>6. Takes the rotation lease, then starts a canary `llama-server` on `canary_port` with the plan's placement arguments, only when `MemAvailable` minus production's file-backed resident set (its mmap'd weights) covers the estimate plus headroom. mmap is on where storage pages well; `--no-mmap` is used elsewhere. If production holds the VRAM the canary needs, it runs on the CPU as a functional check only: `-ngl 0`, `--device none` (builds that know it) and no visible CUDA/HIP devices, so it never creates a GPU context.<br>7. Puts the canary through the eval set. A functional failure fails it; speed does not. Requests that time out or fail in transport are unanswered, not wrong: a verdict that depends on them is `canary_inconclusive` (retried, never a failure record).<br>8. Records RSS (anonymous and file), VRAM, speeds, the eval and the routing usability. The production unit is never touched. |
| `rotate` | Everything in `canary`, then:<br>1. Takes the shared service-hook lock (`/run/lock/swarmhpc-service-hook.lock`, non-blocking).<br>2. Requires Gail's gate to be open and the rotation lease.<br>2a. Re-measures memory and VRAM right before the restart; if the model no longer fits (with what the incumbent gives back), the swap is deferred (`swap_deferred_memory`).<br>3. Writes the drop-in `/etc/systemd/system/<unit>.service.d/60-gail-model-rotation.conf`, which replaces `ExecStart` with the model, alias, `serve_args` and the plan's arguments.<br>4. Runs `daemon-reload` and `try-restart`.<br>5. Waits for `/health` and requires `/v1/models` to list the new alias. A unit that fails or stops while loading is rolled back at once, not after the start timeout.<br>6. Repeats the JSON check, or runs the full eval when there was no GPU-placed side-by-side canary.<br>7. On a functional failure, restores the previous drop-in, restarts and re-checks health (`rolled_back`). A slow but working model stays, with `usable: false`. An in-place check where fewer than `in_place_min_answered_fraction` (0.5) of the tasks were answered is no verdict, but the unit is not serving either (the advisor pool calls the host directly), so it is rolled back without a failure record (`rolled_back_unanswered`, exit 14) and backs off like an inconclusive canary. If at least that share was answered and every answer passed, the swap stands (noted). |

If the host does not have enough free memory for a side-by-side canary:

- **`canary` mode** reports `canary_deferred_memory` and swaps nothing.
- **`rotate` mode, ordinary endpoint:** the swap itself is the canary, under
  the gate, with the full eval in place and with rollback.
- **`rotate` mode, unique-tier endpoint** (`unique_tier: true`, n1sdp): never
  swapped in place. It needs a side-by-side canary that passed, plus
  `allow_unique_tier_swap: true`.

Deleting the drop-in and restarting the unit returns the host to the model
Ansible rendered.

Every status the executor writes or posts carries the previous run's
`failed_candidates` and `incumbent_eval` forward, including the early
returns (`plan_unavailable`, `no_plan_entry`), so a candidate that just
failed is never picked again before `retry_failed_after_seconds`. Gail reads
the status files before it serves or makes its first plan after a restart.

### Functional failure versus speed

| Outcome | Counts as |
|---|---|
| Process or unit exits while loading, or not healthy within `canary_start_timeout_seconds` | `load` failure (it is not serving at all) |
| JSON task answered and wrong | `json` failure |
| Best-case score (unanswered tasks counted as passed) below `min_quality_score` | `eval_floor` failure |
| Best-case score more than `max_quality_regression` below a fully answered incumbent baseline | `eval_regression` failure |
| A request timed out (`eval_request_timeout_seconds`, 900), failed to connect, was cut off, or got 408/429/502/503/504 | Unanswered: no verdict, retried; the incumbent and the candidate are treated alike |
| Slow generation or prompts | Routing only (`usable`, `weight_hint`) |

An inconclusive canary or an unanswered in-place check is recorded in the
status as `inconclusive` (the candidate, the stage, a consecutive `count`,
`retry_after_unix`). Until `retry_after_unix` the executor reports
`inconclusive_backoff` (exit 14) without loading the candidate, taking the
lease or restarting anything. The interval is
`executor.inconclusive_retry_base_seconds` (6 h), doubled for each further
consecutive inconclusive run, up to `inconclusive_retry_max_seconds` (7
days). A verdict (passed, failed, rotated) or a different candidate starts
again. A host whose eval always times out therefore stops reloading a 34 to
48 GiB canary next to production on every timer run.

### Leases

Each canary, swap and incumbent eval runs under Gail's rotation lease
(`POST /v1/model-rotation/lease {host, purpose}`, released with `DELETE
?host=H`). Gail grants it only when:

- every endpoint has an `advisor` role (`none`, `member` or `primary`). While
  any is unset the advisor rule cannot be checked, so every lease is refused
  (`refused: true`; the executor reports `refused_lease`, exit 12) and the
  plan lists `advisor_role_unset` for those hosts. `plan_only` needs no
  lease and is unaffected;
- fewer than `policy.lease.max_concurrent` (1) other hosts hold one;
- no other holder is in the same `tier`;
- it would not put the big advisor's host (`advisor: primary`) together with
  any other advisor host (`advisor: member` or `primary`).

A lease expires after `policy.lease.ttl_seconds` (20 minutes). The executor
renews it every third of its remaining life while it works (a long canary
keeps it), and stops renewing when it releases it or exits. A dead executor
or a reboot therefore frees it within the TTL. A renewal that fails is
retried within 15 s. The lease counts as lost once Gail refuses a renewal
or it runs out without one. A lost lease never restarts production: the
swap is not started (`lease_lost`, exit 14). A rollback to the incumbent
always runs, lease or not, and its detail notes the loss. A canary carries on
to its verdict (it never touches production), and the swap that may follow
asks for the lease again. A status report from a host
also ends that host's lease, since the executor reports only after its run
is over: a later run that finds `keep` or `active` frees a lease a crashed run
left behind.

`lease_path` is the source of truth. Every grant, renewal and release reads
it, applies the change and writes it back under an exclusive lock on
`<lease_path>.lock` (on a blocking thread, never an async worker), so Gail
processes that share the file never grant conflicting leases. Writes are
atomic and durable: a temp file, fsynced, renamed, then the directory
fsynced. A lease that cannot be written is not granted (`lease not
recorded`; the executor reports `lease_unavailable`, exit 14). An unreadable
file grants nothing while it is younger than the TTL, because it may still
hold a live lease. Once it is older, every lease it held has expired, so it
is moved aside to `<lease_path>.unreadable-<unix>`, logged as an error and
treated as empty.

**Leases need one Gail replica, or a shared filesystem with working
`flock`.** A hostPath is per node: replicas on two nodes would each lock and
read their own file and could grant conflicting leases. The live deployment
runs one replica with the Recreate strategy and keeps `/app/data` on a
hostPath on qc01, so this holds. Before scaling Gail out, move `lease_path`
to shared storage that supports `flock` (not every NFS setup does). `lease_path` and
`vendor_discovery.cache_path` default to `leases.json` and `vendors.json`
next to `status_dir`, the persistent volume, unless set. A host without the
lease reports `busy_lease` (exit 10) and retries.

### One run per host

Each executor run holds `executor.run_lock_path`
(`/run/gail-model-rotator.lock`) with `flock` from start to finish. A second
run on the host, from a timer overlap or a manual start, exits at once as
`busy_run` (exit 10). It downloads, launches, writes and reports nothing,
since a report would end the lease the running one holds. It is never
recorded as a `load` failure from the shared canary port.

### Stranded downloads

Every model directory the executor downloads into carries a
`.gail-model-rotation` marker, touched whenever the plan wants it. In canary
and rotate modes each run removes marked directories the plan no longer wants
once the marker is older than `executor.stranded_grace_seconds` (2 days), or
at once when disk free is below `disk_margin_gib`. In the wanted directory it
removes other quants' files and partial downloads on the same terms. It never
touches an unmarked directory (the Ansible-rendered model), what the plan
wants, the file the unit is running or anything the drop-in names. Removed
paths are listed in the status (`cleaned_up`). `cleanup_stranded: false`
turns this off.

### Exit codes

These are the same codes the quiet-restart hooks use.

| Code | Meaning |
|---|---|
| 0 | Done or nothing to do: `keep`, `active`, `planned`, `canary_passed` or `rotated` (including a slow but working rotation). |
| 10 | Busy: the lock is held, another run on the host holds the run lock (`busy_run`), Gail has requests in flight, or another host holds a conflicting lease. |
| 11 | No failover: no healthy peer covers the tier. |
| 12 | Refused: disk, a llama.cpp build without the architecture, a missing gate or lease URL, unset advisor roles (`refused_lease`), the run lock cannot be opened (`run_lock_unavailable`), lock or drop-in errors. |
| 13 | Unhealthy: the canary failed functionally (incumbent untouched) or the unit was rolled back. |
| 14 | Pending: the plan is unavailable, a download is incomplete or failed its checksum, the canary or swap is deferred for memory, the canary was inconclusive or the in-place check went unanswered (then `inconclusive_backoff` until its retry time), Gail's lease endpoint is unreachable or could not record the lease, or the lease was lost before the swap (`lease_lost`). Retried on the next timer tick. |

## Runbook: promoting hosts

Promote one host at a time, ordinary hosts before unique-tier ones.

1. **Install the executor** (swarmhpc): the `gail --role model-rotator` timer
   with `executor.mode: plan_only`, `collect_facts: true` and
   `report_to_gail: true`. Give it a token with scopes
   `[status, model_rotation]` listed explicitly (an unscoped or `*` token is
   refused), one per host, with client id `model-rotator-<host>` (a shared
   token is refused). Within a timer period:
   - `GET /v1/model-rotation` shows the host's facts;
   - the plan's `budget.basis` says `measured`;
   - the `facts_missing` action item goes.
2. **Clear the action items.** For `llama_cpp_upgrade`, install the prebuilt
   artefact ([llama.cpp builds](#llamacpp-builds)). The next executor run
   reports the new build, and `blocked_by` clears.
3. **Canary.** Set the host's `executor.mode: canary` while the plan stays
   `plan_only`, then set `model_rotation.mode: canary`. The executor then:
   - downloads the model;
   - measures the incumbent's eval baseline;
   - runs the side-by-side canary.

   Check `statuses.<host>.canary`:

   | Field | Expect |
   |---|---|
   | `passed` | true |
   | `eval.score` | Against the incumbent's |
   | `resident_*_gib`, `vram_gib` | Fit the host |
   | `tokens_per_second` | Plausible |

   A failed canary is remembered (`failed_candidates`), and the host keeps
   its model.
4. **Rotate.** Set the host's `executor.mode: rotate`, then
   `model_rotation.mode: rotate`. Each host still waits for the gate (idle,
   with a healthy peer). Watch `state: rotated` and the routing hint. A slow
   host stays on the new model with a low weight or `usable: false`. That is
   the policy, not a fault.
5. **Unique tier** (n1sdp): set `allow_unique_tier_swap: true` only after a
   side-by-side canary there has passed.
6. **Roll back by hand** (if ever needed): delete the drop-in, restart the
   unit, and set that executor's `mode: plan_only`.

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
  # lease_path: default leases.json next to status_dir (one Gail replica, or shared storage with flock)
  memory_headroom_gib: 4
  kv_cache_gib: 2               # KV allowance only when the GGUF header is unknown
  disk_margin_gib: 10
  families:                     # default: one Qwen family as below
    - name: qwen
      authors: [Qwen]
      gguf_publishers: [ggml-org, Qwen]
      aliases: [qwen-latest, qwen]
      preferred_quants: [Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_K, Q3_K_M, Q2_K]
      generation_fallback: true # newest generation that fits, if newer than the incumbent
      # generation_pattern: '(?:^|[/_\-:\s])qwen[-_]?v?(\d+)(?:\.(\d+))?'
      # require_sha256: false   # true for discovered challengers
  vendor_discovery:             # challenger families by family downloads
    enabled: true
    refresh_seconds: 86400      # at least a day
    # cache_path: default vendors.json next to status_dir
    ollama_base: https://ollama.com
    hf_listing_limit: 500       # per Hub listing (text-generation, GGUF)
    max_challengers: 3
    recent_release_days: 365
    eligible_licences: [apache-2.0, mit]
    trusted_gguf_publishers: [unsloth, bartowski, lmstudio-community]
    family_orgs:                # each family's own Hub organisations (the allow-list)
      qwen: [Qwen]
      gpt-oss: [openai]
      mistral: [mistralai]
      # gemma, llama, deepseek, phi, granite, olmo, smollm, glm, kimi,
      # minimax, falcon, nemotron, exaone: see the defaults in vendors.rs
    exclude_families: []
    show_top: 15
    stale_after_days: 7
  policy:
    prevent_downsize: true
    unusable_below_tokens_per_second: 0.5   # routing floor, never a rollback
    slow_prompt_tokens_per_second: 50
    prefill_heavy_prompt_tokens: 3000
    min_quality_score: 0.5
    max_quality_regression: 0.15
    retry_failed_after_seconds: 604800
    facts_max_age_seconds: 21600
    max_ram_budget_gib: 384     # ceiling for endpoints without ram_budget_gib
    lease: {max_concurrent: 1, ttl_seconds: 1200}   # renewed while held
    performance_weight: 0.25
    target_tokens_per_second: 10
    cross_family: {switch: false, min_score_margin: 0.05, families: []}
    public_benchmarks: [mmlu-pro, gpqa, livecodebench, ifeval, bbh, math]
    trust_unverified_public_evals: false
  tiering:
    fetch_tensor_headers: true
    expert_patterns: ['_exps\.']
    lazy_table_patterns: ['^per_layer_token_embd\.', 'engram']
    cold_expert_fraction: 0.15  # on storage that pages well
    lazy_hot_fraction: 0.1
    default_ctx_size: 16384     # KV sizing when nothing reports -c
    default_parallel: 4
  llama_cpp:
    min_builds: {qwen4exp: 13141, qwen4_moe: 13141}
    fit_min_build: 13141
    build_cpu: {jobs: 4, base_ram_gib: 1, ram_per_job_gib: 1}    # ~5 GiB at 4 jobs
    build_cuda: {jobs: 4, base_ram_gib: 2, ram_per_job_gib: 3}   # ~14 GiB at 4 jobs
    never_build_on: ["qc*"]
    advisor_build_core_fraction: 0.5   # most an advisor host lends to a build
  endpoints:
    - host: qc00                # matches executor.host_id
      tier: cpu-overflow        # failover peers share a tier
      ram_available_gib: 31     # fallbacks while no fresh facts exist
      current_resident_gib: 6
      disk_free_gib: 84
      storage: ssd              # nvme | ssd | hdd | network | ram | unknown
      current_model: "qwen3.5:9b"
      advisor: none             # REQUIRED: none | member (in the advisor pool) | primary (the big advisor); unset refuses every lease
      # ctx_size, parallel (KV sizing when serve_args lack -c / --parallel)
      # gpu, vram_gib, vram_budget_gib, vram_reserve_gib, ram_budget_gib (a cap),
      # llama_cpp_build, pcie_gbps, memory_bandwidth_gbps, vram_bandwidth_gbps,
      # cpu_gflops, gpu_tflops, unique_tier, allow_unique_tier_swap
  executor:                     # host side (gail --role model-rotator)
    host_id: qc00
    mode: plan_only
    plan_url: http://gail.../v1/model-rotation/plan   # or plan_path
    gail_base_url: http://gail...                       # gate and status reports
    gail_token_env: GAIL_MODEL_ROTATION_TOKEN           # scopes: status, model_rotation
    models_dir: /srv/llm-models/gail
    mirror_dirs: [/srv/gail-training/model-rotation/mirror]
    llama_server_bin: /opt/llama.cpp/current/bin/llama-server
    llama_service: llama-cpp
    serve_args: [--host, 0.0.0.0, --port, "18080", -c, "16384", --threads, "32", --metrics]
    service_port: 18080
    canary_port: 18089
    quality_eval: true
    eval_max_tokens: 192
    incumbent_eval_max_age_seconds: 604800
    eval_request_timeout_seconds: 900   # per request, incumbent and candidate alike
    inconclusive_retry_base_seconds: 21600   # doubled per consecutive unanswered run
    inconclusive_retry_max_seconds: 604800
    in_place_min_answered_fraction: 0.5      # below: roll back, no failure
    run_lock_path: /run/gail-model-rotator.lock   # one run per host
    cleanup_stranded: true
    stranded_grace_seconds: 172800
    collect_facts: true
    report_to_gail: true
    nvidia_smi_bin: nvidia-smi
    # min_tokens_per_second is ignored: speed never fails a canary
```

`--metrics` in `serve_args` lets the executor read the unit's measured speeds.
Without it, the incumbent's eval provides them.

`gail --config <file> --model-rotation-dry-run` fetches the live catalog once
(reusing tensor classes from `catalog_cache_path` when it is readable) and
plans from any statuses in `status_dir`. It uses the vendor ranking at
`vendor_discovery.cache_path` when it is less than a day old, and fetches it
otherwise. It prints the catalog and plan as
JSON. It does not need `enabled` and publishes nothing.

## API and metrics

- `GET /v1/model-rotation` (scope `status`): catalog summary, plan, endpoint
  observations, host statuses, leases, and the vendor ranking with
  `vendors_error`.
- `GET /v1/model-rotation/plan` (scope `status`): the plan contract.
- `GET /v1/model-rotation/gate?host=H` (scope `status`): the gate decision.
- `POST /v1/model-rotation/status`: an executor's status. The token must
  list the `model_rotation` scope itself (not unscoped, not `*`) and have
  client id `model-rotator-<host>` for the reported host; shared tokens are
  refused. Gail also checks the schema and the host (it must be a configured
  endpoint), bounds the sizes, persists the report to `status_dir` and
  replans.
- `POST /v1/model-rotation/lease` and `DELETE /v1/model-rotation/lease?host=H`:
  take, renew or release the rotation lease (same token rules).

Prometheus series:

- `gail_model_rotation_enabled{mode}`
- `gail_model_rotation_catalog_ok`
- `gail_model_rotation_catalog_age_seconds`
- `gail_model_rotation_latest_info{family,model}`
- `gail_model_rotation_endpoint_desired_info{host,action,desired,quant}`
- `gail_model_rotation_endpoint_up_to_date{host}`
- `gail_model_rotation_endpoint_usable{host}`
- `gail_model_rotation_endpoint_routing_weight{host}`
- `gail_model_rotation_endpoint_blocked{host,by}`
- `gail_model_rotation_endpoint_action_items{host}`
- `gail_model_rotation_endpoint_served_generation{host}`
- `gail_model_rotation_endpoint_state_info{host,state}`

## Safety

- **Trading and advisors.** Rotation never edits trading gates, the advisor
  pool or the quorum (which equals the advisor count). Routing hints steer
  only the family aliases. The eval set's trading task checks that a new
  model still produces the advisor schema before it serves.
- **Quiet restarts.** Swaps happen only behind the shared service-hook lock,
  only when Gail reports the endpoint idle and covered by a healthy peer, and
  only under the rotation lease: one host per tier at a time, and never the
  big advisor's host with another advisor host, so the advisor pool keeps
  its quorum. No lease is granted while any endpoint's advisor role is
  unset, and a swap whose in-place check goes unanswered is rolled back.
- **No builds.** The executor never compiles anything. llama.cpp arrives as a
  prebuilt artefact.
- **Secrets and privacy.** Hub and ollama.com access is unauthenticated, and
  no token is sent to either. Their User-Agent names only the software and
  its version. The executor's Gail token comes from an environment variable
  and is never logged. Status reports carry no secrets.
- **Challengers are verified, not trusted.** A discovered family's GGUF
  comes only from trusted publishers and only with a sha256 for every file,
  and licences other than Apache-2.0 and MIT are flagged, never used.

## Evidence

`docs/model-rotation/evidence/plan-2026-12-10.json` is the 10 December
plan-only run with the conservative fit. At that time every estate llama.cpp
build was b11670 or older and predated Qwen4.

The 23 December header read (ggml-org revision `3491e7cd`) gave the tensor
classes above. The n1sdp figures are from its live Qwen4 unit (b13141).

The sm00 trial on 23 December ran on 2× E5-2620 v4 shared with other work,
with an RTX 3060 on a Gen3 x1 riser:

| Setting | Generation (tok/s) | Prompt (tok/s) |
|---|---|---|
| Default | 0.75–1.3 | not recorded |
| `CPUWeight=1000` | 6.3–8.7 | about 41 |

It was rolled back for speed. Under this policy it would have stayed on Qwen4
with a low routing weight, and prefill-heavy work would have gone elsewhere.
