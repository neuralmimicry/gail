# Trading effectiveness and execution safety

Gail is the sole trading decision authority. OctoBot is a market-data and order-execution venue; its autonomous `AIIndexTradingMode` must be disabled when Gail live execution is enabled. The SwarmHPC OctoBot site playbook enforces that ownership by activating `BlankTradingMode` while leaving the trader and external order API available.

The objective is positive fee-adjusted ROI, not order count. A timeout, stale signal, missing venue balance, or uneconomic recommendation therefore produces a documented hold rather than a speculative fallback.

## Decision and execution flow

1. Gail fetches market, portfolio, exchange, order, and research inputs concurrently.
2. Market rows are validated, de-duplicated, deterministically ranked, and reduced to `advisory_candidate_limit` rows.
3. Up to `max_parallel_advisors` providers race inside one `advisor_round_timeout_seconds` budget. Completed responses are retained; valid early quorum cancels stragglers. A deadline retains partial results and marks unfinished providers as failures.
4. Fuzzy and AI signals are blended. Lower provider coverage increases the confidence requirement.
5. Resolved fixed-horizon outcomes provide a bounded provider/symbol/regime calibration multiplier.
6. The multi-horizon economics gate estimates a conservative gross-edge lower bound and subtracts fees, live spread/depth impact and empirical fill slippage. An uncalibrated or uneconomic decision becomes a hold.
7. Immediately before submission Gail validates advisory and snapshot age, fetches the exact exchange/symbol price, and rejects excessive adverse drift, transaction-cost regression or an edge that became uneconomic.
8. Gail refreshes exchange-scoped balances. With `strict_exchange_selection: true`, OctoBot may execute only on the selected venue; it cannot silently try another exchange.
9. Gail persists an authority-tagged intent lease before invoking a mutating endpoint. A restart observes the lease and cannot repeat an ambiguous in-flight order.
10. A filled order creates a markout due at `markout_horizon_seconds`. The resolved directional return subtracts the same round-trip cost model and feeds later calibration.
11. A persistent quant controller records non-overlapping paired LLM/quant
    shadow markouts. It tunes bounded deterministic parameter arms and replaces
    the synchronous LLM only after the configured net-USDT, activity, downside,
    sample-count, and consecutive-confirmation guards all pass.
12. Pairs and carry sleeves are evaluated concurrently in shadow and retain
    two-leg net markouts. A recent LLM risk view may only veto or dampen quant.

## Core configuration

| Setting | Meaning | Production guidance |
|---|---|---|
| `advisor_timeout_seconds` | Per-provider request timeout | At least the round deadline |
| `advisor_round_timeout_seconds` | Maximum total advisor round duration | Below the point where market input loses relevance |
| `advisor_early_quorum` | Valid responses needed to return early | `1` for fastest-valid response; `2+` for stronger consensus |
| `market_snapshot_ttl_seconds` | Maximum source observation age, at most 900 | Match strategy horizon, not HTTP timeout. A higher value is cut to 900 with a warning at start-up |
| `advisory_ttl_seconds` | Maximum post-computation decision age | Keep short; execution repricing is immediate |
| `max_reprice_drift_bps` | Maximum adverse move before submit | Less than plausible expected net edge |
| `estimated_fee_bps` | One-way taker fee allowance | Highest applicable venue tier |
| `estimated_slippage_bps` | One-way price-impact allowance | Raise for thin symbols or larger orders |
| `minimum_net_edge_bps` | Profit margin after modelled costs | Positive in live trading |
| `execution_authority` | Stable owner written to durable leases | `gail` in this deployment |
| `markout_horizon_seconds` | Fixed outcome measurement horizon | Match intended holding horizon |
| `quant_shadow_horizon_seconds` | Paired LLM/quant comparison horizon | Keep non-overlapping and aligned with intended holding time |
| `quant_migration_min_samples` | Paired outcomes required for promotion | Require materially more evidence than parameter tuning |
| `quant_migration_min_outperformance_bps` | Required quant advantage after modelled costs | Positive and large enough to avoid noise-driven cutover |

The static pre-trade fallback is `2 × (estimated_fee_bps + estimated_slippage_bps)`. When market or fill telemetry is available, Gail uses the more conservative executable estimate. `expected_move_bps` remains the LLM-path gross move represented by a perfect signal at perfect confidence; quant uses its calibrated multi-horizon lower bound instead.

## The advisor risk gate

A round's average advisor risk used to stop any trade at 0.72 or more. The
number was picked by hand, and the score is not assumed to predict anything.
`trading.risk_gate` replaces the fixed limit with a gate that is fitted, and
refitted every `refit_interval_seconds`, from what markets did after each
advisory.

**Samples.** Each advised market becomes one sample per markout horizon: the
advisors' risk score, the market's volatility over the last day, the market
regime, and then the lowest, highest and final price. An outcome is adverse
when the price moves against the trade by at least the round-trip cost plus
`minimum_net_edge_bps`. Buys and sells are calibrated apart.

**Calibration.** The gate predicts the chance of an adverse move by
walk-forward logistic regression. It starts from the base rate and adds the
market's volatility, the advisors' score and the regime, in that order, and
keeps each only if it lowers the out-of-sample Brier score with a 95 % interval
that excludes zero. If nothing is kept, there is no model and the old rule
applies.

**Threshold.** With a model, the gate compares the percentile of the predicted
chance with a threshold. The threshold starts at 0.72, a labelled bootstrap. It
moves only when all of these hold:

- a threshold chosen on the earlier outcomes also separates the later ones in
  net return, with a 95 % interval above zero;
- the passed and the blocked group are each large enough to detect
  `minimum_net_edge_bps` with 80 % power;
- the step is no larger than the uncertainty of the choice (half the width of
  its 68 % bootstrap interval).

Outcomes of the gate's own decisions are used once there are enough of them;
until then every advised market counts. A later review that rejects a moved
threshold returns it to the bootstrap. Every change is logged with its evidence.

The gate judges the evaluation cycle's own decision and the second round before
every advised order (see `docs/trading-maintenance-cadence.md`). Overlay orders,
operator overrides, the maker grid and the BGB float are outside it. The checks
of the round itself (quorum, coverage, agreement) are unchanged.

**Gated shadows.** A decision the gate stops now takes the second round and runs
every read-only execution check, and is recorded on paper with its reason and
marked at its horizon. It never becomes an order. It counts towards paper qualification under the source
`gated_shadow`, since it proves the same path.

**Execution monitor.** Whether gated shadows do travel the same path is tested,
not assumed: the monitor compares decision age, price drift, cost and size with
those of ungated signals, and checks how often live orders fail after every
check paper mode makes. If either gives a reason, it recommends
`paper_qualification_require_ungated_intent`. It never changes the setting.

**Regime report.** Evaluations, advisories, paper intents and outcomes carry
regime tags: the Fear & Greed index, BTC volatility and BTC's distance from its
moving average. The report gives each tool's net return overall and per regime,
with intervals that count trades of the same four hours once. Holding costs
nothing, so a tool is useful only above 0 bps.

**Reversal arms.** `trading.reversal` follows twelve mean-reversion arms on
paper: buy after a fall of 2 or 3 standard deviations over 1 or 4 hours, and
hold for 1, 4 or 24 hours. They have no path to an order. The report marks an
arm `earned_live_trial` when it has enough independent trades and a lower
confidence bound above zero after correcting for all twelve.

`/v1/trading/status` shows `risk_gate` (method, threshold, features,
calibration, last review, changes) and `evidence` (regime, report).

## Settings changed at runtime

`POST /v1/trading/config`, the backtest auto-tuning and a venue's minimum order
can change settings while Gail runs. Such a change applies at once and does not
restart the paper qualification window. `/v1/trading/status` therefore shows,
beside the qualification, `runtime_setting_changes`: the overrides in force with
their time and source, those made since the window opened, and the settings
auto-tuning can change (`fuzzy_confidence_threshold`, `fuzzy_weight`,
`micro_trade_min_usd`, `micro_trade_max_usd` and the two ROI-feedback limits).
An override made before this record existed has no time or source.

## Outcome interpretation

Markouts measure whether a recommendation direction was effective at a fixed horizon. For buys, rising price is positive; for sells, falling price is positive. Round-trip modelled costs are subtracted from both. Calibration prefers enough exact symbol/provider/regime observations, falls back to symbol observations, and finally to global resolved observations. The multiplier is bounded to prevent a small sample from dominating risk controls.

No implementation can guarantee improved ROI. These controls improve the conditions for ROI by eliminating fee-negative trades, stale decisions, duplicate execution, exchange ambiguity, and misleading next-trade feedback. Production evaluation should compare resolved net markout mean, median, win rate, skipped-gate reasons, fill rate, and realised exchange P&L over the same market regime. Full component and rollout details are in [Quantitative trading architecture](quantitative-trading.md).

## QA and deployment

```bash
./scripts/test-trading-ci-safe.sh
cargo fmt --all --check
cargo check --locked --all-targets
cargo clippy --locked --all-targets
```

The script runs every test under `trading::`, including colocated economics and outcome tests. GitHub workflows build and test both amd64 and arm64. After those checks pass, deploy the pinned Gail image and authority configuration with:

```bash
cd <deployment-checkout>/ansible
ansible-playbook continuum_tenant_octobot_site.yml
ansible-playbook continuum_tenant_gail_site.yml
```

After rollout, verify that OctoBot has `AIIndexTradingMode=false`, Gail reports `execution_authority=gail`, advisor rounds complete inside their deadline, and new orders include an immediately persisted intent lease and a pending markout.
