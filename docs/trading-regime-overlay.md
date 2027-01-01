# Trading regime overlay

The regime overlay is a book-level trend filter. It moves each held coin
between the coin and USDT with one rule:

> Hold a coin only while its last completed daily close is above its own
> 50-day simple moving average. Otherwise hold USDT.

Gail evaluates the rule after each daily close and acts after that close, so
the position takes effect for the next day. It acts on the whole book, not on
single trades.

It is **off by default**. When it is enabled it starts in **paper** mode:
its own exits and re-entries are recorded as paper intents and never reach
OctoBot.

Code: `src/trading/quantitative/regime.rs` (rule, configuration, state and
order staging, all pure), `src/trading/venue_candles.rs` (public daily
candles) and `src/trading/regime_overlay.rs` (refresh task, planning,
execution bookkeeping, status and metrics).

## The rule

| Item | Behaviour |
|---|---|
| `close_above_sma` (default) | `on` when the newest completed close is strictly above the mean of the last `lookback_days` completed closes, that close included. Equal to the mean is `off`. |
| `tsmom` | `on` when the close divided by the close `lookback_days` bars earlier, minus 1, is strictly above 0. It needs `lookback_days + 1` bars. |
| Daily close | A Bitget `1day` bar closes at 16:00 UTC (midnight UTC+8). A Binance `1d` bar closes at 00:00 UTC. |
| Day in progress | Never used. Both venues return today's unfinished candle as the newest row, and Gail drops every bar whose close time is still in the future. |
| `unknown` | No action. This happens with fewer consecutive completed bars than the rule needs, a missing day in the series (the run restarts after a gap), a newest bar more than 30 h old (one day plus 6 h of publication slack), or a failed download. |
| Hysteresis | None. |
| `cadence: weekly` | Gail uses the bar that closes on a Monday (UTC), so the signal can change at most once a week. |

## Testing the rule

Test the rule on your own data before you enable it live, and keep these
conditions:

- Fix the rule and its parameters in advance. Do not search for the best ones.
- Use closes up to day t for the signal, and set the position for day t+1.
- Charge fees and slippage on the notional of every switch.
- Hold back the most recent period, report it, and never use it to choose
  anything.
- Compare with holding the same coins, on return and on drawdown.

## Risks and limitations

- **Whipsaw in V-shaped recoveries.** The rule sells into a sharp fall and
  buys back only after the close has recovered above a 50-day average. A fast
  V-shaped recovery is missed and costs two switches. Choppy markets cause
  repeated round trips, each paying fees and slippage twice.
- **Uneven months.** A trend filter aims to avoid large drawdowns, not to win
  every month. Several flat or slightly negative months in a row are possible,
  and are not a malfunction.
- **Survivorship bias.** A test on coins that still trade leaves out coins that
  were delisted or went to zero. Real results are likely to be worse than such
  a back-test.
- **Short holdouts.** A holdout of a few months covers one market regime. It is
  weak evidence for how the rule behaves in another.
- **No protection within a day.** The rule acts once a day, after the close.
  An intraday crash is fully absorbed until that close.
- **Correlated switches.** Crypto coins move together. If every holding is below
  its average when the overlay goes live, the first cycle sells the whole book.
  Exposure therefore moves in large steps.
- **Costs and venue differences.** Gail models fees and slippage per side
  (`estimated_fee_bps`, `estimated_slippage_bps`). Bitget and Binance daily
  closes are 8 hours apart, so a coin can be `on` on one venue and `off` on the
  other near the threshold. Gail uses the venue that holds the coin, falling
  back to the other.
- **Live re-entry needs the backtest gate.** The exemption covers exits only.
  While the backtest-profitability gate is closed, a live overlay sells `off`
  coins but records re-entries as paper intents. The book then drifts towards
  USDT until the gate opens or an operator acts.

## How it works in Gail

1. **Signals.** A background task refreshes the signals off the evaluation
   loop, so candle downloads never delay an evaluation. It wakes every 60 s and
   refreshes when `data_refresh_seconds` has passed or a holding worth at
   least the minimum order has never been evaluated. It downloads 60 or more
   completed daily bars for:
   - every non-stable holding worth at least `micro_trade_min_usd`;
   - BTC, always, as a reference;
   - every asset with an open exit record.

   Bars come from the venues' public candle APIs: Bitget v2
   `spot/market/candles` with `granularity=1day`, and Binance
   `api/v3/klines` with `interval=1d`. Gail uses the venue that holds the
   asset first, then the other one, with the base URLs in
   `venue_ticker_endpoints`. Requests are unauthenticated and limited by
   `venue_ticker_timeout_seconds`, with at most four in flight. Each series
   is cached and downloaded again only after the next daily bar has closed,
   or five minutes after a failure. A failed series is never served from the
   old cache. Signals, switch times and counters are persisted in
   `TradingState.regime_overlay`.
2. **Exits.** When a holding is `off`, its pre-exit sleeve size (value and
   quantity) is recorded. The pruning review then plans sells into USDT. It
   does not wait for a bearish composite score or an advisory round.
   - **Staging.** Each review places at most one order per asset, of at most
     `exit_order_max_usd`. An order is shortened when a full-size order would
     leave a remainder below the minimum order. Nothing below
     `micro_trade_min_usd` is planned, because that is dust.
   - **Scheduling.** A staged overlay order runs as a short overlay-only
     review on the next evaluation tick, alternating with any due discovery or
     signal-pruning review so neither can starve the other.
   - **Pricing.** Orders are sized and priced from fresh OctoBot snapshots.
   - **Retries.** If an order makes no progress, that coin waits 30 minutes
     before its next overlay order. No progress means the order could not be
     priced from a fresh snapshot, an execution gate skipped it, or a
     live-mode order was held back as a paper intent because a global live
     gate was closed. A closed gate therefore costs one log line per coin
     every half hour, not one per tick.
   - **Venue minimum.** Before OctoBot is called, Gail checks the order
     against the venue's minimum order size
     (`src/trading/venue_order_rules.rs`). It rounds the quantity down to the
     venue's step at the order price and holds the order when that quantity
     is zero, below the venue's minimum quantity, or costs less than the
     largest of the venue's published minimum cost, its minimum quantity at
     the price, and `trading.venue_min_order_cost_usd` (Bitget 10 USDT,
     a safety floor above the minimum it publishes). The
     held order never reaches OctoBot and is logged once, at info
     (`checked_by: "gail"`). OctoBot checks the minimum too (overlay patch
     0050) and refuses an order below it with HTTP 422 and
     `reason: "below_exchange_minimum"`, before sending it or after the venue
     refused it; the block then keeps the larger of OctoBot's minimum and
     Gail's. Either way Gail treats the refusal as definite: nothing was
     created, so it releases the intent lease and holds that coin's order of
     the same kind back. The held order is planned again once it is at the
     venue minimum (cost and quantity, when known) and at least 5 % larger
     than the refused one, or after the next regime switch. A repeat refusal
     never lowers the known minimum. The exit or re-entry record is not
     changed, so re-entry is still sized from the pre-exit sleeve minus the
     current holding. Any other OctoBot failure stays uncertain and keeps its
     lease.
   - **Advisory round.** Signal pruning skips coins the overlay is exiting.
     It does not skip an excluded coin, which the overlay is not exiting
     (see [Leaving coins alone](#leaving-coins-alone)).
3. **Buys of `off` coins are blocked everywhere**, excluded coins included.
   - `execute_if_warranted` refuses the buy. This covers primary evaluation,
     discovery and every other path.
   - Discovery leaves `off` coins out of its advisory round. Before it
     returns a buy plan, it checks the chosen candidate's daily bars.
   - Before executing a buy, the primary evaluation checks the daily bars of
     any coin the overlay does not yet track. Without this, Gail could buy a
     coin that is already `off` and sell it again at the next refresh.
   - An `unknown` coin is never blocked.
   - An operator override is not blocked. It is logged as a warning.
4. **Re-entry.** When an exited coin turns `on` again and
   `reentry: restore` is set, the overlay buys back up to the recorded
   pre-exit sleeve. Each order is capped by `micro_trade_max_usd` and by the
   free USDT, and all re-entry orders together never exceed the sleeve. The
   record is retired once the gap is below the minimum order.
   - In live mode the targets are sized pro rata to the cash. When the free
     USDT plus what the recorded coins are worth now is less than all open
     sleeves together, each coin re-buys that share of its sleeve
     (`reentry_scale` in the status). Every open exit record claims its
     share, `off` ones too, so the coin that turns back on first cannot
     spend the cash the other sleeves need. For example, with $400 of open
     sleeves and $200 of USDT, each coin re-buys half of its sleeve.
   - The share stays the same as stages fill, because bought value moves
     from cash to the coin. The record is retired on the full sleeve, so a
     sleeve restored only in part waits for cash.
   - Paper mode, and a missing portfolio snapshot, restore in full.
5. **Execution.** Overlay orders go through `execute_if_warranted`, where all
   of these checks still apply:
   - advisory and snapshot freshness;
   - repricing drift;
   - routing to the venue that holds the coin;
   - free balance, with a 99 % sell cap;
   - the minimum order;
   - paper qualification;
   - operator permission (`live_execution_enabled`, or the auto gate);
   - durable intent leases;
   - pair activation.

   Overlay orders skip only the per-trade net-edge checks, because they carry
   no per-trade edge estimate. An overlay order is dropped if its coin's
   signal changed after it was planned.
6. **Paper and live.**
   - In `mode: paper`, every overlay order stops at the paper stage, whatever
     the global live setting is. Gail keeps a simulated exit or re-entry
     quantity, so a paper exit runs to completion once and does not repeat
     every cycle.
   - An overlay paper intent that passed every read-only execution gate
     counts towards the build's paper qualification, unless
     `paper_intents_qualify: false` is set. See
     [Paper qualification](#paper-qualification).
   - Switching between modes discards the previous mode's record.
7. **Backtest-gate exemption.** In `mode: live`, an overlay **exit** skips the
   backtest-profitability gate, unless `live_exits_exempt_from_backtest_gate:
   false` is set.

   The gate exists to stop a strategy that has not proved profitable from
   *opening* positions. An overlay exit can only sell an existing holding into
   USDT. It cannot buy, add exposure or change the asset mix beyond what is
   already held, so the worst it can do is miss an upside. Keeping exits behind
   a gate that measures the signal strategy would leave the book fully exposed
   in a downtrend because of an unrelated strategy's back-test.

   Re-entries, signal buys and signal sells still need the gate. Every other
   live gate still applies to exits, as listed in step 5. Each exempt exit
   logs `Live overlay exit proceeding under the backtest-gate exemption`.
8. **Ledger.** Overlay orders are marked in four places:
   - the decision (`regime_overlay` on `TradeDecision`);
   - the logs (category `regime_overlay`);
   - the trade ledger (`regime_overlay: exit | reentry` on each
     `trade_history` record, returned by `/v1/trading/history`);
   - the rationale, which starts with `Regime overlay exit` or
     `Regime overlay reentry`.

   Overlay orders are kept out of the markout ledger, so provider, symbol and
   ROI calibration describe the per-trade signals only.

## Leaving coins alone

`excluded_assets` names coins the overlay must not trade, such as a coin the
operator bought by hand. Without an exclusion, the overlay picks up a new `off`
holding at once and queues it for exit, which undoes the operator's decision.

For an excluded coin:

- no exit and no re-entry order is planned, in either mode;
- an overlay order already planned for it is dropped at execution
  (`overlay exit of ABC dropped: ABC is excluded from the regime overlay`).
  It never reaches OctoBot and never counts as a paper intent for paper
  qualification;
- an exit record it had is dropped at the next review or refresh, with a log
  line (`ABC: excluded from the overlay; dropped its exit record …`);
- its signal is still evaluated and shown;
- `/v1/trading/status` shows it with `state: excluded`, its regime in
  `signal`, `excluded: true` and `excluded_reason`, and no `pending` order.

If the exclusion is lifted, the overlay starts afresh from the holding at that
time: an `off` holding gets a new pre-exit record and is exited, an `on`
holding is left as it is, and nothing is bought back towards an old sleeve.

What it does not change:

- Gail's own buys of an `off` coin stay blocked whether or not it is excluded,
  and discovery still leaves it out. An operator override is still not
  blocked.
- **Signal pruning can still sell an excluded holding.** With
  `portfolio_pruning_enabled`, the advisory pruning review treats an excluded
  coin as it treats any holding when the overlay is off: it may sell it on a
  bearish composite score through the normal gates. Pruning skips only coins
  whose exit the overlay owns. The exclusion keeps a coin away from the
  overlay, not away from Gail.
- Limits, order sizes, gates, `mode` and the other coins are unchanged. With
  the list empty (the default) the overlay behaves exactly as before.

**Codes.** Base-asset codes such as `ABC`, in any case: 1-32 letters or
digits, at most 64 of them. A pair such as `ABC/USDT` is not a code. In the
configuration, an invalid entry is ignored and reported in `config_errors`,
and the overlay falls back to `mode: paper`, so a mistyped exclusion can never
let it sell that coin live. Blank entries are skipped.

**In the configuration** (restart needed):

```yaml
trading:
  quantitative:
    regime_overlay:
      excluded_assets: [ABC]
```

The configured list is part of the trading configuration, so changing it opens
a fresh paper-qualification window, like any other overlay setting.

**At runtime** (no restart): `POST /v1/trading/config` with
`regime_overlay_excluded_assets`, using a token that may change trading
settings (`trading` scope and, when `admin_client_ids` is set, an admin client).

- While it is set, it replaces the configured list. `[]` excludes nothing;
  `null` or leaving it out uses the configured list.
- The request is refused with HTTP 400, and nothing changes, if an entry is
  empty or not a code as above, or there are more than 64 entries. Accepted
  codes are stored upper-case and de-duplicated, persisted with the other
  overrides in the state file, and logged (category `regime_overlay`).
- `POST /v1/trading/config` replaces the **whole** override set, as it always
  has. Send back the current `overrides` from `GET /v1/trading/config` with
  this field added; otherwise the other overrides, such as a micro-trade
  minimum raised to the exchange minimum, are cleared.
- Runtime overrides are not part of the paper-qualification fingerprint, so
  this does not reset qualification.
- A backtest auto-tuning trial that is reverted restores the previous tuning
  profile but keeps the current exclusion list.

```bash
# TOKEN: a trading-admin bearer token; GAIL: the Gail base URL.
curl -fsS -H "Authorization: Bearer $TOKEN" "$GAIL/v1/trading/config" \
  | jq '(.overrides // {}) | .regime_overlay_excluded_assets = ["ABC"]' > overrides.json
curl -fsS -X POST -H "Authorization: Bearer $TOKEN" \
  -H 'Content-Type: application/json' --data @overrides.json \
  "$GAIL/v1/trading/config"
```

## Paper qualification

Live orders, from the overlay or from signals, need a paper-qualified build.
The current build fingerprint needs `paper_qualification_min_evaluations`
(100) evaluations and `paper_qualification_min_validated_intents` (5) distinct
validated paper intents. The fingerprint covers the build revision, the
decision-affecting model fingerprint and the trading configuration.

The window opens at the first evaluation a new fingerprint completes. That
evaluation is the start of the count, and each later one adds to it, whether or
not it produces a paper intent. A cycle that stops early, for example for lack
of fresh market data, is not a completed evaluation. The counts are kept across
restarts of the same build, and nothing carries over to another fingerprint,
including a return to an earlier build. If another build wrote the trading
state in between, for example during a rollback, the window starts again even
for the same fingerprint.

Evaluations alone never qualify a build. Qualification is granted when a paper
intent is observed and both counts are met, and it lasts
`paper_qualification_validity_seconds` (7 days). The first evaluation completed
after it expires opens an empty window that needs both counts again in full.

While a build is qualified, its real orders leave no paper intents, so the next
window cannot be filled ahead of time. Gail logs one warning before the end and
one when the qualification has ended, if real orders are switched on. The first
comes as early as a new qualification may take once a signal is there:

- the longest time the required evaluations took, among the evaluations of the
  last validity period, whichever build ran them; plus
- the time the current window needed from its first validated paper intent to
  the last one required.

The live execution status shows that time as `paper_requalification_seconds`
and sets `paper_qualification_ends_soon`.

With `paper_intents_qualify: true` (the default), an overlay order recorded as
a paper intent counts towards that window:

- in `mode: paper`, every overlay order that passes the gates;
- in `mode: live`, every overlay order that a closed live gate held back as a
  paper intent. Before qualification that gate is usually paper qualification
  itself.

**Why.** Paper qualification verifies that this build's decision and execution
pipeline reaches a valid order end to end. Overlay orders go through the same
`execute_if_warranted` gates as signal orders. Without them, a build whose
signal path holds on every evaluation never records a paper intent. Its window
opens and its evaluations count, but the distinct intents never arrive, so live
permission can never be granted, not even for overlay exits.

**Gates before the paper stage.**

| Check | Signal intent | Overlay intent |
|---|---|---|
| Overlay execution check: no buy of an `off` coin, and an overlay order whose signal changed is dropped | yes | yes |
| Plan age within `advisory_ttl_seconds` | yes | yes |
| Source snapshot age within `market_snapshot_ttl_seconds` | yes | yes |
| Net edge before repricing | yes | **no** |
| Buy rerouting and asset exclusions (buys only) | yes | yes (re-entries) |
| Free balance, venue rerouting, 99 % sell cap | yes | yes |
| Minimum order, Gail's and the venue's | yes | yes |
| Fresh repricing snapshot, its age, a reference price, adverse drift within `max_reprice_drift_bps` | yes | yes |
| Net edge after repricing | yes | **no** |
| Duplicate key | `BUY\|pair` or `SELL\|venue\|pair` | `regime_<kind>\|venue\|pair\|stage` |

Durable intent leases, pair activation and the order itself come after the
paper stage, for both kinds of intent, so no paper intent reaches them. The
net-edge checks are the only difference. Overlay orders skip them when live as
well, because the overlay has no per-trade edge estimate. The paper evidence
therefore covers exactly the gates that an overlay order faces live.

**What counts.**

- Only an order that passed every check above with a positive reference price.
  An order that fails a gate, or that the review could not price from a fresh
  snapshot, never counts.
- Each staged order counts once. The key is
  `regime_<exit|reentry>|<venue>|<pair>|<stage>`, using the venue after
  routing. A repeat of the same key within `execution_lease_seconds` (180 s by
  default) is a duplicate and is added to `paper_duplicate_intents_rejected`
  instead. As with signal intents, a key counts again after its lease has
  expired. A duplicate still updates the evaluation count, so a window that
  has reached its evaluations is recognised at the next observation.
- An order below the venue's own minimum size never counts: the venue would
  refuse it. The overlay still records it, with `below_venue_minimum`.
- Exits and re-entries both count.
- The evidence is shared with signal intents, and with decisions that the
  advisor gate stopped ([gated shadows](trading-effectiveness.md#the-advisor-risk-gate)),
  for the same fingerprint. `paper_qualification_require_ungated_intent: true`
  also demands one signal intent that no gate stopped.
  Changing any overlay setting, `mode` included, opens a fresh window.

**What does not change.** Operator permission
(`live_execution_enabled`), the auto gate, the backtest-profitability gate
with its exits-only exemption, and `mode` all work as before. Every live
order, from the overlay or from a signal, still passes its own gates when it
executes.

Qualification belongs to the build, not to the path. Once overlay evidence has
qualified a build, a signal order on that build can also go live through the
auto gate if it passes its own gates, including the net-edge checks and the
backtest gate where that is enabled. Set `paper_intents_qualify: false` to
count signal intents only, as before.

**Observing it.**

- Each counted overlay intent logs `Paper intent passed every read-only
  execution gate` (category `paper`, `source: regime_overlay`). A duplicate
  logs `Duplicate paper intent rejected`.
- The overlay's own `Regime overlay … recorded as a paper intent` line carries
  a `paper_qualification` object with `counted`, `intent_key` and the window
  counts.
- `/v1/trading/status` shows `paper_build_revision`, `paper_validated_intents`,
  `paper_observed_evaluations`, `paper_qualified_at` and
  `regime_overlay.paper_intents_qualify`.

**How long it takes.**

- **`mode: paper`.** A paper exit runs to completion once and is not
  repeated. A paper-mode overlay therefore adds no new evidence until a coin
  switches, a new holding turns `off`, or an exited coin is re-entered.
- **`mode: live`.** Until the build qualifies, each overlay order is held back
  as a paper intent and its asset retries every 30 minutes. The window needs
  `paper_qualification_min_evaluations` evaluations after the build's first,
  one every `evaluation_interval_seconds`: with 100 evaluations and an interval
  of 900 s, about 25 hours from the deployment. The first intent or retry after
  that qualifies the build if enough distinct intents were seen, and the
  remaining orders of that review go live through the auto gate.
- **A build that holds for longer than that.** The evaluations are already
  there, so the distinct intents decide: with a minimum of 5, the first four
  only count, the fifth qualifies the build and is itself still a paper intent,
  and later orders go live through the auto gate.

## Configuration

`trading.quantitative.regime_overlay`:

| Key | Default | Validation |
|---|---|---|
| `enabled` | `false` | An unknown `rule` or `cadence` turns it off and reports the error. |
| `rule` | `close_above_sma` | `close_above_sma` or `tsmom`. |
| `lookback_days` | `50` | Clamped to 2-365. |
| `cadence` | `daily` | `daily` or `weekly`. |
| `mode` | `paper` | `paper` or `live`. An unknown value becomes `paper`. |
| `exit_order_max_usd` | `60` | Clamped to 1-10,000; non-finite becomes 60; raised to the minimum order if smaller. |
| `reentry` | `restore` | `restore` or `off`. An unknown value becomes `off`. |
| `data_refresh_seconds` | `900` | Clamped to 60-21,600. |
| `live_exits_exempt_from_backtest_gate` | unset | Unset means `true` in live mode. It never applies in paper mode. |
| `paper_intents_qualify` | `true` | Overlay paper intents that passed every read-only execution gate count towards paper qualification. See [Paper qualification](#paper-qualification). |
| `excluded_assets` | `[]` | Coins the overlay leaves alone. Base-asset codes, any case, 1-32 letters or digits, at most 64. An invalid entry is ignored and reported, and the mode becomes `paper`. The runtime override `regime_overlay_excluded_assets` replaces the list while set. See [Leaving coins alone](#leaving-coins-alone). |

`config_errors` is reported in status and cannot be set. Order limits come from
the effective `micro_trade_min_usd` and `micro_trade_max_usd`, including any
runtime overrides. Venue base URLs come from `trading.venue_ticker_endpoints`.

### Enable in paper mode first

```yaml
trading:
  quantitative:
    regime_overlay:
      enabled: true
      mode: paper
```

### Then live

```yaml
trading:
  quantitative:
    regime_overlay:
      enabled: true
      mode: live
      exit_order_max_usd: 60
      reentry: restore
      # live_exits_exempt_from_backtest_gate: true   # the default in live mode
```

`mode: live` does not grant live trading by itself. Overlay orders still need:

- `trading.live_execution_enabled`, or `live_execution_auto_gate_enabled`;
- a paper-qualified current build. Qualification restarts with every new
  build and needs `paper_qualification_min_evaluations` cycles. Overlay orders
  held back as paper intents count towards it, so the overlay can qualify a
  build on its own (see [Paper qualification](#paper-qualification)).

In production the Gail configuration is generated by swarmhpc
(`continuum_tenant_gail` role), which does not currently emit a
`quantitative` section. Enabling the overlay needs a
`quantitative: {regime_overlay: {...}}` entry in that payload. The other
quantitative settings keep their defaults when they are omitted.

## Observing it

- **`/v1/trading/status` → `regime_overlay`.** This shows the effective
  configuration (including `live_exits_exempt_from_backtest_gate`, the
  minimum order and the re-entry cap), `config_errors`, `last_refresh_at` and
  `last_refresh_error`. It also shows these totals:
  - `switches_total`;
  - `exit_orders_total`;
  - `reentry_orders_total`;
  - `paper_intents_total`;
  - `pending_exit_usd`;
  - `pending_reentry_usd`;
  - `reentry_cash_usd` (the free USDT re-entries can spend) and
    `reentry_scale` (the share of each sleeve live re-entries restore);
  - `pending_orders`;
  - `venue_minimum_rejections_total`;
  - `venue_minimum_held_orders` and `venue_minimum_held_usd`: orders held
    back below the venue minimum, which the pending totals leave out;
  - `excluded_assets` (the list in force), `excluded_assets_source`
    (`config` or `runtime_override`) and `excluded_holdings_usd`, which the
    pending totals leave out.

  An `assets` list gives each asset's state (`on`, `off`, `unknown`, or
  `excluded` for a coin the overlay leaves alone) with:
  - `signal` (`on`, `off` or `unknown`, excluded or not), `excluded` and,
    for an excluded coin, `excluded_reason`;
  - whether it is held, and the value and exchange of the holding;
  - the close (`price`), `sma` or `trailing_return`, and
    `signal_bar_close_at`;
  - the data venue and any download error;
  - `last_switch_at`;
  - the exit record (pre-exit sleeve, exited and re-entered amounts);
  - `venue_minimum` and `venue_minimum_held_usd` while an order is held back
    below the venue minimum;
  - the next pending order.
- **Logs** (category `regime_overlay`; also `tracing` at info):
  - `REGIME_OBSERVED <asset> unknown -> on|off` for a first observation;
  - `REGIME_SWITCH <asset> on -> off` (or the reverse) for every switch;
  - `REGIME_OVERLAY_EXIT` and `REGIME_OVERLAY_REENTRY` for each booked
    order, live or paper;
  - `REGIME_OVERLAY_BELOW_VENUE_MINIMUM` when the venue minimum refuses an
    overlay order, with the minimum and what lifts the hold: a warning when
    OctoBot or the venue refused it, info when Gail held it before OctoBot;
  - `Regime overlay planned N staged order(s)`;
  - skipped trades, with the reason;
  - creation and retirement of exit records.
- **Metrics** (`/metrics`):
  - `gail_trading_regime_overlay_enabled{mode}`;
  - `gail_trading_regime_overlay_asset_state{asset}`, where 1 is on, 0 is off
    and −1 is unknown;
  - `gail_trading_regime_overlay_pending_usd{kind}`;
  - `gail_trading_regime_overlay_venue_minimum_held_usd{kind}`;
  - `gail_trading_regime_overlay_venue_minimum_rejections_total`;
  - `gail_trading_regime_overlay_switches_total`;
  - `gail_trading_regime_overlay_exit_orders_total`;
  - `gail_trading_regime_overlay_reentry_orders_total`;
  - `gail_trading_regime_overlay_paper_intents_total`;
  - `gail_trading_regime_overlay_last_refresh_timestamp_seconds`;
  - `gail_trading_regime_overlay_excluded_assets`, the number of excluded
    coins. `asset_state` still shows an excluded coin's signal.

  Suggested alerts:
  - the refresh timestamp falls more than three `data_refresh_seconds`
    behind while the overlay is enabled;
  - `pending_usd{kind="exit"}` stays above zero for several hours in live
    mode, which means exits are being skipped (check the `execute` and
    `regime_overlay` logs).

## Rollback

- **Stop new overlay orders.** Set `enabled: false`, or set `mode: paper` to
  keep observing without orders, and restart Gail. Once the overlay is
  disabled, any planned overlay order still in flight is dropped at
  execution, and the buy block lifts.
- **Persisted state.** `TradingState.regime_overlay` stays on disk and is
  inert while the overlay is disabled. If the overlay is enabled again, the
  recorded exit sleeves are used for re-entry. To start clean, delete the
  `regime_overlay` key from the state file while Gail is stopped.
- **Trades already placed.** These are ordinary spot fills in the trade
  history. Rolling back does not undo them, and the next decisions see the
  resulting USDT balance.
- **Code rollback.** Older builds ignore the `regime_overlay` keys in the
  configuration and the state file. Builds before `excluded_assets` also
  ignore it and the `regime_overlay_excluded_assets` override, so after such
  a rollback the overlay manages, and may exit, excluded coins again.
  An older build also drops every state field it does not know when it saves,
  such as the advisor risk gate's samples. Copy the state file first if you
  want to keep them.
