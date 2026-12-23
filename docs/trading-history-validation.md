# Trading history, policy and execution validation

Gail consumes OctoBot's public venue candle API at
`GET /api/market/candles?exchange=binance&symbol=BTC%2FUSDT&time_frame=1h&limit=500`.
It is independent of the web dashboard's watched-pair cache. A valid response
identifies the exact venue, symbol and timeframe, declares seconds and
`candle_open` timestamp semantics, excludes unfinished candles and identifies
whether the account is simulated. Gail rejects simulated history for this live
bootstrap. A missing route alone permits the older dashboard history fallback;
a failed venue read remains an error.

Historical closes become observable at candle end, not at the opening timestamp.
Gail preserves array indices across invalid rows, accepts numeric seconds,
milliseconds and supported dashboard date strings, and excludes missing,
unordered, future or unfinished observations. It never fabricates timestamps.
The datalake independently rejects absent or future observation times.

Datalake schema 3 records `observation_time_contract` for newly validated
observations. Older append-only file records remain available for audit but are
excluded from replay and features. The optional PostgreSQL mirror adds a column
with legacy default zero, writes the current version explicitly and reads only
the current contract. The schema change requests a fresh canonical history
bootstrap. It does not alter exchange ledgers or promote a model. Price history
does not reconstruct historical spread, book depth or derivatives telemetry;
replay continues to use its documented conservative fallbacks.

Datalake schema 4 fixes what the `*_24h` fields of a row mean. Each is a
trailing-day aggregate: the change from the close 24h earlier, plus the volume,
high and low of the candles inside that day. Before schema 4, live dashboard
snapshots summed every candle OctoBot held for the pair, often 40 days of 1h
candles, so their "24h" change, volume and range were multi-week values.
Bootstrap rows held one candle's volume and range instead. Mixing the two
distorted the volume-ratio and drawdown features. A row whose history does not
reach back a full day reports no 24h statistics rather than a partial window.
Schema 3 rows are retained for audit and excluded in the same way as legacy
rows, and the change requests a fresh history bootstrap.

## Market coverage and comparable statistics

The 1 December 2026 discovery and pruning scorecards showed five input defects.
None of the fixes below changes a threshold, gate, horizon, cost assumption,
risk limit or the live/paper setting.

**Venue 24h statistics.** OctoBot's `/api/market/ticker` returns a mark price
only, and its dashboard graph has 24h statistics only for the pairs it watches.
Every other scored market had a null 24h change and volume, so its opportunity
score collapsed to 0.003-0.09. Gail now reads each venue's public bulk ticker
once per `trading.venue_ticker_refresh_seconds`, default 300 (Binance
`/api/v3/ticker/24hr?type=MINI`, about 1 MB, and Bitget
`/api/v2/spot/market/tickers`, about 1.2 MB; unauthenticated, read-only). The tickers fill only the 24h change, base and quote volume, high
and low that a snapshot is missing, in the evaluation cycle, discovery and
pruning. OctoBot's values are kept where present. A ticker older than 600 s, or
whose last price is more than 5 % from OctoBot's mark price (another market or
an old price), is rejected. Missing venue fields stay `null`. Bid, ask and
depth are never copied, because they drive the execution cost model.
`trading.venue_tickers_enabled: false` turns the source off; statistics then
stay missing as before. The decision, discovery and pruning logs carry a
`venue_statistics` summary (`filled`, `not_listed`, `stale`, `price_mismatch`,
`venue_unavailable`, `unsupported_venue`).

**Quote-currency volume.** `volume_24h` is base-asset volume: about 4,868 for
BTC and 85.5 billion for SHIB on 1 December. Every place that ranks, scores or
compares liquidity now uses `MarketSnapshot::quote_volume_24h()`: the venue's
or candles' exact quote volume, else base volume at the current price. That
covers market and composite scores, the market-evidence liquidity term, the
advisory row ranking and prompt (`quote_vol24h=`), the quant liquidity input and
native-replay symbol ranking. Dashboard and history candles now also record
their trailing-day quote volume (each candle's volume at its own close) in the
existing `microstructure.quote_volume_24h` field. The lake schema is unchanged:
the field already existed, older rows fall back to the price conversion, and
the `volume_24h` column keeps its base-unit meaning. Scorecards report
`quote_volume_24h` and `base_volume_24h` instead of the ambiguous `volume_24h`.
The ELM net-edge feature `log_volume_24h` always declared the unit `log_usd`
but held base volume; it now holds quote volume, and the feature schema moves to
`gail-quant-net-edge:v2` so v1 vectors are never mixed with v2 ones. The fuzzy
`volume_ratio` input is relative volume (1.0 = usual), so it no longer reads
absolute volume divided by a constant. It uses the row's relative volume when
present and is otherwise neutral, with the lake's short/long volume ratio
blended in as before.

**History window coverage.** XRP's `history_momentum_long_pct` of -35.4 % and
`history_drawdown_pct` of -38.3 % next to a +3.47 % day were not corrupt. The
bitget and binance series agree with each other and with the venue: XRP fell
from about 1.47 on 2 October to about 0.95 on 1 December. XRP was one of only
eight symbols in the build bootstrap (`market_datalake_bootstrap_symbol_limit`
is 8 in production), so it had 300 days of history. ADA, BTC and the rest had
only about 21 hours of live samples, and their "60-day" momentum and drawdown
were computed over those 21 hours. A windowed momentum, and the drawdown from
the long-window peak, are now reported only when the samples in the window
reach back over at least 90 % of it; otherwise they are `null`. Realised
volatility and the short/long volume ratio do not depend on the span and are
still reported. `MarketHistoricalFeatures.span_seconds` (scorecard
`history_span_hours`) shows how far back the history reaches. The same features
feed native replay, so replay frames before a window is covered no longer carry
that window's momentum either. Long-window features for a symbol appear once
its lake history spans 54 days, or after a bootstrap that includes it.

**Discovery universe.** Discovery scored OctoBot's rolling scan: a 20-symbol
window that walks each venue's listing alphabetically and is shared with the
evaluation cycle, so on 1 December the only newcomers were TMFB, TAO, THETA,
TOWNS, TNSR, THE and TLM. Every holding was also merged in, and dust holdings
below the buy floor were admitted for a possible top-up. Because they had lake
history and the newcomers had none, 13 of the 20 "non-portfolio" scorecards
were holdings. Discovery now ranks OctoBot's listed spot universe by venue
quote volume, keeps the most liquid pairs Gail does not hold (one venue per base
asset, at most `token_discovery_snapshot_limit`, never more than OctoBot's
20-snapshot cap) and fetches them from OctoBot as explicit targets. Stablecoin
bases, leveraged tokens (`*3L`, `*5S`, `*BULL`, `*BEAR`, `*DOWN`, and `*UP` when
its `*DOWN` twin is listed), derivatives and pairs without a fresh ticker are
excluded, and so are tokenized stocks and ETFs and implausible volumes (see
[Crypto-only universe](#crypto-only-universe-tokenized-stocks-and-etfs)). Unheld markets fill the scoring pool first; dust holdings remain
eligible for a top-up only in slots left over. When no supported venue returns
tickers, discovery falls back to the rolling scan. The log line reads
`Scored N discovery candidates (M not held, K dust top-ups)` and carries
`universe_source` (`venue_quote_volume` or `rolling_scan`).

**Adviser replies without a target.** The advisory schema allows
`"target_symbol": null` only for a hold. `gail-inhouse:latest` omitted the key
on 237 of its 310 holds in the six hours to 21:10 UTC on 1 December (`qwen3.5:9b` on
41 of 545). Each was a complete, valid hold, but it was counted as
`incomplete_json` and as an adviser failure, which halved round coverage and
raised the adaptive confidence threshold from 0.70 to 0.75. An omitted
`target_symbol` on a literal `"hold"` now means `null`. Buy and sell replies
must still include the key.

A partial bootstrap persists successful rows but remains failed/retryable until
every requested venue/symbol/timeframe has returned nonempty history. This
prevents one healthy venue from hiding another venue's missing data behind a
successful completion marker.
Bootstrap identity includes the compiled source revision even when the Cargo
version or deployment label is reused, so a repaired executable re-fetches data.
Native replay frames are timestamped when all contained observations are
available; grouping samples into an interval never backdates a later observation
to the interval's start.

`GET /v1/trading/status` requires the normal trading authorization and includes
`decision_policy`: declared and effective limits, override presence, open
position count, available slots, buy-capacity exhaustion, live permission,
paper requirements and the shared profitability predicate used during actual
execution. No credentials or individual holdings are included.
`live_execution_permission` is only the operator flag. With the auto gate on,
Gail trades live while it stays false, so `live_execution_effective` reports
the gate itself, computed as the execution path computes it:
- `effective` covers signal orders and re-entries, and
  `overlay_exits_effective` covers live overlay exits, which may skip the
  profitability gate;
- `paper_qualified`, `paper_revision_matches` and
  `paper_qualification_expires_at` show the paper evidence for the running
  decision fingerprint;
- `auto_live_ready`, `operator_permission` and `profitability_qualified` are
  the other inputs.

The live-trial loss watchdog reads this gate to tell Gail's own lost-track
fills from the owner's trades. Runtime overrides take precedence over
deployment YAML. Operators should review and
back up the complete overrides before selectively clearing a drifted field
through the administrator-only configuration API.

The 29 October audit found declared capacity 40 versus persisted capacity 4,
with 11 open positions; declared confidence 0.65 versus persisted 0.77; and
declared maximum notional 25 versus persisted 28.5. These are concrete policy
differences, not evidence that markets offered no opportunities. The latest
retained native validation selected cash and did not qualify. Fixing data or
policy does not make that result profitable or replace clean paper evidence.

## Crypto-only universe: tokenized stocks and ETFs

Gail is a crypto spot trader. On 2 December 2026 at 01:57 UTC the first
venue-ranked discovery review put six Bitget pairs at the top: RSOXL, RAMD,
RANT, RMU, RAVGO and RNVDA, all `/USDT`. They are Bitget's tokenized stocks
(RSOXL tracks a 3x leveraged semiconductor ETF). Bitget reported $5.7-21.8
billion of 24h quote volume for them, against about $0.26 billion for BTC/USDT.
Quant-shadow targets had also included Binance's tokenized ETF TQQQB and the
stablecoin pairs TUSD and RLUSD, because `evaluate_universe` had no stablecoin
filter. Until this change the only defence was a runtime `target_currencies`
allowlist of 61 crypto symbols.

**Identification.** OctoBot (ccxt) shows these pairs in the same upper-case
form as crypto, so neither the symbol nor the ticker can tell them apart. Each
venue's public listing metadata can:

| Venue | Source (public, unauthenticated) | Tokenized equity when | 2 Dec 2026 |
| --- | --- | --- | --- |
| Bitget | `GET https://api.bitget.com/api/v2/spot/public/symbols` | `areaSymbol` is `"yes"` and the case-preserved `baseCoin` has a lower-case prefix (`rNVDA`, `rSOXL`, pre-IPO `preSPCX`) | 3,093 of 3,657 pairs |
| Binance | `GET https://www.binance.com/bapi/asset/v2/public/asset-service/product/get-products` | the product's `tags` include `bStocks` (`NVDAB`, "NVIDIA (bStocks)") | 122 pairs |

Neither signal works alone. On Bitget, `areaSymbol: "yes"` also marks the
crypto coins PI and SOPH, the USDGO stablecoin and fiat pairs. On Binance,
`/api/v3/exchangeInfo` has no asset class: the 122 bStocks are exactly its
undocumented `TRD_GRP_261` permission group, and their `*B` suffix also ends
BNB, ARB and SHIB. On the day, no listed crypto base collided with a stock
base on either venue, and no crypto base matched the leveraged-token pattern.
FRAX is not a dollar stablecoin on Binance today (it is listed as "Frax
Finance", tagged `defi`, at $0.19), so it is not excluded. TUSD and RLUSD were already stablecoins
to `is_stablecoin`; the quant universe now applies that filter too.

**Never buy one.** One exclusion set covers the configured denylist, the
venue-identified tokenized stocks and ETFs, leveraged tokens, and every venue
whose metadata has not loaded since startup (fail closed). Gail refreshes it
hourly per venue and keeps the last good listing, so a failed refresh never
re-opens a venue. It applies at every step that can lead to a buy:

- Discovery ranking skips excluded pairs and pairs whose 24h quote volume
  exceeds `venue_max_quote_volume_btc_multiple` times the venue's BTC/USDT
  volume (BTC/USDC when there is no USDT pair). Candidate selection applies
  the exclusions again to rolling-scan rows and dust top-ups.
- The evaluation cycle removes excluded markets before the market regime,
  quant shadow (`evaluate_universe`), alpha sleeves, the advisory prompt and
  target selection. Past samples and markouts still resolve against every
  market.
- An adviser buy whose `target_symbol` names an excluded asset in any spelling
  (`RNVDA/USDT`, `rNVDA`, `RNVDAUSDT`) becomes a hold and is logged; it adds no
  buy pressure and cannot lock the decision market.
- `execute_if_warranted`, the only caller of OctoBot's buy order, refuses any
  buy of an excluded asset on the planned or rerouted venue, in paper and live
  mode, including operator overrides.

Sells are not affected. A held excluded asset leaves the evaluation universe,
but portfolio pruning and the regime overlay still review it and can sell it.
Venue tickers whose quote volume breaks the bound still fill a snapshot's 24h
change, high and low, but not its volumes, so the figure cannot inflate a
liquidity score. On 2 December no non-stablecoin pair on either venue exceeded
BTC/USDT's volume (ETH/USDT on Bitget was 0.81x; Binance's USDC/USDT was
1.28x), while 250 Bitget stock pairs reported more than 2x, up to 91x. The bound
alone would not stop Binance's bStocks, which report plausible volume (NVDAB
about 4 % of BTC), so the metadata is the primary control.

**Logs.** The decision log and discovery logs carry `excluded_markets` (counts
by reason: `denylisted`, `tokenized_equity`, `leveraged_token`,
`venue_metadata_unavailable`) and `asset_exclusions` (denylist size,
tokenized-equity count per loaded venue, unavailable venues). Discovery also
logs `universe_filter` (ranking exclusions and `implausible_volume`), and
`venue_statistics` gains `implausible_volume`. A blocked buy logs
`Buy of <symbol> on <venue> blocked: <reason>` under `execute`; a rejected
adviser target logs under `decision`; an unavailable venue logs under
`asset_exclusions` on every evaluation and review.

**Configuration.** `trading.venue_asset_metadata_endpoints` (default Binance
and Bitget as above) names the metadata sources. Removing a venue, or setting
its URL to `""`, trades it without metadata, protected only by the denylist and
the leveraged-token rule. `trading.excluded_base_assets` (default empty) adds
assets on every venue and quote; entries must be 1-32 letters or digits, and
anything else, such as a pair, is ignored with a warning.
`trading.venue_max_quote_volume_btc_multiple` (default 2, clamped 1-1,000, `0`
disables) sets the volume bound. Production renders none of these keys, so the
defaults apply. With them in force the runtime `target_currencies` allowlist is
no longer needed to keep stocks out.

## Verification

Run `cargo test --no-default-features --features ci-trading-tests,elm --lib`.
The suite includes candle contract/fallback failures, aligned parsing and time
causality, invalid-history quarantine, effective-policy counterfactuals and an
isolated execution replay. The replay calls the real decision and execution
code against a loopback mock HTTP venue, checks paper and profitability gates,
persists an acknowledged fixture order and proves that process-restart replay
does not submit it again. Its evidence lives only in a temporary directory.
It never calls production or qualifies production paper/model state.

The ignored test `postgres_observation_contract_migrates_and_filters_legacy_rows`
exercises real schema migration, idempotent initialization, upsert and filtered
reload against an isolated PostgreSQL database. It requires
`GAIL_TEST_POSTGRES_DSN`, refuses non-loopback hosts or a database other than
`gail_test_history`, and must never target the platform database. Invoke it
explicitly with `-- --ignored`; the ordinary suite requires no live database.

Production transport and data acceptance is maintained in SwarmHPC's
`swarmhpc/ansible/octobot_trading_api_validation_site.yml`. It validates
authentication, current evaluation heartbeats, enabled venue identities,
account read refreshes, tickers, actual closed candle history, order API method
availability, retained execution ledgers, bounded logs and backtest catalogs.
It submits no order. The report explicitly leaves trading effectiveness
unqualified; a healthy endpoint or a hold decision is not a successful trade.

The administrator `POST /v1/trading/backtest` uses the same configured native
replay scheduler as periodic maintenance. Its typed wakeup runs no live market
evaluation, discovery or pruning, and works while trading is paused. Empty or
default request fields preserve compatibility; OctoBot file/time overrides are
rejected in native mode. Deployments explicitly configured for OctoBot replay
retain their compatibility backend. `GET /v1/trading/backtest` exposes the
selected backend, queue/running state and compact native validation evidence.
Production acceptance can explicitly request a real-data native run after full
bootstrap, without changing risk thresholds or inventing profitable evidence.

After deployment, inspect data-bootstrap completion, native validation rejection
reasons and paper-intent progression. Real fills must have venue ledger evidence
and a Gail order identity. Do not reduce risk thresholds, manufacture successful
backtests or submit a real diagnostic order to make an acceptance report green.

Native research has a dedicated bounded worker and wall-clock interval, separate
from the evaluation/advisory queue. The first automatic replay is due after one
configured interval; administrators can request one immediately. One replay runs
at a time with at most one coalesced pending request. Trading pauses do not pause
research. Slow advisory rounds, discovery, pruning, initial OctoBot login and
catalog refresh cannot delay the native worker. Replay failures and panics clear
the running flag and permit retry. Shutdown closes its queue and prevents a
cancelled CPU result from being published. CPU work already started on the
blocking pool may finish without updating state. Fees, selection, promotion and
primary-quant pause rules are unchanged. Regression tests deliberately block
live work/startup and exercise coalescing, retries, periodic work and shutdown.

The restart UAT also found a PostgreSQL saturation failure: statements left
waiting by a removed Gail pod queued behind backup/schema locks, consumed the
100-client server limit and prevented a new Relay pod from starting. After
verifying the old address belonged to no current pod, operations cancelled only
its abandoned waiting statements. Active clients and the backup were preserved.
The shared Gail PostgreSQL connector now applies connection-local server
statement (25s), lock (3s) and idle-transaction (30s) deadlines, plus a bounded
10s connect. Caller-side future cancellation alone cannot stop a statement
already queued at PostgreSQL. These server deadlines prevent unbounded orphaned
waits without changing shared role/server policy. Existing file-first persistence
and retry/cooldown behavior remain in place. A real isolated-database regression
drops a caller behind an exclusive lock and verifies its server session exits
without operator cancellation before reconnecting successfully.
