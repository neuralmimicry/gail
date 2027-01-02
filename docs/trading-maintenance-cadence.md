# Trading evaluation cadence and maintenance reviews

Discovery and pruning previously awaited entire candidate batches inside the
primary evaluation loop. With twenty candidates, bounded parallelism and long
provider timeouts, a maintenance review could defer the next configured
three-minute evaluation for over an hour. Healthy HTTP handlers and independently
scheduled backtests did not establish a healthy decision cadence.

The bridge now keeps one independent read-only review in flight. Due work is
coalesced; the oldest due discovery/pruning review is selected next. Candidate
research retains its existing bounded parallelism and advisor deadlines. A
completed plan returns to the primary loop, which remains the single owner of
order execution and position-limit checks. The planner has no order executor.
Completion wakes that owner immediately between evaluations, independently of
the next timer tick: the live advisory TTL of 120 seconds is shorter than its
180-second evaluation interval. An in-progress primary evaluation still owns
the executor; any plan that becomes stale meanwhile is rejected by the existing
expiry checks.

A review with many candidates takes longer than advice stays valid, so its
choice is only a candidate. The second round below decides about it. Trend
overlay orders need no advice and go to execution as planned. An operator
override that arrives during a review belongs to the evaluation loop; a review
never takes it for its own choice.

## The second round before an advised order

What the advisors say first, in an evaluation or a review, only names a coin and
a side. Before anything is ordered, live or on paper, the same advisors are
asked a second time, and the order comes from that answer alone
(`src/trading/second_round.rs`).

**The second question** takes measurements only: the markets of the first
question with new prices, each market's own history, and the holdings. A review
asks about one coin, and so does its second round. The question has no news, no
Fear & Greed value, and nothing of the first answer. Names of venues, pairs and
coins are cut to the characters a name needs.

**The decision** needs an answer of every advisor of the quorum, and the same
side for the same coin. Holdings, prices and history are then read once more and
the same rules decide, sizes included. The advisory expiry counts from the end
of the second round. Right before the order the price is read again, as for
every order. If anything fails there is no order, and the reason is logged.

**A first round the advisor gates stop** takes the same way, and its record on
paper follows the second round. Every record therefore passed what an order has
to pass.

**Beside the loop.** The round does not hold up the evaluation loop, which
meanwhile places the orders of the trend overlay. Only the loop decides and
orders, one thing at a time. There is at most one second round. A due evaluation
goes first and the candidate lapses; a second candidate lapses at once. No
review that needs the advisors starts while a second round runs.

**Records.** The log category is `second_round`. `/metrics` has
`gail_trading_second_rounds_total{result}` and
`gail_trading_advised_trades_total{side,trend}`; the second one counts what the
trend rule says about each named coin. The last 500 named trades are kept with
both answers and with what became of the trade (`outcome`): the reason there was
no order, or what the execution did. Every complete second answer is kept, also
when a limit, the trend rule, a missing price or the next evaluation stopped the
order. If the advisors say the same and Gail's own rules make no order of it, the
result is `not_allowed`, not `other_answer`. What is kept and compared is the
advice about the named coin only: "other advice without news" means that the
advisors' own answer about that coin differs, whatever market the rules looked
at. `evidence.second_rounds` in `/v1/trading/status` shows how often the
advisors said the same without the news; an incomplete answer is not in that
number. Only named trades are asked
about twice, and prices and the model's own variation also differ between the
rounds, so that number is an upper limit for the effect of the news, not the
effect itself. In the request ledger, `advisory_round` is `first` or
`second_without_news`.

If the quant strategy leads, no advisor is asked. A review's choice is still
decided again on new data.

Pauses, pending overrides and changed model fingerprints discard completed
plans; the existing freshness, repricing, economics, paper, profitability and
durable execution-lease checks remain in force. Shutdown aborts the planner.

The `maintenance` log category records review start/completion and discarded or
failed plans. A selected plan or accepted paper intent is not a venue fill.
The active LLM policy still requires genuine qualification; a native quant
backtest does not demonstrate the LLM policy's historical performance. This
cadence repair does not lower financial thresholds, change the active strategy,
fabricate paper observations or declare trading restored.

Regression tests hold provider planning behind a semaphore and verify that
primary-loop polling remains immediate across repeated ticks, duplicate work
coalesces, one result is returned, and shutdown cancels planning before it can
publish. Run the complete existing libtorch-free trading gate with
`scripts/test-trading-ci-safe.sh`.
