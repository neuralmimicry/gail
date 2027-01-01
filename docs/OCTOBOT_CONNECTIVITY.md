# Gail <-> OctoBot Connectivity

This document defines how Gail uses OctoBot HTTP APIs/controllers for trading,
which fallback paths are used, and how to validate behavior in production.

## Goals

1. Keep trading execution reliable when individual OctoBot endpoints are
   unavailable, disabled, or shape-shifted across OctoBot versions.
2. Prefer explicit JSON API endpoints where possible.
3. Keep fallback logic deterministic and observable through Gail adaptive schema,
   logs, and tests.
4. Avoid duplicate side effects on mutating routes (order placement/cancel).

## Endpoint Coverage Matrix

### Health and metadata

- `GET /api/ping`: startup/session probe.
- `GET /api/version`: optional version enrichment for status endpoint.

### Portfolio and balances

- Primary: `GET /api/portfolio`
- Fallback: `GET /portfolio` (HTML table parse)
- Enrichment: `GET /api/historical_portfolio_value?currency=USDT`
- Refresh trigger: `POST /api/refresh_portfolio`

### Exchanges and symbol discovery

- Primary exchange identity: `GET /api/first_exchange_details`
- Config pairs: `GET /api/get_config_currency`
- Exchange symbol universe fallback:
  - `GET /api/get_all_symbols/<exchange>`
  - `GET /api/currency_list` (pair-like symbols only)
  - `GET /dashboard/first_symbol`
- Legacy fallback: `GET /api/exchanges`

### Market snapshots

- Preferred (current OctoBot controller paths):
  - `GET /dashboard/watched_symbol/<symbol>`
  - `GET /dashboard/currency_price_graph_update/<exchange_id>/<symbol>/<time_frame>/live?display_orders=false`
- Legacy fallback:
  - `GET /api/market/ticker?exchange=<exchange>&symbol=<symbol>`

### Orders and trades

- Open orders: `GET /api/orders`
- Trade history: `GET /api/trades`
- Order placement: `POST /api/orders?action=create_order`. One order is one
  request, whatever the answer. A sale names the `quantity`, worked out from
  the holding that was read right before it; OctoBot rounds it down to the
  venue's step. A purchase names the amount in USD.
- Order replies (NeuralMimicry OctoBot overlay). OctoBot must answer 4xx only
  while nothing was sent to the venue, or when the venue itself says that it
  did not take the order. Keep live execution off with an OctoBot version that
  does not.
  - 2xx with an order id: acknowledged. Gail books the order once. HTTP 202 with `status: "accepted_unconfirmed"` and
    `price: null` means the exchange accepted the order (the id is its
    exchange order id) but OctoBot could not fetch or register it (patch
    0052); the holding is reconciled from the portfolio.
  - 4xx with `reason: "below_exchange_minimum"` (HTTP 422, patch 0050): the
    order is below the venue's minimal order size and was not created. Gail
    releases the intent lease. The minimum it records is the larger of
    OctoBot's and Gail's venue order rules.
  - Other 4xx with a text, or no connection to OctoBot at all: refused, no
    order exists. Gail releases the lease, and only this coin waits for new
    holdings. The next evaluation plans the order anew. When the same order is
    refused three times in a row, one line in the log says so.
  - Everything else is unclear: 5xx, whatever its text says, a 2xx without an
    id, 3xx (Gail follows no redirect of an order or of a cancellation), a
    timeout, a lost or cut answer, and a 4xx without a text or with
    OctoBot's portfolio-negative error. Gail keeps the intent lease, sends
    nothing again, and every order on the venue waits until the holdings show
    what happened.
- Before any order is sent, Gail checks it against the venue's minimum
  order size from the venues' public APIs and `venue_min_order_cost_usd`
  (`src/trading/venue_order_rules.rs`). An order below it is not sent; it is
  treated like the 422 refusal above, with `checked_by: "gail"`.
- Order cancellation:
  - `POST /api/orders?action=cancel_order`

### Log feedback ingestion

- Preferred:
  - `GET /logs?format=json&limit=<n>`
  - `GET /logs`
- Legacy fallback:
  - `GET /api/logs?limit=<n>`

## Reliability Rules

### Adaptive endpoint degradation

Gail tracks endpoint failures and automatically de-prioritizes optional routes
that repeatedly fail (404/5xx/parse errors), then retries them later.
Fallback endpoints remain active to keep service continuity.

### Sell precheck with forced portfolio refresh

Before a sell is submitted:

1. Gail checks cached portfolio balance for the symbol base asset.
2. If balance is missing or non-positive, Gail calls
   `POST /api/refresh_portfolio`.
3. Gail immediately re-fetches portfolio via `get_portfolio()` fallback chain.
4. If balance is still missing/non-positive, sell is skipped with explicit
   log context.

This prevents stale portfolio state from causing avoidable skipped sells.

### Order submission safety

One order is one request. A second one, on another route or with a smaller
amount, could place a second order, because a venue may have taken an order
whose request ended in an error. An answer that does not say for certain
whether the order exists keeps every further order on the venue back until
the holdings have been read again. An order that looks like it in the list of
open orders is no proof.

An unclear sale costs time, so its size avoids the common cause, a sale larger
than the holding. The order names a quantity, which does not grow when the price
falls before it arrives. A sale of a whole holding is the free holding itself.
Only where the venue may take its fee from the same coin (BNB at Binance, BGB at
Bitget) the fee of the cost model is left (`src/trading/sale_size.rs`).

## Testing Coverage

Implemented in `src/trading/tests.rs`:

- exchange/symbol fallback behavior:
  - config symbols
  - `/api/get_all_symbols/<exchange>` fallback
  - `/api/currency_list` fallback
- portfolio fallback from missing `/api/portfolio` to `/portfolio` HTML parse
- refresh endpoint behavior:
  - success path
  - non-2xx error propagation
- orders (`one_order_tests.rs`, `advised_order_tests.rs`): every answer is one
  request and has one meaning; lost answers; the size of a sale
- sell precheck refresh flow:
  - missing cached balance
  - refresh + refetch updates state and restores sellability

## Operational Verification

### Validate endpoint health from Gail behavior

1. Check Gail logs for fallback and recovery messages.
2. Inspect Gail adaptive schema:
   - `GET /v1/trading/api-schema`
   - verify degraded endpoints and active numeric/semantic hints.
3. Confirm API issue registry:
   - `GET /v1/status/api-issues`

### Validate OctoBot bridge effectiveness

1. Ensure symbols populate in `GET /v1/trading/exchanges` and
   `GET /v1/trading/currencies`.
2. Ensure snapshots populate from dashboard routes even if legacy ticker route
   is absent.
3. Trigger a sell candidate with stale/empty portfolio cache and confirm Gail
   performs refresh+refetch before deciding to skip.

## Notes

- OctoBot deployments differ significantly by enabled modules and auth mode.
  The connectivity strategy is intentionally layered rather than bound to a
  single route set.
- HTML controller parsing (`/portfolio`, `/logs`) is fallback-only and used
  when JSON APIs are unavailable.
