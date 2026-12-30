//! Builder inputs: advisory ledger rows, lake rows and realised fills.
//!
//! The production Job reads Gail's PostgreSQL ledger and lake inside one
//! `READ ONLY` transaction. For a reproducible rebuild the same rows can be
//! read from files in the shapes Gail itself writes (ledger JSONL, lake JSONL,
//! the trading state JSON). Every input is hashed for the manifest's lineage
//! in a canonical order, so equal inputs give equal hashes whatever their
//! source.

use std::path::Path;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::trading::{datalake::MarketSample, octobot::MarketMicrostructure, state::ExecutedTrade};

/// One trading advisory from the interaction ledger.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct LedgerAdvisory {
    pub request_id: String,
    pub created_ts: f64,
    pub request_category: Option<String>,
    pub provider_resolved: Option<String>,
    pub model_resolved: Option<String>,
    pub status: String,
    pub system_prompt: Option<String>,
    pub prompt_text: String,
    pub response_text: Option<String>,
    pub message_roles: Vec<String>,
    /// From `raw.choices[0].finish_reason` when the source carries `raw`.
    pub finish_reason: Option<String>,
    pub raw: Option<Value>,
    pub metadata: Option<Value>,
}

impl LedgerAdvisory {
    pub fn finish_reason(&self) -> Option<String> {
        self.finish_reason.clone().or_else(|| {
            self.raw
                .as_ref()?
                .pointer("/choices/0/finish_reason")?
                .as_str()
                .map(str::to_string)
        })
    }

    pub fn metadata_str(&self, key: &str) -> Option<String> {
        self.metadata
            .as_ref()?
            .get(key)?
            .as_str()
            .map(str::to_string)
    }
}

/// Everything one build reads.
#[derive(Clone, Debug, Default)]
pub struct Inputs {
    pub ledger: Vec<LedgerAdvisory>,
    pub lake: Vec<MarketSample>,
    pub fills: Vec<ExecutedTrade>,
    pub sources: InputSources,
}

/// Where the inputs came from, for the manifest.
#[derive(Clone, Debug, Default, Serialize)]
pub struct InputSources {
    pub ledger: String,
    pub lake: String,
    pub fills: String,
}

/// Lineage hashes of the inputs (canonical order, source independent).
#[derive(Clone, Debug, Serialize)]
pub struct InputLineage {
    pub ledger_rows: usize,
    pub ledger_first_ts: Option<f64>,
    pub ledger_last_ts: Option<f64>,
    pub ledger_sha256: String,
    pub lake_rows: usize,
    pub lake_first_ts: Option<f64>,
    pub lake_last_ts: Option<f64>,
    pub lake_sha256: String,
    pub fills_rows: usize,
    pub fills_sha256: String,
    pub sources: InputSources,
}

fn hash_text(value: &str) -> String {
    hex::encode(Sha256::digest(value.as_bytes()))
}

impl Inputs {
    /// Sort every input into canonical order (in place) and hash it.
    pub fn canonicalise(&mut self) -> InputLineage {
        self.ledger.sort_by(|left, right| {
            left.created_ts
                .total_cmp(&right.created_ts)
                .then_with(|| left.request_id.cmp(&right.request_id))
        });
        self.ledger
            .dedup_by(|left, right| left.request_id == right.request_id);
        self.lake.sort_by(|left, right| {
            (left.exchange.as_str(), left.symbol.as_str())
                .cmp(&(right.exchange.as_str(), right.symbol.as_str()))
                .then_with(|| left.captured_ts.total_cmp(&right.captured_ts))
                .then_with(|| left.captured_bucket.cmp(&right.captured_bucket))
        });
        self.fills.sort_by(|left, right| {
            left.ts
                .total_cmp(&right.ts)
                .then_with(|| left.exchange.cmp(&right.exchange))
                .then_with(|| left.symbol.cmp(&right.symbol))
        });
        let mut ledger = Sha256::new();
        for row in &self.ledger {
            ledger.update(
                format!(
                    "{}\u{1f}{:.6}\u{1f}{}\u{1f}{}\u{1f}{}\u{1f}{}\u{1e}",
                    row.request_id,
                    row.created_ts,
                    row.status,
                    row.model_resolved.as_deref().unwrap_or_default(),
                    hash_text(&row.prompt_text),
                    hash_text(row.response_text.as_deref().unwrap_or_default()),
                )
                .as_bytes(),
            );
        }
        let mut lake = Sha256::new();
        for row in &self.lake {
            lake.update(serde_json::to_string(row).unwrap_or_default().as_bytes());
            lake.update(b"\n");
        }
        let mut fills = Sha256::new();
        for row in &self.fills {
            fills.update(
                format!(
                    "{:.6}|{}|{}|{}|{:?}|{:.8}\n",
                    row.ts, row.exchange, row.symbol, row.action, row.price, row.amount_usd
                )
                .as_bytes(),
            );
        }
        InputLineage {
            ledger_rows: self.ledger.len(),
            ledger_first_ts: self.ledger.first().map(|row| row.created_ts),
            ledger_last_ts: self.ledger.last().map(|row| row.created_ts),
            ledger_sha256: hex::encode(ledger.finalize()),
            lake_rows: self.lake.len(),
            lake_first_ts: self
                .lake
                .iter()
                .map(|row| row.captured_ts)
                .min_by(f64::total_cmp),
            lake_last_ts: self
                .lake
                .iter()
                .map(|row| row.captured_ts)
                .max_by(f64::total_cmp),
            lake_sha256: hex::encode(lake.finalize()),
            fills_rows: self.fills.len(),
            fills_sha256: hex::encode(fills.finalize()),
            sources: self.sources.clone(),
        }
    }
}

/// Ledger rows from a JSONL file (Gail's ledger file or an export with the
/// ledger table's column names). Only trading advisories in
/// `[since, until]` are kept.
pub fn read_ledger_jsonl(
    path: &Path,
    since: f64,
    until: f64,
) -> Result<Vec<LedgerAdvisory>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read ledger file {}: {error}", path.display()))?;
    let mut rows = Vec::new();
    for line in text.lines() {
        if !line.contains("trading_advisory") {
            continue;
        }
        let Ok(row) = serde_json::from_str::<LedgerAdvisory>(line) else {
            continue;
        };
        if row.request_category.as_deref() == Some("trading_advisory")
            && row.created_ts >= since
            && row.created_ts <= until
        {
            rows.push(row);
        }
    }
    Ok(rows)
}

/// Lake rows (MarketSample JSON per line) captured in `[since, until]`.
pub fn read_lake_jsonl(path: &Path, since: f64, until: f64) -> Result<Vec<MarketSample>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read lake file {}: {error}", path.display()))?;
    Ok(text
        .lines()
        .filter_map(|line| serde_json::from_str::<MarketSample>(line).ok())
        .filter(|row| row.captured_ts >= since && row.captured_ts <= until)
        .collect())
}

/// Realised fills from a trading state JSON (`recent_trades`).
pub fn read_fills_state(path: &Path, until: f64) -> Result<Vec<ExecutedTrade>, String> {
    let text = std::fs::read_to_string(path)
        .map_err(|error| format!("cannot read trading state {}: {error}", path.display()))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|error| format!("invalid trading state {}: {error}", path.display()))?;
    let trades = value
        .get("recent_trades")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    Ok(trades
        .into_iter()
        .filter_map(|trade| serde_json::from_value::<ExecutedTrade>(trade).ok())
        .filter(|trade| trade.ts <= until)
        .collect())
}

/// Ledger and lake rows from PostgreSQL, in one read-only transaction.
pub async fn read_postgres(
    dsn: &str,
    ledger_since: f64,
    lake_since: f64,
    until: f64,
) -> Result<(Vec<LedgerAdvisory>, Vec<MarketSample>), String> {
    let client = crate::postgres_connection::connect(dsn, "gail-elm-dataset")
        .await
        .map_err(|error| format!("cannot connect to PostgreSQL: {error}"))?;
    client
        .batch_execute("BEGIN TRANSACTION READ ONLY")
        .await
        .map_err(|error| format!("cannot open a read-only transaction: {error}"))?;
    let ledger_rows = client
        .query(
            r#"
            SELECT request_id, created_ts, request_category, provider_resolved,
                   model_resolved, status, system_prompt, prompt_text, response_text,
                   message_roles, raw->'choices'->0->>'finish_reason' AS finish_reason,
                   metadata
            FROM gail_llm_interactions
            WHERE request_category = 'trading_advisory'
              AND created_ts >= $1 AND created_ts <= $2
            ORDER BY created_ts, request_id
            "#,
            &[&ledger_since, &until],
        )
        .await
        .map_err(|error| format!("ledger query failed: {error}"))?;
    let ledger = ledger_rows
        .into_iter()
        .map(|row| LedgerAdvisory {
            request_id: row.get("request_id"),
            created_ts: row.get("created_ts"),
            request_category: row.get("request_category"),
            provider_resolved: row.get("provider_resolved"),
            model_resolved: row.get("model_resolved"),
            status: row.get("status"),
            system_prompt: row.get("system_prompt"),
            prompt_text: row.get("prompt_text"),
            response_text: row.get("response_text"),
            message_roles: serde_json::from_value(row.get::<_, Value>("message_roles"))
                .unwrap_or_default(),
            finish_reason: row.get("finish_reason"),
            raw: None,
            metadata: row.get("metadata"),
        })
        .collect();
    let lake_rows = client
        .query(
            r#"
            SELECT exchange, symbol, captured_bucket, captured_ts, price,
                   price_change_pct_24h, volume_24h, high_24h, low_24h,
                   microstructure, observation_time_contract
            FROM gail_market_snapshots
            WHERE captured_ts >= $1 AND captured_ts <= $2
            ORDER BY exchange, symbol, captured_ts
            "#,
            &[&lake_since, &until],
        )
        .await
        .map_err(|error| format!("lake query failed: {error}"))?;
    let lake = lake_rows
        .into_iter()
        .map(|row| MarketSample {
            observation_time_contract: row.get("observation_time_contract"),
            exchange: row.get("exchange"),
            symbol: row.get("symbol"),
            captured_bucket: row.get("captured_bucket"),
            captured_ts: row.get("captured_ts"),
            price: row.get("price"),
            price_change_pct_24h: row.get("price_change_pct_24h"),
            volume_24h: row.get("volume_24h"),
            high_24h: row.get("high_24h"),
            low_24h: row.get("low_24h"),
            microstructure: serde_json::from_value::<MarketMicrostructure>(
                row.get::<_, Value>("microstructure"),
            )
            .unwrap_or_default(),
        })
        .collect();
    let _ = client.batch_execute("COMMIT").await;
    Ok((ledger, lake))
}
