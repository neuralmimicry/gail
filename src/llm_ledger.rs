//! Durable LLM interaction ledger.
//!
//! Gail appends interaction records to a local JSONL file and, when configured,
//! mirrors the same records into Postgres for downstream mirror/training
//! workers.

use std::{
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::{
    fs::{self, OpenOptions},
    io::AsyncWriteExt,
    sync::mpsc,
    time::timeout,
};

use crate::config::GailConfig;

const POSTGRES_PERSIST_FAILURE_BASE_BACKOFF_SECONDS: f64 = 5.0;
const POSTGRES_PERSIST_FAILURE_MAX_BACKOFF_SECONDS: f64 = 180.0;
const POSTGRES_PERSIST_TOO_MANY_CLIENTS_BACKOFF_SECONDS: f64 = 30.0;
const POSTGRES_SCHEMA_INIT_TIMEOUT_SECONDS: u64 = 20;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmLedgerRecord {
    pub request_id: String,
    pub conversation_id: String,
    pub workflow: String,
    pub role: String,
    pub provider_requested: Option<String>,
    pub model_requested: Option<String>,
    pub provider_resolved: Option<String>,
    pub model_resolved: Option<String>,
    pub request_category: Option<String>,
    pub system_prompt: Option<String>,
    pub prompt_text: String,
    pub response_text: Option<String>,
    pub message_roles: Vec<String>,
    pub status: String,
    pub error_text: Option<String>,
    pub latency_ms: Option<u64>,
    pub usage: Option<Value>,
    pub raw: Option<Value>,
    pub metadata: Option<Value>,
    pub created_ts: f64,
}

impl Default for LlmLedgerRecord {
    fn default() -> Self {
        Self {
            request_id: String::new(),
            conversation_id: String::new(),
            workflow: "general".to_string(),
            role: "general".to_string(),
            provider_requested: None,
            model_requested: None,
            provider_resolved: None,
            model_resolved: None,
            request_category: None,
            system_prompt: None,
            prompt_text: String::new(),
            response_text: None,
            message_roles: Vec::new(),
            status: "ok".to_string(),
            error_text: None,
            latency_ms: None,
            usage: None,
            raw: None,
            metadata: None,
            created_ts: now_ts(),
        }
    }
}

tokio::task_local! { static LEDGER_ANNOTATION: serde_json::Map<String, Value>; }

/// Run `future` with `annotation` added to the metadata of every ledger
/// record it writes, for callers whose context the completion request does
/// not carry (the trading advisor's prompt variant, for example).
pub(crate) async fn with_ledger_annotation<F: std::future::Future>(
    annotation: serde_json::Map<String, Value>,
    future: F,
) -> F::Output {
    LEDGER_ANNOTATION.scope(annotation, future).await
}

/// Add the current task's annotation, if any, to `record.metadata`. Keys the
/// record already sets are kept; metadata that is not an object is kept
/// under `metadata`.
pub(crate) fn apply_ledger_annotation(record: &mut LlmLedgerRecord) {
    let _ = LEDGER_ANNOTATION.try_with(|annotation| {
        if annotation.is_empty() {
            return;
        }
        let mut merged = match record.metadata.take() {
            Some(Value::Object(map)) => map,
            Some(Value::Null) | None => serde_json::Map::new(),
            Some(other) => {
                let mut map = serde_json::Map::new();
                map.insert("metadata".to_string(), other);
                map
            }
        };
        for (key, value) in annotation {
            merged.entry(key.clone()).or_insert_with(|| value.clone());
        }
        record.metadata = Some(Value::Object(merged));
    });
}

#[derive(Clone, Debug)]
pub struct LedgerInteraction {
    // Postgres-backed interaction row consumed by mirror/trainer workers.
    // Field names intentionally match `gail_llm_interactions` columns so replay
    // workers can rebuild bridge/training payloads without lossy transforms.
    pub id: i64,
    pub request_id: String,
    pub conversation_id: String,
    pub workflow: String,
    pub role: String,
    pub provider_requested: Option<String>,
    pub model_requested: Option<String>,
    pub provider_resolved: Option<String>,
    pub model_resolved: Option<String>,
    pub request_category: Option<String>,
    pub system_prompt: Option<String>,
    pub prompt_text: String,
    pub response_text: Option<String>,
    pub message_roles: Vec<String>,
    pub status: String,
    pub error_text: Option<String>,
    pub latency_ms: Option<u64>,
    pub usage: Option<Value>,
    pub raw: Option<Value>,
    pub metadata: Option<Value>,
    pub mirror_status: Option<String>,
    pub mirror_attempts: u32,
    pub validation_status: Option<String>,
    pub created_ts: f64,
}

#[derive(Clone)]
pub struct LlmLedger {
    queue_tx: mpsc::Sender<LlmLedgerRecord>,
    queue_timeout: Duration,
    max_prompt_chars: usize,
    max_response_chars: usize,
}

impl LlmLedger {
    pub async fn from_config(config: &GailConfig) -> Option<Self> {
        if !config.llm_ledger.enabled {
            return None;
        }
        let path = PathBuf::from(config.storage.llm_ledger_path.clone());
        let postgres_dsn = config.storage.postgres_dsn.clone();
        if let Some(dsn) = postgres_dsn.as_deref() {
            match timeout(
                Duration::from_secs(POSTGRES_SCHEMA_INIT_TIMEOUT_SECONDS),
                initialize_schema(dsn),
            )
            .await
            {
                Ok(Ok(())) => {}
                Ok(Err(error)) => tracing::warn!(
                    error = %error,
                    "failed to initialise Postgres LLM ledger schema; Gail will continue with file-only ledger"
                ),
                Err(_) => tracing::warn!(
                    timeout_seconds = POSTGRES_SCHEMA_INIT_TIMEOUT_SECONDS,
                    "timed out initialising Postgres LLM ledger schema; Gail will continue with file-only ledger"
                ),
            }
        }
        let queue_capacity = config.llm_ledger.queue_capacity;
        let queue_timeout = Duration::from_millis(config.llm_ledger.enqueue_timeout_ms);
        let max_prompt_chars = config.llm_ledger.max_prompt_chars;
        let max_response_chars = config.llm_ledger.max_response_chars;
        let (queue_tx, mut queue_rx) = mpsc::channel(queue_capacity);
        tokio::spawn(async move {
            let mut postgres_client: Option<tokio_postgres::Client> = None;
            let mut postgres_failure_streak: u32 = 0;
            let mut postgres_cooldown_until: f64 = 0.0;
            while let Some(record) = queue_rx.recv().await {
                if let Err(error) = persist_file_record(&path, &record).await {
                    tracing::warn!(
                        error = %error,
                        path = %path.display(),
                        "failed to persist Gail LLM ledger record to file"
                    );
                }
                if let Some(dsn) = postgres_dsn.as_deref() {
                    let now = now_ts();
                    if now < postgres_cooldown_until {
                        continue;
                    }
                    if postgres_client.is_none() {
                        match connect_client(dsn).await {
                            Ok(client) => {
                                postgres_client = Some(client);
                            }
                            Err(error) => {
                                postgres_failure_streak = postgres_failure_streak.saturating_add(1);
                                let backoff_seconds =
                                    postgres_backoff_seconds(&error, postgres_failure_streak);
                                postgres_cooldown_until = now + backoff_seconds;
                                tracing::warn!(
                                    error = %describe_postgres_error(&error),
                                    failure_streak = postgres_failure_streak,
                                    backoff_seconds,
                                    "failed to connect Postgres client for Gail LLM ledger persistence"
                                );
                                continue;
                            }
                        }
                    }

                    if let Some(client) = postgres_client.as_ref()
                        && let Err(error) = persist_postgres_record(client, &record).await
                    {
                        postgres_client = None;
                        postgres_failure_streak = postgres_failure_streak.saturating_add(1);
                        let backoff_seconds =
                            postgres_backoff_seconds(&error, postgres_failure_streak);
                        postgres_cooldown_until = now + backoff_seconds;
                        tracing::warn!(
                            error = %describe_postgres_error(&error),
                            failure_streak = postgres_failure_streak,
                            backoff_seconds,
                            "failed to persist Gail LLM ledger record to Postgres"
                        );
                    } else {
                        postgres_failure_streak = 0;
                        postgres_cooldown_until = 0.0;
                    }
                }
            }
        });
        Some(Self {
            queue_tx,
            queue_timeout,
            max_prompt_chars,
            max_response_chars,
        })
    }

    pub async fn record(&self, mut record: LlmLedgerRecord) {
        record.prompt_text = truncate_chars(&record.prompt_text, self.max_prompt_chars);
        record.response_text = record
            .response_text
            .as_deref()
            .map(|value| truncate_chars(value, self.max_response_chars))
            .filter(|value| !value.trim().is_empty());
        if record.conversation_id.trim().is_empty() {
            record.conversation_id = record.request_id.clone();
        }
        if record.workflow.trim().is_empty() {
            record.workflow = "general".to_string();
        }
        if record.role.trim().is_empty() {
            record.role = "general".to_string();
        }
        if record.created_ts <= 0.0 {
            record.created_ts = now_ts();
        }
        let send = self.queue_tx.send(record);
        match timeout(self.queue_timeout, send).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                tracing::warn!(error = %error, "LLM ledger queue is closed; dropping record");
            }
            Err(_) => {
                tracing::warn!("LLM ledger queue is saturated; dropping record");
            }
        }
    }
}

pub async fn initialize_schema(dsn: &str) -> Result<(), tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    // Every Gail role starts independently and may arrive during the same
    // rollout.  Serialize the DDL so concurrent ALTER/CREATE statements do
    // not deadlock on the shared ledger tables.
    let lock_sql = "SELECT pg_advisory_lock(hashtextextended('gail_llm_schema', 0));";
    let unlock_sql = "SELECT pg_advisory_unlock(hashtextextended('gail_llm_schema', 0));";
    client.batch_execute(lock_sql).await?;
    let schema_result = client
        .batch_execute(
            r#"
            SET client_min_messages TO WARNING;
            CREATE TABLE IF NOT EXISTS gail_llm_interactions (
                id BIGSERIAL PRIMARY KEY,
                request_id TEXT NOT NULL UNIQUE,
                conversation_id TEXT NOT NULL,
                workflow TEXT NOT NULL,
                role TEXT NOT NULL,
                provider_requested TEXT,
                model_requested TEXT,
                provider_resolved TEXT,
                model_resolved TEXT,
                request_category TEXT,
                system_prompt TEXT,
                prompt_text TEXT NOT NULL,
                response_text TEXT,
                message_roles JSONB NOT NULL DEFAULT '[]'::jsonb,
                status TEXT NOT NULL DEFAULT 'ok',
                error_text TEXT,
                latency_ms BIGINT,
                usage JSONB,
                raw JSONB,
                metadata JSONB,
                created_ts DOUBLE PRECISION NOT NULL,
                created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                mirror_attempts INTEGER NOT NULL DEFAULT 0,
                mirror_status TEXT,
                mirror_error TEXT,
                next_mirror_at TIMESTAMPTZ,
                mirrored_at TIMESTAMPTZ,
                train_attempts INTEGER NOT NULL DEFAULT 0,
                train_status TEXT,
                train_error TEXT,
                next_train_at TIMESTAMPTZ,
                trained_at TIMESTAMPTZ,
                training_snapshot TEXT
            );
            CREATE INDEX IF NOT EXISTS idx_gail_llm_interactions_mirror
                ON gail_llm_interactions (mirrored_at, next_mirror_at, id);
            CREATE INDEX IF NOT EXISTS idx_gail_llm_interactions_train
                ON gail_llm_interactions (trained_at, next_train_at, id);
            CREATE INDEX IF NOT EXISTS idx_gail_llm_interactions_created_at
                ON gail_llm_interactions (created_at DESC);
            ALTER TABLE gail_llm_interactions
                ADD COLUMN IF NOT EXISTS validation_attempts INTEGER NOT NULL DEFAULT 0;
            ALTER TABLE gail_llm_interactions
                ADD COLUMN IF NOT EXISTS validation_status TEXT;
            ALTER TABLE gail_llm_interactions
                ADD COLUMN IF NOT EXISTS validation_error TEXT;
            ALTER TABLE gail_llm_interactions
                ADD COLUMN IF NOT EXISTS next_validation_at TIMESTAMPTZ;
            ALTER TABLE gail_llm_interactions
                ADD COLUMN IF NOT EXISTS validated_at TIMESTAMPTZ;
            CREATE INDEX IF NOT EXISTS idx_gail_llm_interactions_validation
                ON gail_llm_interactions (next_validation_at, validated_at, id);
            CREATE TABLE IF NOT EXISTS gail_provider_admissions (
                kind TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                model TEXT NOT NULL,
                model_version TEXT NOT NULL,
                sample_count BIGINT NOT NULL DEFAULT 0,
                useful_count BIGINT NOT NULL DEFAULT 0,
                average_quality DOUBLE PRECISION NOT NULL DEFAULT 0,
                average_baseline_quality DOUBLE PRECISION NOT NULL DEFAULT 0,
                average_similarity DOUBLE PRECISION NOT NULL DEFAULT 0,
                last_quality DOUBLE PRECISION NOT NULL DEFAULT 0,
                last_baseline_quality DOUBLE PRECISION NOT NULL DEFAULT 0,
                last_similarity DOUBLE PRECISION NOT NULL DEFAULT 0,
                last_latency_ms BIGINT,
                last_error TEXT,
                admitted BOOLEAN NOT NULL DEFAULT FALSE,
                last_sample_at TIMESTAMPTZ,
                updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                PRIMARY KEY (kind, endpoint, model)
            );
            CREATE INDEX IF NOT EXISTS idx_gail_provider_admissions_active
                ON gail_provider_admissions (admitted, model_version, last_sample_at);
            "#,
        )
        .await;
    let unlock_result = client.batch_execute(unlock_sql).await;
    match (schema_result, unlock_result) {
        (Err(error), _) => Err(error),
        (Ok(()), Err(error)) => Err(error),
        (Ok(()), Ok(())) => Ok(()),
    }
}

/// The mirror worker replays any row not marked mirrored yet where either
/// prompt or response text is available and the retry schedule is due, and
/// re-samples answered rows whose comparative validation is due.
///
/// Undelivered rows come first, then validation samples least recently taken
/// first. Ordering everything by id let the oldest rows, which are due for
/// re-validation again by the time a full batch has finished, take every
/// batch: production replayed the same 84 rows (ids 3-432) about six times
/// each in two hours while newer rows waited.
///
/// Every workflow is replayed. The personal-trading-only screen
/// (`crate::personal_data`) deliberately does not apply here.
const PENDING_MIRROR_QUERY: &str = r#"
    SELECT
        id,
        request_id,
        conversation_id,
        workflow,
        role,
        provider_requested,
        model_requested,
        provider_resolved,
        model_resolved,
        request_category,
        system_prompt,
        prompt_text,
        response_text,
        message_roles,
        status,
        error_text,
        latency_ms,
        usage,
        raw,
        metadata,
        mirror_status,
        mirror_attempts,
        validation_status,
        created_ts
    FROM gail_llm_interactions
    WHERE (
            (mirrored_at IS NULL AND (next_mirror_at IS NULL OR next_mirror_at <= now()))
         OR (COALESCE(response_text, '') <> ''
             AND (next_validation_at IS NULL OR next_validation_at <= now()))
      )
    ORDER BY
        (mirrored_at IS NULL
         AND (next_mirror_at IS NULL OR next_mirror_at <= now())) DESC,
        next_validation_at ASC NULLS FIRST,
        id ASC
    LIMIT $1
    "#;

pub async fn fetch_pending_mirror(
    dsn: &str,
    batch_size: usize,
) -> Result<Vec<LedgerInteraction>, tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    let rows = client
        .query(PENDING_MIRROR_QUERY, &[&(batch_size as i64)])
        .await?;
    Ok(rows
        .into_iter()
        .map(|row| LedgerInteraction {
            id: row.get("id"),
            request_id: row.get("request_id"),
            conversation_id: row.get("conversation_id"),
            workflow: row.get("workflow"),
            role: row.get("role"),
            provider_requested: row.get("provider_requested"),
            model_requested: row.get("model_requested"),
            provider_resolved: row.get("provider_resolved"),
            model_resolved: row.get("model_resolved"),
            request_category: row.get("request_category"),
            system_prompt: row.get("system_prompt"),
            prompt_text: row.get("prompt_text"),
            response_text: row.get("response_text"),
            message_roles: json_array_to_strings(row.get("message_roles")),
            status: row.get("status"),
            error_text: row.get("error_text"),
            latency_ms: row
                .get::<_, Option<i64>>("latency_ms")
                .and_then(|value| value.try_into().ok()),
            usage: row.get("usage"),
            raw: row.get("raw"),
            metadata: row.get("metadata"),
            mirror_status: row.get("mirror_status"),
            mirror_attempts: row
                .get::<_, i32>("mirror_attempts")
                .try_into()
                .unwrap_or(u32::MAX),
            validation_status: row.get("validation_status"),
            created_ts: row.get("created_ts"),
        })
        .collect())
}

pub async fn mark_mirror_success(
    dsn: &str,
    id: i64,
    status: &str,
) -> Result<(), tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    // A successful replay closes mirror scheduling for this interaction.
    client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET
                mirror_attempts = mirror_attempts + 1,
                mirror_status = $2,
                mirror_error = NULL,
                next_mirror_at = NULL,
                mirrored_at = now()
            WHERE id = $1
            "#,
            &[&id, &status],
        )
        .await?;
    Ok(())
}

pub async fn mark_mirror_retry(
    dsn: &str,
    id: i64,
    error: &str,
    max_attempts: u32,
    retry_backoff_seconds: u64,
) -> Result<(), tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    // Retry state is bounded; once attempts are exhausted the row is marked
    // failed and no further mirror scheduling is attempted.
    client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET
                mirror_attempts = mirror_attempts + 1,
                mirror_status = CASE
                    WHEN mirror_attempts + 1 >= $2 THEN 'failed'
                    ELSE 'retry'
                END,
                mirror_error = $3,
                next_mirror_at = CASE
                    WHEN mirror_attempts + 1 >= $2 THEN NULL
                    ELSE now() + make_interval(secs => $4::int)
                END,
                mirrored_at = CASE
                    WHEN mirror_attempts + 1 >= $2 THEN now()
                    ELSE NULL
                END
            WHERE id = $1
            "#,
            &[
                &id,
                &(max_attempts as i32),
                &truncate_chars(error, 4000),
                &(retry_backoff_seconds as i32),
            ],
        )
        .await?;
    Ok(())
}

pub async fn mark_validation(
    dsn: &str,
    id: i64,
    status: &str,
    error: Option<&str>,
    interval_seconds: u64,
) -> Result<(), tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET
                validation_attempts = validation_attempts + 1,
                validation_status = $2,
                validation_error = $3,
                next_validation_at = now() + make_interval(secs => $4::int),
                validated_at = now()
            WHERE id = $1
            "#,
            &[
                &id,
                &status,
                &error.map(|value| truncate_chars(value, 4000)),
                &(interval_seconds.min(i32::MAX as u64) as i32),
            ],
        )
        .await?;
    Ok(())
}

/// A new trained snapshot invalidates every previous comparative result. Make
/// the next mirror-worker pass sample the new snapshot immediately instead of
/// waiting for each row's old periodic timer.
pub async fn schedule_validation_now(dsn: &str) -> Result<u64, tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET next_validation_at = now(), validation_status = 'snapshot_changed'
            WHERE COALESCE(response_text, '') <> ''
            "#,
            &[],
        )
        .await
}

/// The trainer's excluded providers, normalised for the SQL filter
/// (`trainer.exclude_providers`).
fn excluded_training_providers(providers: &[String]) -> Vec<String> {
    providers
        .iter()
        .map(|provider| crate::providers::normalize_provider_type(provider))
        .filter(|provider| !provider.is_empty())
        .collect()
}

/// `train_status` of a row whose text is under a use restriction. Terminal:
/// the row is never selected for training again.
const TRAIN_STATUS_RESTRICTED: &str = "restricted";

/// Rows the trainer may learn from. Its model answers every client, so rows
/// under a use restriction (`crate::personal_data`) never qualify. This skips
/// them by name; [`fetch_pending_training`] screens the text of the others.
fn pending_training_query(include_degraded: bool) -> String {
    let status_filter = if include_degraded {
        "status IN ('ok', 'degraded')"
    } else {
        "status = 'ok'"
    };
    let trading = crate::personal_data::TRADING_PREFIX;
    format!(
        r#"
        SELECT
            id,
            request_id,
            conversation_id,
            workflow,
            role,
            provider_requested,
            model_requested,
            provider_resolved,
            model_resolved,
            request_category,
            system_prompt,
            prompt_text,
            response_text,
            message_roles,
            status,
            error_text,
            latency_ms,
            usage,
            raw
        FROM gail_llm_interactions
        WHERE trained_at IS NULL
          AND COALESCE(train_status, '') NOT IN ('failed', '{TRAIN_STATUS_RESTRICTED}')
          AND (next_train_at IS NULL OR next_train_at <= now())
          AND COALESCE(response_text, '') <> ''
          AND {status_filter}
          -- The trained model serves everybody; trading exchanges are the
          -- operator's own data.
          AND lower(btrim(COALESCE(workflow, ''))) NOT LIKE '{trading}%'
          AND lower(btrim(COALESCE(request_category, ''))) NOT LIKE '{trading}%'
          AND NOT (lower(COALESCE(provider_resolved, provider_requested, '')) = ANY($2))
        -- Retries represent already-spent training work and must not be
        -- starved by a continuous stream of new interactions.
        ORDER BY
            CASE WHEN train_status = 'retry' THEN 0 ELSE 1 END,
            id ASC
        LIMIT $1
        "#
    )
}

/// Select the next training batch. A row that turns out to hold restricted
/// text is marked and the batch is selected again, so such rows neither reach
/// the trainer nor hold back the rows behind them.
pub async fn fetch_pending_training(
    dsn: &str,
    batch_size: usize,
    include_degraded: bool,
    exclude_providers: &[String],
) -> Result<Vec<LedgerInteraction>, tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    let excluded = excluded_training_providers(exclude_providers);
    let query = pending_training_query(include_degraded);
    loop {
        let rows = client
            .query(query.as_str(), &[&(batch_size as i64), &excluded])
            .await?;
        let (batch, restricted) =
            screen_training_rows(rows.iter().map(training_interaction).collect());
        if restricted.is_empty() {
            return Ok(batch);
        }
        client
            .execute(
                "UPDATE gail_llm_interactions \
                 SET train_status = $2, next_train_at = NULL \
                 WHERE id = ANY($1)",
                &[&restricted, &TRAIN_STATUS_RESTRICTED],
            )
            .await?;
        tracing::info!(
            rows = restricted.len(),
            "ledger rows under a use restriction excluded from training"
        );
    }
}

/// Split `rows` into those a shared model may learn from and the ids of those
/// it may not.
fn screen_training_rows(rows: Vec<LedgerInteraction>) -> (Vec<LedgerInteraction>, Vec<i64>) {
    let (open, restricted): (Vec<_>, Vec<_>) = rows
        .into_iter()
        .partition(|row| crate::personal_data::ledger_restriction(row).is_none());
    (open, restricted.into_iter().map(|row| row.id).collect())
}

fn training_interaction(row: &tokio_postgres::Row) -> LedgerInteraction {
    LedgerInteraction {
        id: row.get("id"),
        request_id: row.get("request_id"),
        conversation_id: row.get("conversation_id"),
        workflow: row.get("workflow"),
        role: row.get("role"),
        provider_requested: row.get("provider_requested"),
        model_requested: row.get("model_requested"),
        provider_resolved: row.get("provider_resolved"),
        model_resolved: row.get("model_resolved"),
        request_category: row.get("request_category"),
        system_prompt: row.get("system_prompt"),
        prompt_text: row.get("prompt_text"),
        response_text: row.get("response_text"),
        message_roles: json_array_to_strings(row.get("message_roles")),
        status: row.get("status"),
        error_text: row.get("error_text"),
        latency_ms: row
            .get::<_, Option<i64>>("latency_ms")
            .and_then(|value| value.try_into().ok()),
        usage: row.get("usage"),
        raw: row.get("raw"),
        metadata: None,
        mirror_status: None,
        mirror_attempts: 0,
        validation_status: None,
        created_ts: 0.0,
    }
}

/// Hold a database-scoped lease for the lifetime of the trainer worker. This
/// prevents a second trainer replica from selecting the same pending rows and
/// producing overlapping snapshots. The returned client must stay alive.
pub async fn acquire_training_worker_lock(
    dsn: &str,
) -> Result<Option<tokio_postgres::Client>, tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    let acquired = client
        .query_one(
            "SELECT pg_try_advisory_lock(hashtextextended('gail-training-worker', 0))",
            &[],
        )
        .await?
        .get::<_, bool>(0);
    Ok(acquired.then_some(client))
}

pub async fn mark_training_success(
    dsn: &str,
    ids: &[i64],
    snapshot: &str,
    status: &str,
) -> Result<(), tokio_postgres::Error> {
    if ids.is_empty() {
        return Ok(());
    }
    let client = connect_client(dsn).await?;
    client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET
                train_attempts = train_attempts + 1,
                train_status = $2,
                train_error = NULL,
                next_train_at = CASE
                    WHEN $2 IN ('trained', 'snapshotted') THEN NULL
                    ELSE now()
                END,
                trained_at = CASE
                    WHEN $2 IN ('trained', 'snapshotted') THEN now()
                    ELSE NULL
                END,
                training_snapshot = $3
            WHERE id = ANY($1)
            "#,
            &[&ids, &status, &snapshot],
        )
        .await?;
    Ok(())
}

/// Repairs rows finalized by older workers before their serving-model
/// registration completed.
///
/// `trained_at` is the terminal selector used by `fetch_pending_training`, so
/// a registration-pending row with that timestamp set can otherwise never be
/// retried. The bounded CTE keeps startup recovery predictable on large
/// ledgers; subsequent restarts can continue the repair if necessary.
pub async fn recover_incomplete_training_registrations(
    dsn: &str,
    batch_size: usize,
) -> Result<u64, tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    client
        .execute(
            r#"
            WITH recoverable AS (
                SELECT id
                FROM gail_llm_interactions
                WHERE train_status = 'trained_registration_pending'
                   OR (train_status = 'retry' AND trained_at IS NOT NULL)
                ORDER BY id ASC
                LIMIT $1
                FOR UPDATE SKIP LOCKED
            )
            UPDATE gail_llm_interactions AS interactions
            SET
                train_status = 'retry',
                train_error = COALESCE(
                    interactions.train_error,
                    'serving model registration was not completed'
                ),
                next_train_at = now(),
                trained_at = NULL
            FROM recoverable
            WHERE interactions.id = recoverable.id
            "#,
            &[&(batch_size.clamp(1, 100_000) as i64)],
        )
        .await
}

pub async fn mark_training_retry(
    dsn: &str,
    id: i64,
    error: &str,
    max_attempts: u32,
    retry_backoff_seconds: u64,
) -> Result<(), tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET
                train_attempts = train_attempts + 1,
                train_status = CASE
                    WHEN train_attempts + 1 >= $2 THEN 'failed'
                    ELSE 'retry'
                END,
                train_error = $3,
                next_train_at = CASE
                    WHEN train_attempts + 1 >= $2 THEN NULL
                    ELSE now() + make_interval(secs => $4::int)
                END,
                trained_at = NULL
            WHERE id = $1
            "#,
            &[
                &id,
                &(max_attempts as i32),
                &truncate_chars(error, 4000),
                &(retry_backoff_seconds as i32),
            ],
        )
        .await?;
    Ok(())
}

pub async fn recover_training_infrastructure_failures(
    dsn: &str,
    batch_size: usize,
) -> Result<u64, tokio_postgres::Error> {
    let client = connect_client(dsn).await?;
    let rows = client
        .query(
            r#"
            SELECT id, train_error
            FROM gail_llm_interactions
            WHERE train_status = 'failed'
              AND (
                  train_error ILIKE '%gail-qlora-sft%'
                  OR train_error ILIKE '%failed to spawn trainer command%'
                  OR train_error ILIKE '%Ollama API /api/create failed%'
                  OR train_error ILIKE '%Slurm training exited with status%'
                  OR train_error ILIKE '%Ollama adapter conversion exited%'
                  OR train_error ILIKE '%unable to inspect Safetensors adapter%'
              )
            ORDER BY id ASC
            LIMIT $1
            "#,
            &[&(batch_size.clamp(1, 100_000) as i64)],
        )
        .await?;
    let ids = rows
        .into_iter()
        .filter_map(|row| {
            let id = row.get::<_, i64>("id");
            let error = row.get::<_, Option<String>>("train_error")?;
            is_recoverable_training_infrastructure_error(error.as_str()).then_some(id)
        })
        .collect::<Vec<_>>();
    if ids.is_empty() {
        return Ok(0);
    }
    let recovered = client
        .execute(
            r#"
            UPDATE gail_llm_interactions
            SET
                train_attempts = 0,
                train_status = 'retry',
                train_error = NULL,
                next_train_at = now(),
                trained_at = NULL,
                training_snapshot = NULL
            WHERE id = ANY($1)
              AND train_status = 'failed'
            "#,
            &[&ids],
        )
        .await?;
    Ok(recovered)
}

fn is_recoverable_training_infrastructure_error(error: &str) -> bool {
    let error = error.to_ascii_lowercase();
    // Ollama's architecture rejection is deterministic for the current
    // artifact/runtime pair. Do not revive these rows on every worker
    // restart; a new production adapter/export must be created first.
    if error.contains("unsupported architecture")
        || error.contains("cannot be registered as safetensors")
    {
        return false;
    }
    if error.contains("ollama api /api/create failed") {
        return true;
    }
    let missing_executable = error.contains("not found")
        || error.contains("no such file")
        || error.contains("command not found");
    missing_executable
        && (error.contains("gail-qlora-sft") || error.contains("failed to spawn trainer command"))
}

async fn connect_client(dsn: &str) -> Result<tokio_postgres::Client, tokio_postgres::Error> {
    crate::postgres_connection::connect(dsn, "gail-llm-ledger").await
}

async fn persist_file_record(path: &Path, record: &LlmLedgerRecord) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).await?;
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .await?;
    let mut line = serde_json::to_string(record).unwrap_or_else(|_| "{}".to_string());
    line.push('\n');
    file.write_all(line.as_bytes()).await?;
    file.flush().await?;
    Ok(())
}

async fn persist_postgres_record(
    client: &tokio_postgres::Client,
    record: &LlmLedgerRecord,
) -> Result<(), tokio_postgres::Error> {
    let message_roles = serde_json::to_value(&record.message_roles).unwrap_or_else(|_| json!([]));
    let latency_ms = record
        .latency_ms
        .map(|value| value.min(i64::MAX as u64) as i64);
    client
        .execute(
            r#"
            INSERT INTO gail_llm_interactions (
                request_id,
                conversation_id,
                workflow,
                role,
                provider_requested,
                model_requested,
                provider_resolved,
                model_resolved,
                request_category,
                system_prompt,
                prompt_text,
                response_text,
                message_roles,
                status,
                error_text,
                latency_ms,
                usage,
                raw,
                metadata,
                created_ts
            ) VALUES (
                $1,  $2,  $3,  $4,  $5,
                $6,  $7,  $8,  $9,  $10,
                $11, $12, $13, $14, $15,
                $16, $17, $18, $19, $20
            )
            ON CONFLICT (request_id) DO UPDATE SET
                conversation_id = EXCLUDED.conversation_id,
                workflow = EXCLUDED.workflow,
                role = EXCLUDED.role,
                provider_requested = EXCLUDED.provider_requested,
                model_requested = EXCLUDED.model_requested,
                provider_resolved = EXCLUDED.provider_resolved,
                model_resolved = EXCLUDED.model_resolved,
                request_category = EXCLUDED.request_category,
                system_prompt = EXCLUDED.system_prompt,
                prompt_text = EXCLUDED.prompt_text,
                response_text = EXCLUDED.response_text,
                message_roles = EXCLUDED.message_roles,
                status = EXCLUDED.status,
                error_text = EXCLUDED.error_text,
                latency_ms = EXCLUDED.latency_ms,
                usage = EXCLUDED.usage,
                raw = EXCLUDED.raw,
                metadata = EXCLUDED.metadata,
                created_ts = EXCLUDED.created_ts
            "#,
            &[
                &record.request_id,
                &record.conversation_id,
                &record.workflow,
                &record.role,
                &record.provider_requested,
                &record.model_requested,
                &record.provider_resolved,
                &record.model_resolved,
                &record.request_category,
                &record.system_prompt,
                &record.prompt_text,
                &record.response_text,
                &message_roles,
                &record.status,
                &record.error_text,
                &latency_ms,
                &record.usage,
                &record.raw,
                &record.metadata,
                &record.created_ts,
            ],
        )
        .await?;
    Ok(())
}

fn describe_postgres_error(error: &tokio_postgres::Error) -> String {
    if let Some(db_error) = error.as_db_error() {
        let mut details = format!("{} ({})", db_error.message(), db_error.code().code());
        if let Some(detail) = db_error.detail() {
            details.push_str(": ");
            details.push_str(detail);
        }
        return details;
    }
    error.to_string()
}

fn postgres_backoff_seconds(error: &tokio_postgres::Error, failure_streak: u32) -> f64 {
    if error_indicates_too_many_clients(error) {
        return POSTGRES_PERSIST_TOO_MANY_CLIENTS_BACKOFF_SECONDS;
    }
    let exponent = failure_streak.saturating_sub(1).min(8);
    let multiplier = 2u32.pow(exponent) as f64;
    (POSTGRES_PERSIST_FAILURE_BASE_BACKOFF_SECONDS * multiplier)
        .min(POSTGRES_PERSIST_FAILURE_MAX_BACKOFF_SECONDS)
}

fn error_indicates_too_many_clients(error: &tokio_postgres::Error) -> bool {
    if let Some(db_error) = error.as_db_error()
        && db_error.code().code() == "53300"
    {
        return true;
    }
    error
        .to_string()
        .to_ascii_lowercase()
        .contains("too many clients")
}

fn truncate_chars(value: &str, limit: usize) -> String {
    value.chars().take(limit.max(1)).collect()
}

fn json_array_to_strings(value: Option<Value>) -> Vec<String> {
    value
        .and_then(|item| item.as_array().cloned())
        .unwrap_or_default()
        .into_iter()
        .filter_map(|item| item.as_str().map(ToOwned::to_owned))
        .collect()
}

fn now_ts() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

#[cfg(test)]
mod tests {
    use super::is_recoverable_training_infrastructure_error;
    use super::{
        LedgerInteraction, LlmLedgerRecord, apply_ledger_annotation, with_ledger_annotation,
    };
    use serde_json::json;

    fn annotation() -> serde_json::Map<String, serde_json::Value> {
        let mut annotation = serde_json::Map::new();
        annotation.insert("advisor_prompt_variant".to_string(), json!("v2"));
        annotation.insert("source".to_string(), json!("annotation"));
        annotation
    }

    #[tokio::test]
    async fn a_ledger_annotation_reaches_only_records_written_in_its_scope() {
        let mut outside = LlmLedgerRecord::default();
        apply_ledger_annotation(&mut outside);
        assert_eq!(outside.metadata, None);

        let (empty, object, scalar) = with_ledger_annotation(annotation(), async {
            let mut empty = LlmLedgerRecord::default();
            apply_ledger_annotation(&mut empty);
            let mut object = LlmLedgerRecord {
                metadata: Some(json!({ "source": "direct_complete" })),
                ..Default::default()
            };
            apply_ledger_annotation(&mut object);
            let mut scalar = LlmLedgerRecord {
                metadata: Some(json!("legacy")),
                ..Default::default()
            };
            apply_ledger_annotation(&mut scalar);
            (empty, object, scalar)
        })
        .await;
        assert_eq!(
            empty.metadata,
            Some(json!({ "advisor_prompt_variant": "v2", "source": "annotation" }))
        );
        // A key the record sets itself is never overwritten.
        assert_eq!(
            object.metadata,
            Some(json!({ "advisor_prompt_variant": "v2", "source": "direct_complete" }))
        );
        assert_eq!(
            scalar.metadata,
            Some(json!({
                "metadata": "legacy",
                "advisor_prompt_variant": "v2",
                "source": "annotation",
            }))
        );
    }

    #[test]
    fn the_trainer_never_selects_trading_exchanges() {
        for include_degraded in [false, true] {
            let query = super::pending_training_query(include_degraded);
            for column in ["workflow", "request_category"] {
                let condition =
                    format!("AND lower(btrim(COALESCE({column}, ''))) NOT LIKE 'trading%'");
                assert!(query.contains(&condition), "{query}");
            }
            assert!(query.contains("NOT IN ('failed', 'restricted')"), "{query}");
        }
    }

    fn training_row(id: i64, workflow: &str, prompt: &str, response: &str) -> LedgerInteraction {
        LedgerInteraction {
            id,
            request_id: format!("req-{id}"),
            conversation_id: format!("conv-{id}"),
            workflow: workflow.to_string(),
            role: "general".to_string(),
            provider_requested: None,
            model_requested: None,
            provider_resolved: None,
            model_resolved: None,
            request_category: None,
            system_prompt: None,
            prompt_text: prompt.to_string(),
            response_text: Some(response.to_string()),
            message_roles: Vec::new(),
            status: "ok".to_string(),
            error_text: None,
            latency_ms: None,
            usage: None,
            raw: None,
            metadata: None,
            mirror_status: None,
            mirror_attempts: 0,
            validation_status: None,
            created_ts: 0.0,
        }
    }

    /// Workflow names do not tell which rows quote venue data: planners,
    /// approvals and direct calls do so under their own names.
    #[test]
    fn rows_quoting_venue_data_are_screened_whatever_their_workflow() {
        let (open, restricted) = super::screen_training_rows(vec![
            training_row(1, "general", "Plan the next release", "Done"),
            training_row(2, "direct", "Holdings on BINANCE: 3 coins", "hold"),
            training_row(
                3,
                "conductor_improvement_planner",
                "Findings",
                "OctoBot is idle",
            ),
            training_row(4, "general", "Research ZEC/USDT", "No news"),
            training_row(5, "trading", "Anything", "hold"),
            training_row(6, "project_solver", "Fix the parser", "Fixed"),
        ]);
        assert_eq!(open.iter().map(|row| row.id).collect::<Vec<_>>(), [1, 6]);
        assert_eq!(restricted, [2, 3, 4, 5]);
    }

    /// The mirror to the shared network replays trading exchanges on purpose;
    /// the trainer's screen must not be copied into its selection.
    #[test]
    fn the_mirror_selects_every_workflow() {
        let (_, conditions) = super::PENDING_MIRROR_QUERY.split_once("WHERE").unwrap();
        for screened in ["workflow", "request_category", "train_status", "trading"] {
            assert!(!conditions.contains(screened), "{conditions}");
        }
    }

    #[test]
    fn missing_trainer_binary_is_recoverable_infrastructure_failure() {
        assert!(is_recoverable_training_infrastructure_error(
            "/usr/bin/gail-qlora-sft: No such file or directory"
        ));
        assert!(is_recoverable_training_infrastructure_error(
            "failed to spawn trainer command: No such file or directory (os error 2)"
        ));
        assert!(is_recoverable_training_infrastructure_error(
            "Ollama API /api/create failed with HTTP 400"
        ));
    }

    #[test]
    fn model_and_data_failures_are_not_requeued_as_infrastructure_failures() {
        assert!(!is_recoverable_training_infrastructure_error(
            "tokenizer rejected malformed dataset row"
        ));
        assert!(!is_recoverable_training_infrastructure_error(
            "CUDA out of memory while training gail-qlora-sft"
        ));
    }
}
