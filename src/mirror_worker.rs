use std::{env, path::PathBuf, time::Duration};

use reqwest::Client;

use crate::{
    aarnn_bridge::{
        AarnnMirrorClient, AarnnMirrorExchange, inline_delivered, mirror_delivery_error,
    },
    config::GailConfig,
    errors::{GailError, Result},
    hardware::{detect_hardware, log_hardware_profile},
    llm_ledger,
    models::{AarnnMirrorDirection, ChatMessage, MessageContent, ProviderCompletionRequest},
    provider_admission::{
        AdmissionObservation, admission_endpoint_matches, record_observation, response_quality,
        token_similarity,
    },
    providers::build_adapter,
    specialists::build_specialist_engines,
};

pub async fn run(config: GailConfig) -> Result<()> {
    let Some(dsn) = config.storage.postgres_dsn.clone() else {
        return Err(GailError::invalid_config(
            "mirror worker requires storage.postgres_dsn (or GAIL_POSTGRES_DSN)",
        ));
    };
    llm_ledger::initialize_schema(&dsn).await.map_err(|error| {
        GailError::invalid_config(format!("failed to initialise LLM ledger schema: {error}"))
    })?;
    // Before the first comparative sample: a trained target on a host in a
    // planned maintenance window is never sampled.
    let maintenance =
        crate::advisor_maintenance::AdvisorMaintenance::start_for_role(&config, "mirror-worker")
            .await;
    let client = Client::builder()
        .use_rustls_tls()
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(8)
        .tcp_keepalive(Duration::from_secs(30))
        .user_agent(format!("gail-mirror-worker/{}", env!("CARGO_PKG_VERSION")))
        .build()?;
    let specialists = build_specialist_engines(&config, client.clone());
    let bridge =
        AarnnMirrorClient::from_config(&config, client.clone(), &specialists).ok_or_else(|| {
            GailError::invalid_config(
                "mirror worker requires aarnn_bridge.enabled=true and a valid bridge endpoint",
            )
        })?;
    #[cfg(feature = "elm")]
    let mirror_elm = match crate::elm::integrations::mirroring::MirrorPriorityAdvisor::open(
        &config.elm,
    )
    .await
    {
        Ok(advisor) => advisor,
        Err(error) => {
            tracing::warn!(error = %error, "mirror ELM unavailable; preserving ledger order and required delivery");
            None
        }
    };
    let hardware = detect_hardware().await;
    log_hardware_profile("mirror_worker", &hardware);
    tracing::info!(
        poll_interval_ms = config.mirror_worker.poll_interval_ms,
        batch_size = config.mirror_worker.batch_size,
        max_attempts = config.mirror_worker.max_attempts,
        retry_backoff_seconds = config.mirror_worker.retry_backoff_seconds,
        aarnn_endpoint = %bridge.endpoint(),
        "Gail mirror worker started"
    );
    let poll_interval = Duration::from_millis(config.mirror_worker.poll_interval_ms);
    let validation_replay_interval =
        Duration::from_millis(config.mirror_worker.validation_replay_interval_ms);
    let mut last_validation_replay: Option<tokio::time::Instant> = None;
    'worker: loop {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {
                tracing::info!("mirror worker received shutdown signal");
                break;
            }
            _ = tokio::time::sleep(poll_interval) => {}
        }
        let entries = match llm_ledger::fetch_pending_mirror(&dsn, config.mirror_worker.batch_size)
            .await
        {
            Ok(entries) => entries,
            Err(error) => {
                tracing::warn!(error = %error, "mirror worker failed to fetch pending ledger rows");
                continue;
            }
        };
        if entries.is_empty() {
            continue;
        }
        #[cfg(feature = "elm")]
        let entries = match mirror_elm.as_ref() {
            Some(advisor) => advisor.order_batch(entries).await,
            None => entries,
        };
        tracing::info!(
            count = entries.len(),
            "mirror worker processing ledger batch"
        );
        for entry in entries {
            let mut errors = Vec::new();
            let mirror_pending = !matches!(
                entry.mirror_status.as_deref(),
                Some("mirrored") | Some("failed")
            );
            // Replay prompt-side stimulation for durability/recovery when
            // inline mirroring was skipped, failed or timed out on the request
            // path. A direction the request path delivered is not sent again.
            if mirror_pending
                && bridge.should_mirror_input()
                && !entry.prompt_text.trim().is_empty()
                && !inline_delivered(entry.metadata.as_ref(), AarnnMirrorDirection::Input)
            {
                let trace = bridge
                    .mirror(build_exchange(
                        &entry,
                        AarnnMirrorDirection::Input,
                        entry.provider_requested.as_deref(),
                        entry.model_requested.as_deref(),
                        entry.prompt_text.as_str(),
                    ))
                    .await;
                if let Some(error) = mirror_delivery_error(&trace) {
                    errors.push(format!("input mirror: {error}"));
                }
            }
            // Replay response-side stimulation and candidate request flow using
            // the resolved provider/model when available: as delivery for a
            // row not yet mirrored, otherwise as a comparative-validation
            // sample of the network's reply.
            let mut aarnn_trace = None;
            if bridge.should_mirror_output()
                && let Some(response_text) = entry.response_text.as_deref()
                && !response_text.trim().is_empty()
                && let Some(replay) = output_replay(
                    mirror_pending,
                    inline_delivered(entry.metadata.as_ref(), AarnnMirrorDirection::Output),
                )
            {
                if replay == OutputReplay::ValidationSample {
                    let wait = validation_replay_wait(
                        last_validation_replay,
                        tokio::time::Instant::now(),
                        validation_replay_interval,
                    );
                    if !wait.is_zero() {
                        tokio::select! {
                            _ = tokio::signal::ctrl_c() => {
                                tracing::info!("mirror worker received shutdown signal");
                                break 'worker;
                            }
                            _ = tokio::time::sleep(wait) => {}
                        }
                    }
                }
                let trace = bridge
                    .mirror(build_exchange(
                        &entry,
                        AarnnMirrorDirection::Output,
                        entry
                            .provider_resolved
                            .as_deref()
                            .or(entry.provider_requested.as_deref()),
                        entry
                            .model_resolved
                            .as_deref()
                            .or(entry.model_requested.as_deref()),
                        response_text,
                    ))
                    .await;
                if replay == OutputReplay::ValidationSample {
                    last_validation_replay = Some(tokio::time::Instant::now());
                }
                if replay == OutputReplay::Delivery
                    && let Some(error) = mirror_delivery_error(&trace)
                {
                    errors.push(format!("output mirror: {error}"));
                }
                aarnn_trace = Some(trace);
            }
            let validation_error = validate_and_record(
                &config,
                &client,
                &dsn,
                &bridge,
                &entry,
                aarnn_trace.as_ref(),
                &maintenance,
            )
            .await;
            if let Err(error) = validation_error {
                tracing::warn!(
                    ledger_id = entry.id,
                    error = %error,
                    "comparative validation failed; the next scheduled sample will retry"
                );
            }
            if errors.is_empty() {
                if let Err(error) =
                    llm_ledger::mark_mirror_success(&dsn, entry.id, "mirrored").await
                {
                    tracing::warn!(
                        error = %error,
                        ledger_id = entry.id,
                        "mirror worker failed to mark ledger row as mirrored"
                    );
                }
                continue;
            }
            let reason = errors.join(" | ");
            tracing::warn!(
                ledger_id = entry.id,
                request_id = %entry.request_id,
                error = %reason,
                "mirror worker failed to mirror one or more exchanges"
            );
            if let Err(error) = llm_ledger::mark_mirror_retry(
                &dsn,
                entry.id,
                reason.as_str(),
                config.mirror_worker.max_attempts,
                config.mirror_worker.retry_backoff_seconds,
            )
            .await
            {
                tracing::warn!(
                    error = %error,
                    ledger_id = entry.id,
                    "mirror worker failed to mark mirror retry state"
                );
            }
        }
    }
    Ok(())
}

async fn validate_and_record(
    config: &GailConfig,
    client: &Client,
    dsn: &str,
    bridge: &AarnnMirrorClient,
    entry: &llm_ledger::LedgerInteraction,
    aarnn_trace: Option<&crate::models::AarnnMirrorInvocationTrace>,
    maintenance: &crate::advisor_maintenance::AdvisorMaintenance,
) -> std::result::Result<(), String> {
    if !config.comparative_validation.enabled {
        llm_ledger::mark_validation(
            dsn,
            entry.id,
            "disabled",
            None,
            config
                .comparative_validation
                .sample_interval_seconds
                .max(60),
        )
        .await
        .map_err(|error| error.to_string())?;
        return Ok(());
    }
    let Some(baseline) = entry
        .response_text
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    else {
        return Ok(());
    };
    if baseline.starts_with("<redacted chars=") {
        llm_ledger::mark_validation(
            dsn,
            entry.id,
            "skipped_no_content",
            Some("ledger response content is redacted; enable retain_content_for_validation"),
            config.comparative_validation.sample_interval_seconds,
        )
        .await
        .map_err(|error| error.to_string())?;
        return Ok(());
    }
    let prompt = entry.prompt_text.trim();
    if prompt.is_empty() || prompt.starts_with("<redacted chars=") {
        llm_ledger::mark_validation(
            dsn,
            entry.id,
            "skipped_no_content",
            Some("ledger prompt content is redacted or empty"),
            config.comparative_validation.sample_interval_seconds,
        )
        .await
        .map_err(|error| error.to_string())?;
        return Ok(());
    }
    let expected_json = entry
        .request_category
        .as_deref()
        .is_some_and(|value| value.to_ascii_lowercase().contains("json"));
    let max_tokens = entry
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("request_max_tokens"))
        .and_then(serde_json::Value::as_u64)
        .map(|value| value.clamp(1, 16_384) as u32)
        .unwrap_or(16_384);
    let temperature = entry
        .metadata
        .as_ref()
        .and_then(|metadata| metadata.get("request_temperature"))
        .and_then(serde_json::Value::as_f64)
        .map(|value| value.clamp(0.0, 2.0) as f32)
        .unwrap_or(0.2);
    let baseline_quality = response_quality(baseline, expected_json);
    let mut sampled = false;
    let mut errors = Vec::new();

    // The trained target's host may be in a planned maintenance window:
    // defer the sample (no observation, no admission penalty) and count the
    // call in flight otherwise so the window's drain waits for it.
    let (trained_target, deferred_for_maintenance) =
        trained_target_for_sampling(active_trained_target(config), maintenance);
    if let Some(((model_version, endpoint, model, api_key), _maintenance_call)) = trained_target {
        let profile = crate::config::ProviderProfile {
            name: "comparative-trained".to_string(),
            provider_type: "openai".to_string(),
            model: Some(model.clone()),
            api_key,
            base_url: Some(endpoint.clone()),
            source: Some("comparative_validation_trained".to_string()),
            ..crate::config::ProviderProfile::default()
        };
        let adapter = build_adapter(client.clone(), &profile).map_err(|error| error.to_string())?;
        let request = ProviderCompletionRequest {
            provider: "openai".to_string(),
            model: Some(model.clone()),
            api_key: profile.api_key.clone(),
            access_token: None,
            base_url: Some(endpoint.clone()),
            messages: vec![ChatMessage {
                role: "user".to_string(),
                content: MessageContent::Text(prompt.to_string()),
                ..Default::default()
            }],
            system: entry.system_prompt.clone(),
            max_tokens: Some(max_tokens),
            temperature: Some(temperature),
            timeout_seconds: Some(90),
            reasoning_effort: None,
            request_category: entry.request_category.clone(),
            workflow: Some(entry.workflow.clone()),
            role: Some(entry.role.clone()),
            min_model_size_b: None,
            strict_no_downgrade: Some(false),
            source: Some("comparative_validation".to_string()),
            request_profile: None,
            extensions: Default::default(),
        };
        sampled = true;
        match adapter.complete(&request).await {
            Ok(response) => {
                let candidate_quality = response_quality(&response.text, expected_json);
                let similarity = token_similarity(&response.text, baseline);
                let useful =
                    candidate_quality >= config.comparative_validation.minimum_candidate_quality;
                let decision = record_observation(
                    dsn,
                    &AdmissionObservation {
                        kind: "trained".to_string(),
                        endpoint,
                        model,
                        model_version,
                        useful,
                        candidate_quality,
                        baseline_quality,
                        similarity,
                        latency_ms: Some(response.latency_ms),
                        error: (!useful)
                            .then(|| "candidate response failed usefulness gate".to_string()),
                    },
                    &config.comparative_validation,
                )
                .await
                .map_err(|error| error.to_string())?;
                tracing::info!(
                    ledger_id = entry.id,
                    admitted = decision.admitted,
                    samples = decision.sample_count,
                    candidate_quality,
                    baseline_quality,
                    similarity,
                    "recorded trained-model comparative validation"
                );
            }
            Err(error) => {
                let (model_version, endpoint, model, _) = active_trained_target(config).unwrap();
                record_observation(
                    dsn,
                    &AdmissionObservation {
                        kind: "trained".to_string(),
                        endpoint,
                        model,
                        model_version,
                        useful: false,
                        candidate_quality: 0.0,
                        baseline_quality,
                        similarity: 0.0,
                        latency_ms: None,
                        error: Some(error.to_string()),
                    },
                    &config.comparative_validation,
                )
                .await
                .map_err(|error| error.to_string())?;
                errors.push(error.to_string());
            }
        }
    }

    if let Some(trace) = aarnn_trace {
        sampled = true;
        let evaluation = bridge.evaluate_candidate(trace, baseline, prompt);
        let candidate_text = trace
            .candidate
            .as_ref()
            .and_then(|candidate| candidate.reply_text.as_deref())
            .unwrap_or("");
        let useful = trace.accepted
            && trace.error.is_none()
            && trace
                .candidate
                .as_ref()
                .is_some_and(|candidate| candidate.usable)
            && response_quality(candidate_text, expected_json)
                >= config.comparative_validation.minimum_candidate_quality;
        let decision = record_observation(
            dsn,
            &AdmissionObservation {
                kind: "aarnn".to_string(),
                endpoint: trace.endpoint.clone(),
                model: bridge.response_model().to_string(),
                model_version: format!("decoder-{}", evaluation.decoder_version),
                useful,
                candidate_quality: evaluation.quality_score,
                baseline_quality,
                similarity: evaluation.agreement_score,
                latency_ms: Some(trace.latency_ms),
                error: trace.error.clone(),
            },
            &config.comparative_validation,
        )
        .await
        .map_err(|error| error.to_string())?;
        tracing::info!(
            ledger_id = entry.id,
            admitted = decision.admitted,
            samples = decision.sample_count,
            quality = evaluation.quality_score,
            similarity = evaluation.agreement_score,
            "recorded AARNN comparative validation"
        );
    }

    let status = if sampled {
        "sampled"
    } else if deferred_for_maintenance.is_some() {
        "deferred_maintenance"
    } else {
        "skipped_no_target"
    };
    if let Some(reason) = deferred_for_maintenance.as_deref()
        && !sampled
    {
        errors.push(reason.to_string());
    }
    llm_ledger::mark_validation(
        dsn,
        entry.id,
        status,
        (!errors.is_empty()).then(|| errors.join(" | ")).as_deref(),
        config.comparative_validation.sample_interval_seconds,
    )
    .await
    .map_err(|error| error.to_string())?;
    Ok(())
}

type TrainedTarget = (String, String, String, Option<String>);

/// The trained target to sample, with its in-flight guard, or why it was
/// deferred for a maintenance window.
fn trained_target_for_sampling(
    target: Option<TrainedTarget>,
    maintenance: &crate::advisor_maintenance::AdvisorMaintenance,
) -> (
    Option<(TrainedTarget, crate::advisor_maintenance::CallGuard)>,
    Option<String>,
) {
    let Some(target) = target else {
        return (None, None);
    };
    match maintenance.guard_url(&target.1) {
        Ok(guard) => (Some((target, guard)), None),
        Err(excluded) => {
            tracing::debug!(endpoint = %excluded.endpoint, "comparative validation deferred: trained target is in a maintenance window");
            (None, Some(excluded.message()))
        }
    }
}

fn active_trained_target(config: &GailConfig) -> Option<TrainedTarget> {
    let path = PathBuf::from(&config.trainer.output_root).join("active_snapshot.json");
    let raw = std::fs::read_to_string(path).ok()?;
    let pointer: serde_json::Value = serde_json::from_str(&raw).ok()?;
    let version = pointer.get("snapshot_id")?.as_str()?.trim();
    let target = pointer.get("serving_target")?.as_object()?;
    let endpoint = target.get("endpoint")?.as_str()?.trim();
    let model = target
        .get("model_alias")
        .and_then(serde_json::Value::as_str)
        .or_else(|| {
            pointer
                .get("model_alias")
                .and_then(serde_json::Value::as_str)
        })?
        .trim();
    if version.is_empty() || endpoint.is_empty() || model.is_empty() {
        return None;
    }
    let api_key = config
        .providers
        .iter()
        .find(|profile| {
            profile
                .base_url
                .as_deref()
                .is_some_and(|base| admission_endpoint_matches(base, endpoint))
                && profile
                    .api_key
                    .as_deref()
                    .is_some_and(|key| !key.trim().is_empty())
        })
        .and_then(|profile| profile.api_key.clone())
        .or_else(|| env::var("GAIL_LLAMACPP_API_KEY").ok());
    Some((
        version.to_string(),
        endpoint.to_string(),
        model.to_string(),
        api_key,
    ))
}

/// Why the worker sends a row's response to the AARNN network.
///
/// Delivery succeeds when the exchange reached the network
/// ([`mirror_delivery_error`]). An unusable reply used to count as a failed
/// delivery, on the grounds that closing the row discarded the only chance
/// to replay it. It is not the only chance: comparative validation replays
/// every answered row's response each `sample_interval_seconds`. Retrying
/// delivery as well stimulated the network with each exchange up to
/// `max_attempts` more times, on top of those samples.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputReplay {
    /// The response has not reached the network yet.
    Delivery,
    /// The response was delivered; it is sent again only to sample the
    /// network's reply for comparative validation, which is paced.
    ValidationSample,
}

fn output_replay(mirror_pending: bool, delivered_inline: bool) -> Option<OutputReplay> {
    if mirror_pending && !delivered_inline {
        Some(OutputReplay::Delivery)
    } else if mirror_pending {
        // The request path delivered it; this row's first validation sample
        // is taken on a later, paced pass instead of stimulating the network
        // with the same response twice in a row.
        None
    } else {
        Some(OutputReplay::ValidationSample)
    }
}

/// How long to wait before the next validation replay so that at least
/// `interval` separates it from the end of the previous one. Each replay
/// stimulates the shared network again, and its embodied clients pause while
/// an exchange is in flight; without this the worker replayed back to back.
fn validation_replay_wait(
    last_replay_end: Option<tokio::time::Instant>,
    now: tokio::time::Instant,
    interval: Duration,
) -> Duration {
    last_replay_end
        .map(|end| (end + interval).saturating_duration_since(now))
        .unwrap_or_default()
}

fn build_exchange(
    entry: &llm_ledger::LedgerInteraction,
    direction: AarnnMirrorDirection,
    provider: Option<&str>,
    model: Option<&str>,
    text: &str,
) -> AarnnMirrorExchange {
    AarnnMirrorExchange {
        request_id: entry.request_id.clone(),
        // Keep replay rows usable even when upstream callers omitted a stable
        // conversation id by falling back to request id.
        conversation_id: if entry.conversation_id.trim().is_empty() {
            entry.request_id.clone()
        } else {
            entry.conversation_id.clone()
        },
        workflow: entry.workflow.clone(),
        role: entry.role.clone(),
        direction,
        provider: provider.map(ToOwned::to_owned),
        model: model.map(ToOwned::to_owned),
        request_category: entry.request_category.clone(),
        system: entry.system_prompt.clone(),
        prompt_text: Some(entry.prompt_text.clone()),
        text: text.to_string(),
        message_roles: entry.message_roles.clone(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn maintenance_config() -> GailConfig {
        let mut config = GailConfig::default();
        config.providers = vec![crate::config::ProviderProfile {
            name: "LlamaCppSM01".to_string(),
            provider_type: "openai".to_string(),
            base_url: Some("http://advisor-a.example:18080/v1".to_string()),
            ..crate::config::ProviderProfile::default()
        }];
        config.advisor_maintenance.allowed_endpoints = vec!["LlamaCppSM01".to_string()];
        config
    }

    #[tokio::test]
    async fn a_trained_target_on_a_host_in_maintenance_is_deferred_not_sampled() {
        use crate::advisor_maintenance::{
            AdvisorMaintenance, WindowState, is_maintenance_error, test_window,
        };
        let registry = AdvisorMaintenance::memory(&maintenance_config(), "mirror-worker");
        registry.sync_once(false).await.expect("sync");
        let target = |host: &str| {
            Some((
                "snapshot-1".to_string(),
                format!("http://{host}:18081/v1"),
                "gail-inhouse:latest".to_string(),
                None,
            ))
        };
        let (sampled, deferred) =
            trained_target_for_sampling(target("advisor-a.example"), &registry);
        assert!(sampled.is_some() && deferred.is_none());
        assert_eq!(
            registry.local_in_flight("LlamaCppSM01"),
            1,
            "the sample counts for a drain"
        );
        drop(sampled);
        assert_eq!(registry.local_in_flight("LlamaCppSM01"), 0);

        registry.memory_put_window(test_window("w1", "LlamaCppSM01", WindowState::Absent));
        registry.sync_once(false).await.expect("sync");
        let (sampled, deferred) =
            trained_target_for_sampling(target("advisor-a.example"), &registry);
        assert!(sampled.is_none(), "never sampled while held out");
        assert!(deferred.is_some_and(|reason| is_maintenance_error(&reason)));
        let (elsewhere, _) = trained_target_for_sampling(target("advisor-b.example"), &registry);
        assert!(elsewhere.is_some(), "other hosts are still sampled");
    }
    use crate::{
        aarnn_bridge::inline_delivery_metadata,
        models::{AarnnMirrorCandidate, AarnnMirrorInvocationTrace, AarnnMirrorStimulus},
    };

    fn trace(accepted: bool, usable_reply: bool) -> AarnnMirrorInvocationTrace {
        AarnnMirrorInvocationTrace {
            direction: AarnnMirrorDirection::Output,
            request_category: None,
            accepted,
            endpoint: "http://aarnn-control-api:8080".to_string(),
            latency_ms: 5,
            text_chars: 4,
            spike_count: 2,
            candidate: Some(AarnnMirrorCandidate {
                usable: usable_reply,
                reply_text: usable_reply.then(|| "reply".to_string()),
                source: Some("network_output_unavailable".to_string()),
                ..AarnnMirrorCandidate::default()
            }),
            stimulation: Some(AarnnMirrorStimulus {
                attempted: true,
                accepted_batches: 1,
                ..AarnnMirrorStimulus::default()
            }),
            error: None,
        }
    }

    #[test]
    fn an_unusable_reply_is_still_a_delivered_exchange() {
        assert_eq!(mirror_delivery_error(&trace(true, false)), None);
        assert_eq!(mirror_delivery_error(&trace(true, true)), None);
        assert!(mirror_delivery_error(&trace(false, true)).is_some());
        let mut failed = trace(true, false);
        failed.stimulation.as_mut().expect("stimulation").error =
            Some("stream_spikes timed out".to_string());
        assert!(
            mirror_delivery_error(&failed)
                .expect("stimulation failure is a delivery failure")
                .contains("stream_spikes timed out")
        );
        failed.stimulation = None;
        failed.error = Some("connect failed".to_string());
        assert!(mirror_delivery_error(&failed).is_some());
    }

    #[test]
    fn directions_delivered_inline_are_not_delivered_again() {
        let delivered = trace(true, false);
        let mut undelivered = trace(false, false);
        undelivered.direction = AarnnMirrorDirection::Input;
        let metadata = serde_json::json!({
            "source": "direct_complete",
            (crate::aarnn_bridge::INLINE_DELIVERY_METADATA_KEY):
                inline_delivery_metadata(Some(&undelivered), Some(&delivered)),
        });
        assert!(!inline_delivered(
            Some(&metadata),
            AarnnMirrorDirection::Input
        ));
        assert!(inline_delivered(
            Some(&metadata),
            AarnnMirrorDirection::Output
        ));
        // Rows written before the request path recorded delivery, or without
        // a mirror trace, are delivered by the worker as before.
        let legacy = serde_json::json!({ "source": "direct_complete" });
        assert!(!inline_delivered(
            Some(&legacy),
            AarnnMirrorDirection::Output
        ));
        assert!(!inline_delivered(None, AarnnMirrorDirection::Input));

        assert_eq!(output_replay(true, false), Some(OutputReplay::Delivery));
        assert_eq!(output_replay(true, true), None);
        assert_eq!(
            output_replay(false, true),
            Some(OutputReplay::ValidationSample)
        );
        assert_eq!(
            output_replay(false, false),
            Some(OutputReplay::ValidationSample)
        );
    }

    #[test]
    fn validation_replays_are_paced_from_the_end_of_the_previous_one() {
        let now = tokio::time::Instant::now();
        let interval = Duration::from_secs(30);
        assert_eq!(
            validation_replay_wait(None, now, interval),
            Duration::ZERO,
            "the first replay is not delayed"
        );
        assert_eq!(
            validation_replay_wait(Some(now - Duration::from_secs(10)), now, interval),
            Duration::from_secs(20)
        );
        assert_eq!(
            validation_replay_wait(Some(now - Duration::from_secs(45)), now, interval),
            Duration::ZERO
        );
        assert_eq!(
            validation_replay_wait(Some(now), now, Duration::ZERO),
            Duration::ZERO,
            "0 disables pacing"
        );
    }

    #[test]
    fn validation_replay_interval_defaults_to_thirty_seconds() {
        let config = crate::config::MirrorWorkerConfig::default();
        assert_eq!(config.validation_replay_interval_ms, 30_000);
    }
}
