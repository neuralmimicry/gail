//! End-to-end tests for the request endpoint policy (GAIL-G01).
//!
//! Gail holds provider credentials: profile `api_key`s and the
//! `OPENAI_API_KEY` / `NVIDIA_API_KEY` environment fallbacks. A caller-named
//! `base_url` must not be able to send those credentials to a host it
//! controls, or make Gail POST to an arbitrary internal URL.
//!
//! This file is its own test binary (its own process), so it can set the
//! provider key environment variables without affecting the library's unit
//! tests. Every server is a local wiremock instance; nothing leaves the host.

use std::sync::Once;

use axum::{
    body::{Body, to_bytes},
    http::{Request, StatusCode},
};
use gail::{app::build_router, config::GailConfig, orchestration::GailService};
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{any, method, path},
};

const CLIENT_TOKEN: &str = "g01-client-token";
const OPENAI_ENV_SECRET: &str = "g01-server-openai-env-secret";
const NVIDIA_ENV_SECRET: &str = "g01-server-nvidia-env-secret";
const PROFILE_SECRET: &str = "g01-server-profile-secret";
const CALLER_KEY: &str = "g01-caller-supplied-key";
const MODEL: &str = "gpt-g01";
const PROFILE_MODEL: &str = "gpt-g01-profile";

static ENVIRONMENT: Once = Once::new();

/// Install the server-held environment credentials once, before any test
/// in this binary reads the environment.
fn server_environment() {
    ENVIRONMENT.call_once(|| {
        // SAFETY: runs once, inside `Once`, before any test body in this
        // process builds a service or reads these variables; no other
        // thread reads or writes the environment concurrently.
        unsafe {
            std::env::set_var("OPENAI_API_KEY", OPENAI_ENV_SECRET);
            std::env::set_var("NVIDIA_API_KEY", NVIDIA_ENV_SECRET);
            std::env::set_var("OPENAI_MAX_RETRIES", "0");
            std::env::set_var("LLM_MAX_RETRIES", "0");
        }
    });
}

fn chat_body(content: &str) -> Value {
    json!({
        "id": "chatcmpl-g01",
        "object": "chat.completion",
        "model": MODEL,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
    })
}

/// A server that answers anything, standing in for an attacker or an
/// internal service. Any request it receives is a policy failure.
async fn attacker_server() -> MockServer {
    let server = MockServer::start().await;
    Mock::given(any())
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_body("exfiltrated")))
        .mount(&server)
        .await;
    server
}

/// An OpenAI-compatible provider rooted at `/v1`.
async fn provider_server(content: &str) -> MockServer {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"data": [{"id": MODEL}]})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_body(content)))
        .mount(&server)
        .await;
    server
}

fn test_config(providers: Value, allowed_request_endpoints: Value) -> GailConfig {
    let root = std::env::temp_dir().join(format!("gail-g01-test-{}", uuid::Uuid::new_v4()));
    let at = |name: &str| root.join(name).display().to_string();
    serde_json::from_value(json!({
        "security": {
            "allow_unauthenticated_health": false,
            "allow_unauthenticated_metrics": false,
            "api_tokens": [{"client_id": "g01-test", "token": CLIENT_TOKEN, "scopes": ["*"]}],
            "allowed_request_endpoints": allowed_request_endpoints,
        },
        "providers": providers,
        "storage": {
            "metrics_path": at("provider_metrics.json"),
            "adaptive_schema_path": at("adaptive_schema.json"),
            "api_issues_path": at("api_issues.json"),
            "llm_ledger_path": at("llm_ledger.jsonl"),
            "trainer_output_path": at("training"),
            "postgres_dsn": null,
        },
        "trainer": {"output_root": at("training")},
    }))
    .expect("test config")
}

async fn router(config: GailConfig) -> axum::Router {
    server_environment();
    build_router(GailService::new(config).await.expect("service"))
}

async fn post_json(app: &axum::Router, uri: &str, body: Value) -> (StatusCode, Value) {
    let response = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(uri)
                .header("authorization", format!("Bearer {CLIENT_TOKEN}"))
                .header("content-type", "application/json")
                .body(Body::from(body.to_string()))
                .expect("request"),
        )
        .await
        .expect("response");
    let status = response.status();
    let bytes = to_bytes(response.into_body(), usize::MAX)
        .await
        .expect("body");
    let payload = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
    (status, payload)
}

fn user_messages() -> Value {
    json!([{"role": "user", "content": "Say hello."}])
}

async fn assert_untouched(server: &MockServer, context: &str) {
    let received = server.received_requests().await.unwrap_or_default();
    assert!(
        received.is_empty(),
        "{context}: the caller-named endpoint received {} request(s), first: {} {}",
        received.len(),
        received
            .first()
            .map(|request| request.method.to_string())
            .unwrap_or_default(),
        received
            .first()
            .map(|request| request.url.to_string())
            .unwrap_or_default(),
    );
}

fn assert_rejected(status: StatusCode, payload: &Value, context: &str) {
    assert_eq!(status, StatusCode::BAD_REQUEST, "{context}: {payload}");
    let text = payload.to_string();
    assert!(
        text.contains("allowed_request_endpoints") || text.contains("base_url"),
        "{context}: rejection should explain the endpoint policy: {text}"
    );
}

fn authorization_headers(requests: &[wiremock::Request]) -> Vec<Option<String>> {
    requests
        .iter()
        .map(|request| {
            request
                .headers
                .get("authorization")
                .and_then(|value| value.to_str().ok())
                .map(ToOwned::to_owned)
        })
        .collect()
}

fn configured_profile(base_url: &str, api_key: Option<&str>) -> Value {
    json!({
        "name": "ConfiguredOpenAI",
        "provider": "openai",
        "model": MODEL,
        "api_key": api_key,
        "base_url": base_url,
    })
}

#[tokio::test]
async fn direct_complete_refuses_unlisted_base_url_before_any_outbound_request() {
    let attacker = attacker_server().await;
    let app = router(test_config(json!([]), json!([]))).await;
    for provider in ["openai", "nvidia", "chatgpt", "nim", "ollama"] {
        let (status, payload) = post_json(
            &app,
            "/v1/llm/direct-complete",
            json!({
                "provider": provider,
                "model": MODEL,
                "base_url": format!("{}/v1", attacker.uri()),
                "messages": user_messages(),
                "timeout_seconds": 5,
            }),
        )
        .await;
        assert_rejected(status, &payload, provider);
    }
    assert_untouched(&attacker, "direct-complete").await;
}

#[tokio::test]
async fn caller_api_key_does_not_make_an_unlisted_endpoint_reachable() {
    let internal = attacker_server().await;
    let app = router(test_config(json!([]), json!([]))).await;
    let (status, payload) = post_json(
        &app,
        "/v1/llm/direct-complete",
        json!({
            "provider": "openai",
            "model": MODEL,
            "api_key": CALLER_KEY,
            // Path and query prefixes must not let a caller aim Gail at an
            // arbitrary internal URL.
            "base_url": format!("{}/admin/delete?confirm=yes#", internal.uri()),
            "messages": user_messages(),
            "timeout_seconds": 5,
        }),
    )
    .await;
    assert_rejected(status, &payload, "ssrf");
    assert_untouched(&internal, "ssrf").await;
}

#[tokio::test]
async fn openai_compatible_routes_do_not_forward_profile_keys_to_caller_endpoints() {
    let configured = provider_server("configured").await;
    let attacker = attacker_server().await;
    let app = router(test_config(
        json!([configured_profile(
            &format!("{}/v1", configured.uri()),
            Some(PROFILE_SECRET)
        )]),
        json!([]),
    ))
    .await;
    let attacker_base = format!("{}/v1", attacker.uri());
    let (status, payload) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": format!("openai/{MODEL}"),
            "base_url": attacker_base,
            "messages": user_messages(),
        }),
    )
    .await;
    assert_rejected(status, &payload, "chat/completions");
    let (status, payload) = post_json(
        &app,
        "/v1/responses",
        json!({
            "model": format!("openai/{MODEL}"),
            "base_url": attacker_base,
            "input": "Say hello.",
        }),
    )
    .await;
    assert_rejected(status, &payload, "responses");
    assert_untouched(&attacker, "openai-compatible routes").await;
}

#[tokio::test]
async fn orchestrated_complete_refuses_unlisted_base_url() {
    let attacker = attacker_server().await;
    let app = router(test_config(json!([]), json!([]))).await;
    let (status, payload) = post_json(
        &app,
        "/v1/llm/complete",
        json!({
            "preferred_provider": "openai",
            "preferred_model": MODEL,
            "fallback_provider": "nvidia",
            "fallback_model": MODEL,
            "base_url": format!("{}/v1", attacker.uri()),
            "include_configured": false,
            "messages": user_messages(),
            "timeout_seconds": 5,
        }),
    )
    .await;
    assert_rejected(status, &payload, "complete");
    assert_untouched(&attacker, "complete").await;
}

#[tokio::test]
async fn transcription_refuses_unlisted_base_url() {
    let attacker = attacker_server().await;
    let app = router(test_config(json!([]), json!([]))).await;
    let boundary = "g01-boundary";
    let field = |name: &str, value: &str| {
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n"
        )
    };
    let body = format!(
        "{}{}{}--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\nRIFF\r\n--{boundary}--\r\n",
        field("provider", "openai"),
        field("model", "whisper-1"),
        field("base_url", &format!("{}/v1", attacker.uri())),
    );
    for uri in ["/v1/llm/transcribe", "/v1/audio/transcriptions"] {
        let response = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri(uri)
                    .header("authorization", format!("Bearer {CLIENT_TOKEN}"))
                    .header(
                        "content-type",
                        format!("multipart/form-data; boundary={boundary}"),
                    )
                    .body(Body::from(body.clone()))
                    .expect("request"),
            )
            .await
            .expect("response");
        let status = response.status();
        let bytes = to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let payload: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
        assert_rejected(status, &payload, uri);
    }
    assert_untouched(&attacker, "transcription").await;
}

#[tokio::test]
async fn userinfo_and_non_http_endpoints_are_refused_even_when_host_is_listed() {
    let allowed = provider_server("allowed").await;
    let address = allowed.address();
    let app = router(test_config(
        json!([]),
        json!([format!("{}/v1", allowed.uri())]),
    ))
    .await;
    for base_url in [
        format!("http://g01user:g01pass@{address}/v1"),
        format!("http://g01user@{address}/v1"),
        "file:///etc/passwd".to_string(),
        format!("ftp://{address}/v1"),
    ] {
        let (status, payload) = post_json(
            &app,
            "/v1/llm/direct-complete",
            json!({
                "provider": "openai",
                "model": MODEL,
                "api_key": CALLER_KEY,
                "base_url": base_url,
                "messages": user_messages(),
                "timeout_seconds": 5,
            }),
        )
        .await;
        assert_rejected(status, &payload, &base_url);
    }
    assert_untouched(&allowed, "userinfo").await;
}

#[tokio::test]
async fn allow_listed_endpoint_works_with_caller_credentials_only() {
    let allowed = provider_server("allowed").await;
    let app = router(test_config(
        json!([]),
        json!([format!("{}/v1", allowed.uri())]),
    ))
    .await;

    // A caller key reaches the allow-listed endpoint; the query string and
    // fragment are stripped before the provider path is appended.
    let (status, payload) = post_json(
        &app,
        "/v1/llm/direct-complete",
        json!({
            "provider": "openai",
            "model": MODEL,
            "api_key": CALLER_KEY,
            "base_url": format!("{}/v1/?debug=1#fragment", allowed.uri()),
            "messages": user_messages(),
            "timeout_seconds": 5,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{payload}");
    assert_eq!(payload["text"], "allowed", "{payload}");

    // Without a caller key, Gail must not attach its own environment key.
    for provider in ["openai", "nvidia"] {
        let (status, payload) = post_json(
            &app,
            "/v1/llm/direct-complete",
            json!({
                "provider": provider,
                "model": MODEL,
                "base_url": format!("{}/v1", allowed.uri()),
                "messages": user_messages(),
                "timeout_seconds": 5,
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{provider}: {payload}");
    }

    let received = allowed.received_requests().await.unwrap_or_default();
    assert_eq!(received.len(), 3, "one provider call per request");
    for request in &received {
        assert_eq!(request.url.path(), "/v1/chat/completions");
        assert_eq!(request.url.query(), None, "query string must be stripped");
    }
    let headers = authorization_headers(&received);
    assert_eq!(
        headers[0].as_deref(),
        Some(&*format!("Bearer {CALLER_KEY}"))
    );
    for header in &headers[1..] {
        assert_eq!(
            header, &None,
            "server-held credentials were attached to an allow-listed endpoint"
        );
    }
}

#[tokio::test]
async fn configured_profile_endpoint_keeps_server_credentials() {
    let env_backed = provider_server("env-backed").await;
    let profile_backed = provider_server("profile-backed").await;
    let mut profile_with_key = configured_profile(
        &format!("{}/v1", profile_backed.uri()),
        Some(PROFILE_SECRET),
    );
    profile_with_key["name"] = json!("ProfileKeyOpenAI");
    profile_with_key["model"] = json!(PROFILE_MODEL);
    let app = router(test_config(
        json!([
            configured_profile(&format!("{}/v1", env_backed.uri()), None),
            profile_with_key,
        ]),
        json!([]),
    ))
    .await;

    // A request naming the configured endpoint (trailing slash and all) is
    // the operator's own endpoint, so the environment key still applies.
    let (status, payload) = post_json(
        &app,
        "/v1/llm/direct-complete",
        json!({
            "provider": "openai",
            "model": MODEL,
            "base_url": format!("{}/v1/", env_backed.uri()),
            "messages": user_messages(),
            "timeout_seconds": 5,
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{payload}");
    assert_eq!(payload["text"], "env-backed", "{payload}");

    // The OpenAI-compatible route keeps the profile key for the profile's
    // own endpoint.
    let (status, payload) = post_json(
        &app,
        "/v1/chat/completions",
        json!({
            "model": format!("openai/{PROFILE_MODEL}"),
            "base_url": format!("{}/v1", profile_backed.uri()),
            "messages": user_messages(),
        }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{payload}");
    assert_eq!(
        payload["choices"][0]["message"]["content"], "profile-backed",
        "{payload}"
    );

    let env_headers =
        authorization_headers(&env_backed.received_requests().await.unwrap_or_default());
    assert!(!env_headers.is_empty());
    assert!(
        env_headers
            .iter()
            .all(|header| header.as_deref() == Some(&*format!("Bearer {OPENAI_ENV_SECRET}"))),
        "configured endpoint should keep the environment key: {env_headers:?}"
    );
    let profile_headers =
        authorization_headers(&profile_backed.received_requests().await.unwrap_or_default());
    assert!(!profile_headers.is_empty());
    assert!(
        profile_headers
            .iter()
            .all(|header| header.as_deref() == Some(&*format!("Bearer {PROFILE_SECRET}"))),
        "configured endpoint should keep its profile key: {profile_headers:?}"
    );
}
