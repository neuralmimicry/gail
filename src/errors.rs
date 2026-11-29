use std::borrow::Cow;

use axum::{
    Json,
    response::{IntoResponse, Response},
};
use http::{HeaderValue, StatusCode, header::RETRY_AFTER};
use serde::Serialize;

#[derive(Debug, thiserror::Error)]
pub enum GailError {
    #[error("{0}")]
    BadRequest(Cow<'static, str>),
    #[error("unauthorized")]
    Unauthorized,
    #[error("{0}")]
    NotFound(Cow<'static, str>),
    #[error("{0}")]
    InvalidConfig(Cow<'static, str>),
    #[error("multipart error: {0}")]
    Multipart(String),
    #[error("{provider} upstream error: {message}")]
    Upstream {
        provider: String,
        message: String,
        status: Option<StatusCode>,
        quota: bool,
        timeout: bool,
        /// Seconds the client should wait before retrying. When set, the
        /// response carries a `Retry-After` header and a
        /// `retry_after_seconds` body field.
        retry_after_seconds: Option<u64>,
    },
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    Json(#[from] serde_json::Error),
    #[error(transparent)]
    Yaml(#[from] serde_yaml::Error),
    #[error(transparent)]
    Reqwest(#[from] reqwest::Error),
}

pub type Result<T> = std::result::Result<T, GailError>;

#[derive(Debug, Serialize)]
struct ErrorBody<'a> {
    error: &'a str,
    message: String,
    provider: Option<&'a str>,
    quota: bool,
    timeout: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    retry_after_seconds: Option<u64>,
}

impl GailError {
    pub fn bad_request(message: impl Into<Cow<'static, str>>) -> Self {
        Self::BadRequest(message.into())
    }

    pub fn invalid_config(message: impl Into<Cow<'static, str>>) -> Self {
        Self::InvalidConfig(message.into())
    }

    pub fn not_found(message: impl Into<Cow<'static, str>>) -> Self {
        Self::NotFound(message.into())
    }

    pub fn unauthorized() -> Self {
        Self::Unauthorized
    }

    pub fn upstream(
        provider: impl Into<String>,
        status: Option<StatusCode>,
        message: impl Into<String>,
    ) -> Self {
        let message = message.into();
        let quota =
            status == Some(StatusCode::TOO_MANY_REQUESTS) || message_indicates_quota(&message);
        let lowered = message.to_ascii_lowercase();
        let timeout = lowered.contains("timeout") || lowered.contains("timed out");
        Self::Upstream {
            provider: provider.into(),
            message,
            status,
            quota,
            timeout,
            retry_after_seconds: None,
        }
    }

    /// Attach a retry hint to an upstream error. Other variants are
    /// returned unchanged.
    pub fn with_retry_after_seconds(mut self, seconds: u64) -> Self {
        if let Self::Upstream {
            retry_after_seconds,
            ..
        } = &mut self
        {
            *retry_after_seconds = Some(seconds);
        }
        self
    }

    pub fn retry_after_seconds(&self) -> Option<u64> {
        match self {
            Self::Upstream {
                retry_after_seconds,
                ..
            } => *retry_after_seconds,
            _ => None,
        }
    }

    pub fn is_quota(&self) -> bool {
        matches!(self, Self::Upstream { quota: true, .. })
    }

    pub fn is_timeout(&self) -> bool {
        matches!(self, Self::Upstream { timeout: true, .. })
            || matches!(self, Self::Reqwest(err) if err.is_timeout())
    }

    fn status_code(&self) -> StatusCode {
        match self {
            Self::BadRequest(_) | Self::Multipart(_) => StatusCode::BAD_REQUEST,
            Self::Unauthorized => StatusCode::UNAUTHORIZED,
            Self::NotFound(_) => StatusCode::NOT_FOUND,
            Self::InvalidConfig(_) => StatusCode::INTERNAL_SERVER_ERROR,
            Self::Upstream { quota: true, .. } => StatusCode::TOO_MANY_REQUESTS,
            Self::Upstream { timeout: true, .. } => StatusCode::GATEWAY_TIMEOUT,
            Self::Upstream {
                status: Some(status),
                ..
            } => *status,
            Self::Upstream { .. } => StatusCode::BAD_GATEWAY,
            Self::Io(_) | Self::Json(_) | Self::Yaml(_) | Self::Reqwest(_) => {
                StatusCode::INTERNAL_SERVER_ERROR
            }
        }
    }
}

pub fn message_indicates_quota(message: &str) -> bool {
    let lowered = message.to_ascii_lowercase();
    let compact = lowered
        .chars()
        .filter(|char| !char.is_ascii_whitespace())
        .collect::<String>();
    lowered.contains("quota")
        || lowered.contains("rate limit")
        || lowered.contains("rate_limit")
        || lowered.contains("too many requests")
        || compact.contains("status\":429")
        || compact.contains("status:429")
        || lowered.contains("status 429")
        || lowered.contains("http 429")
}

impl IntoResponse for GailError {
    fn into_response(self) -> Response {
        let status = self.status_code();
        let body = match &self {
            Self::Unauthorized => ErrorBody {
                error: "unauthorized",
                message: self.to_string(),
                provider: None,
                quota: false,
                timeout: false,
                retry_after_seconds: None,
            },
            Self::Upstream {
                provider,
                message,
                quota,
                timeout,
                retry_after_seconds,
                ..
            } => ErrorBody {
                error: "upstream_error",
                message: message.clone(),
                provider: Some(provider.as_str()),
                quota: *quota,
                timeout: *timeout,
                retry_after_seconds: *retry_after_seconds,
            },
            Self::BadRequest(message) | Self::NotFound(message) | Self::InvalidConfig(message) => {
                ErrorBody {
                    error: "request_error",
                    message: message.to_string(),
                    provider: None,
                    quota: false,
                    timeout: false,
                    retry_after_seconds: None,
                }
            }
            Self::Multipart(message) => ErrorBody {
                error: "multipart_error",
                message: message.clone(),
                provider: None,
                quota: false,
                timeout: false,
                retry_after_seconds: None,
            },
            _ => ErrorBody {
                error: "internal_error",
                message: self.to_string(),
                provider: None,
                quota: false,
                timeout: false,
                retry_after_seconds: None,
            },
        };
        let retry_after = self.retry_after_seconds();
        let mut response = (status, Json(body)).into_response();
        if let Some(seconds) = retry_after {
            response
                .headers_mut()
                .insert(RETRY_AFTER, HeaderValue::from(seconds));
        }
        response
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn upstream_detects_nested_too_many_requests_as_quota() {
        let error = GailError::upstream(
            "gail",
            None,
            r#"nvidia upstream error: {"status":429,"title":"Too Many Requests"}"#,
        );
        assert!(error.is_quota());
        assert!(message_indicates_quota(r#"{"status": 429}"#));
        assert!(message_indicates_quota("HTTP 429 from upstream"));
        assert!(message_indicates_quota("rate_limit_exceeded"));
    }

    #[tokio::test]
    async fn upstream_retry_hint_sets_retry_after_header_and_body_field() {
        let response = GailError::upstream(
            "gail",
            Some(StatusCode::SERVICE_UNAVAILABLE),
            "all suitable providers are currently in adaptive backoff",
        )
        .with_retry_after_seconds(17)
        .into_response();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            response
                .headers()
                .get(RETRY_AFTER)
                .and_then(|value| value.to_str().ok()),
            Some("17")
        );
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        assert_eq!(body["retry_after_seconds"], 17);
        assert_eq!(body["error"], "upstream_error");

        // Errors without a hint keep the previous response shape.
        let response = GailError::upstream("gail", None, "bad gateway").into_response();
        assert!(response.headers().get(RETRY_AFTER).is_none());
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body");
        let body: serde_json::Value = serde_json::from_slice(&bytes).expect("json");
        assert!(body.get("retry_after_seconds").is_none());
    }
}
