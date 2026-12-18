//! Admission policy for provider endpoints named by API callers (GAIL-G01).
//!
//! Several LLM routes accept a caller-supplied `base_url` that overrides
//! where Gail sends the provider call: `/v1/llm/complete`,
//! `/v1/llm/direct-complete`, the OpenAI-compatible `/v1/chat/completions`
//! and `/v1/responses`, and the `/v1/llm/transcribe` and
//! `/v1/audio/transcriptions` multipart routes. Gail holds provider
//! credentials (profile `api_key`s and the `OPENAI_API_KEY`/`NVIDIA_API_KEY`
//! environment fallbacks). An unrestricted `base_url` would let any `llm`
//! client send those credentials to a host it controls, or use Gail to POST
//! to any internal URL.
//!
//! A request endpoint is admitted only when it is one of these:
//!
//! * exactly a configured provider endpoint: a `providers[].base_url`, the
//!   implicit Ollama local fallback, or a provider's built-in default
//!   (`https://api.openai.com/v1`, `https://integrate.api.nvidia.com/v1`,
//!   `https://api.anthropic.com`);
//! * under an entry of `security.allowed_request_endpoints`. The scheme,
//!   host and port must be equal, and the path must equal the entry's path or
//!   sit below it on a `/` segment boundary.
//!
//! Anything else is refused with HTTP 400 before any outbound request.
//!
//! Admitted URLs are normalised before use. A scheme-less `host:port` means
//! `http://host:port`. Scheme and host are lower-cased and default ports
//! made explicit for comparison. Dot segments are resolved, and trailing
//! slashes, query strings and fragments are dropped. URLs with user
//! credentials (`user:pass@`), schemes other than `http`/`https`, or
//! percent-encoded `/`, `\` or `.` in the path are refused.
//!
//! Server-held credentials may be attached only when the endpoint is a
//! configured endpoint **for the same provider type**. An allow-listed
//! endpoint gets only the credentials the caller sent. See
//! [`RequestEndpointPolicy::server_credentials_allowed`] and
//! `ProviderProfile::caller_endpoint`.

use std::fmt;

use url::Url;

use crate::{
    config::GailConfig,
    errors::{GailError, Result},
    providers::{
        anthropic::ANTHROPIC_DEFAULT_BASE_URL,
        normalize_provider_type,
        openai::{NVIDIA_DEFAULT_BASE_URL, OPENAI_DEFAULT_BASE_URL},
    },
};

/// A provider endpoint reduced to the parts Gail compares: scheme, host,
/// effective port and path (without trailing slash, query or fragment).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointUrl {
    scheme: String,
    host: String,
    port: u16,
    path: String,
}

/// Why a URL is not usable as a provider endpoint. The message never echoes
/// the raw input, which may carry credentials in userinfo or the query.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EndpointError(&'static str);

impl fmt::Display for EndpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl EndpointUrl {
    /// Parse and normalise a provider base URL. See the module docs for the
    /// rules.
    pub fn parse(raw: &str) -> std::result::Result<Self, EndpointError> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err(EndpointError("endpoint is empty"));
        }
        // Match the adapters, which treat a scheme-less value as plain HTTP.
        let with_scheme = if trimmed.contains("://") {
            trimmed.to_string()
        } else {
            format!("http://{trimmed}")
        };
        let url =
            Url::parse(&with_scheme).map_err(|_| EndpointError("endpoint is not a valid URL"))?;
        let scheme = url.scheme().to_ascii_lowercase();
        if !matches!(scheme.as_str(), "http" | "https") {
            return Err(EndpointError("endpoint scheme must be http or https"));
        }
        if !url.username().is_empty() || url.password().is_some() {
            return Err(EndpointError("endpoint must not contain user credentials"));
        }
        let host = url
            .host_str()
            .filter(|host| !host.is_empty())
            .ok_or(EndpointError("endpoint has no host"))?
            .to_ascii_lowercase();
        let port = url
            .port_or_known_default()
            .ok_or(EndpointError("endpoint has no port"))?;
        // `Url` already resolves `.`/`..` segments, including `%2e` forms.
        // Encoded separators survive parsing and some servers decode them
        // later, which would step outside an allow-listed path prefix.
        let lowered_path = url.path().to_ascii_lowercase();
        if ["%2f", "%5c", "%2e"]
            .iter()
            .any(|encoded| lowered_path.contains(encoded))
        {
            return Err(EndpointError(
                "endpoint path must not contain percent-encoded '/', '\\' or '.'",
            ));
        }
        let path = url.path().trim_end_matches('/').to_string();
        Ok(Self {
            scheme,
            host,
            port,
            path,
        })
    }

    /// The canonical base URL: default ports omitted, no trailing slash,
    /// query or fragment.
    pub fn as_base_url(&self) -> String {
        let default_port = match self.scheme.as_str() {
            "https" => 443,
            _ => 80,
        };
        if self.port == default_port {
            format!("{}://{}{}", self.scheme, self.host, self.path)
        } else {
            format!("{}://{}:{}{}", self.scheme, self.host, self.port, self.path)
        }
    }

    /// `scheme://host:port`, used to key per-host state such as limiters.
    pub fn origin_key(&self) -> String {
        format!("{}://{}:{}", self.scheme, self.host, self.port)
    }

    /// True when `other` is this endpoint or below it on a segment boundary.
    pub fn covers(&self, other: &EndpointUrl) -> bool {
        self.scheme == other.scheme
            && self.host == other.host
            && self.port == other.port
            && (self.path.is_empty()
                || other.path == self.path
                || other
                    .path
                    .strip_prefix(self.path.as_str())
                    .is_some_and(|rest| rest.starts_with('/')))
    }
}

/// True when two base URLs name the same endpoint after normalisation.
/// Unparseable values compare by their trimmed text.
pub fn same_endpoint(left: &str, right: &str) -> bool {
    match (EndpointUrl::parse(left), EndpointUrl::parse(right)) {
        (Ok(left), Ok(right)) => left == right,
        _ => left.trim().trim_end_matches('/') == right.trim().trim_end_matches('/'),
    }
}

/// Values callers send to mean "no endpoint override".
fn is_unset(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.is_empty()
        || matches!(
            trimmed.to_ascii_lowercase().as_str(),
            "none" | "null" | "nil" | "undefined"
        )
}

#[derive(Clone, Debug)]
struct ConfiguredEndpoint {
    provider_type: String,
    /// `None` when the configured value does not pass [`EndpointUrl::parse`]
    /// (for example it embeds credentials). Such an endpoint can still be
    /// named by its exact configured spelling, which internal callers such
    /// as the trading advisor pass through verbatim.
    endpoint: Option<EndpointUrl>,
    /// The configured spelling, reused so admitted requests keep the same
    /// endpoint identity (metrics, load tracking, admission records).
    base_url: String,
}

impl ConfiguredEndpoint {
    fn matches(&self, raw: &str, endpoint: Option<&EndpointUrl>) -> bool {
        trim_base(raw) == self.base_url
            || endpoint.is_some_and(|endpoint| self.endpoint.as_ref() == Some(endpoint))
    }
}

fn trim_base(raw: &str) -> &str {
    raw.trim().trim_end_matches('/')
}

/// Endpoints a request may name, built once from the configuration.
#[derive(Clone, Debug, Default)]
pub struct RequestEndpointPolicy {
    configured: Vec<ConfiguredEndpoint>,
    allowed: Vec<EndpointUrl>,
}

impl RequestEndpointPolicy {
    /// Build the policy from provider profiles, the built-in provider
    /// defaults, the implicit Ollama fallback endpoint and
    /// `security.allowed_request_endpoints`.
    ///
    /// An invalid allow-list entry is a configuration error, so a typo
    /// cannot silently widen or disable the list.
    pub fn from_config(config: &GailConfig, ollama_fallback_base_url: &str) -> Result<Self> {
        let mut configured = Vec::new();
        let mut add = |provider_type: &str, base_url: &str| {
            let endpoint = EndpointUrl::parse(base_url)
                .inspect_err(|error| {
                    tracing::warn!(
                        provider_type,
                        error = %error,
                        "provider base_url can be named by requests only by its exact configured spelling"
                    )
                })
                .ok();
            configured.push(ConfiguredEndpoint {
                provider_type: normalize_provider_type(provider_type),
                endpoint,
                base_url: trim_base(base_url).to_string(),
            });
        };
        for profile in &config.providers {
            if let Some(base_url) = profile.base_url.as_deref().filter(|value| !is_unset(value)) {
                add(profile.provider_type.as_str(), base_url);
            }
        }
        add("openai", OPENAI_DEFAULT_BASE_URL);
        add("nvidia", NVIDIA_DEFAULT_BASE_URL);
        add("anthropic", ANTHROPIC_DEFAULT_BASE_URL);
        add("ollama", ollama_fallback_base_url);

        let mut allowed = Vec::new();
        for entry in &config.security.allowed_request_endpoints {
            if is_unset(entry) {
                continue;
            }
            let endpoint = EndpointUrl::parse(entry).map_err(|error| {
                GailError::invalid_config(format!(
                    "security.allowed_request_endpoints entry is invalid: {error}"
                ))
            })?;
            let lowered = entry.to_ascii_lowercase();
            if entry.contains('?') || entry.contains('#') || lowered.contains('@') {
                return Err(GailError::invalid_config(
                    "security.allowed_request_endpoints entries must not contain a query, fragment or user credentials",
                ));
            }
            allowed.push(endpoint);
        }
        Ok(Self {
            configured,
            allowed,
        })
    }

    /// Number of allow-list entries, for startup logging.
    pub fn allowed_len(&self) -> usize {
        self.allowed.len()
    }

    /// Admit or refuse a caller-supplied base URL.
    ///
    /// Returns `Ok(None)` when the caller did not name an endpoint, and
    /// `Ok(Some(base_url))` with the URL to use when the endpoint is
    /// admitted. Returns a 400 error for anything else; the caller must not
    /// make any outbound request in that case.
    pub fn admit(&self, raw: Option<&str>) -> Result<Option<String>> {
        let Some(raw) = raw.filter(|value| !is_unset(value)) else {
            return Ok(None);
        };
        if let Some(configured) = self
            .configured
            .iter()
            .find(|configured| configured.base_url == trim_base(raw))
        {
            return Ok(Some(configured.base_url.clone()));
        }
        let endpoint = EndpointUrl::parse(raw).map_err(|error| {
            GailError::bad_request(format!("request base_url was refused: {error}"))
        })?;
        if let Some(configured) = self
            .configured
            .iter()
            .find(|configured| configured.endpoint.as_ref() == Some(&endpoint))
        {
            return Ok(Some(configured.base_url.clone()));
        }
        if self.allowed.iter().any(|allowed| allowed.covers(&endpoint)) {
            return Ok(Some(endpoint.as_base_url()));
        }
        Err(GailError::bad_request(format!(
            "request base_url {} was refused: it is not a configured provider endpoint and is not listed in security.allowed_request_endpoints",
            endpoint.origin_key()
        )))
    }

    /// Whether Gail may attach credentials it holds (profile keys or the
    /// provider's environment key) when calling `base_url` as
    /// `provider_type`.
    ///
    /// True when no endpoint was named (the adapter uses its configured or
    /// default endpoint), or when `base_url` is exactly a configured endpoint
    /// of the same provider type. False for allow-listed endpoints, for an
    /// endpoint configured for a different provider type, and for anything
    /// unparseable.
    pub fn server_credentials_allowed(&self, provider_type: &str, base_url: Option<&str>) -> bool {
        let Some(base_url) = base_url.filter(|value| !is_unset(value)) else {
            return true;
        };
        let endpoint = EndpointUrl::parse(base_url).ok();
        let provider_type = normalize_provider_type(provider_type);
        self.configured.iter().any(|configured| {
            configured.provider_type == provider_type
                && configured.matches(base_url, endpoint.as_ref())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ProviderProfile;

    fn policy(allowed: &[&str]) -> RequestEndpointPolicy {
        let mut config = GailConfig {
            providers: vec![
                ProviderProfile {
                    provider_type: "openai".to_string(),
                    base_url: Some("http://192.168.1.66:18080/v1".to_string()),
                    ..ProviderProfile::default()
                },
                ProviderProfile {
                    provider_type: "ollama".to_string(),
                    base_url: Some("qc02:11434".to_string()),
                    ..ProviderProfile::default()
                },
            ],
            ..GailConfig::default()
        };
        config.security.allowed_request_endpoints =
            allowed.iter().map(|value| value.to_string()).collect();
        RequestEndpointPolicy::from_config(&config, "http://ollama.ollama.svc.cluster.local:11434")
            .expect("policy")
    }

    #[test]
    fn parse_normalises_scheme_host_port_and_path() {
        let endpoint = EndpointUrl::parse(" HTTP://Example.COM:80/v1/./x/../ ").expect("parse");
        assert_eq!(endpoint.as_base_url(), "http://example.com/v1");
        assert_eq!(endpoint.origin_key(), "http://example.com:80");
        let bare = EndpointUrl::parse("qc02:11434").expect("parse");
        assert_eq!(bare.as_base_url(), "http://qc02:11434");
        let https = EndpointUrl::parse("https://api.example.com:443/v1/?k=v#frag").expect("parse");
        assert_eq!(https.as_base_url(), "https://api.example.com/v1");
        let ipv6 = EndpointUrl::parse("http://[::1]:8080/v1").expect("parse");
        assert_eq!(ipv6.as_base_url(), "http://[::1]:8080/v1");
    }

    #[test]
    fn parse_refuses_credentials_other_schemes_and_encoded_separators() {
        for raw in [
            "http://user:pass@example.com/v1",
            "http://user@example.com/v1",
            "http://:pass@example.com/v1",
            "file:///etc/passwd",
            "ftp://example.com/v1",
            "gopher://example.com:70/_x",
            "http://",
            "http://example.com/v1%2F..%2Fadmin",
            "http://example.com/v1/..%5Cadmin",
            "http://example.com/v1/%2e%2e%2fadmin",
            "not a url at all",
        ] {
            assert!(EndpointUrl::parse(raw).is_err(), "{raw} should be refused");
        }
        let error = EndpointUrl::parse("http://user:hunter2@example.com/v1").unwrap_err();
        assert!(!error.to_string().contains("hunter2"));
    }

    #[test]
    fn covers_requires_same_origin_and_segment_boundary() {
        let entry = EndpointUrl::parse("https://llm.example.com/v1").expect("parse");
        let accept = |raw: &str| entry.covers(&EndpointUrl::parse(raw).expect("parse"));
        assert!(accept("https://llm.example.com/v1"));
        assert!(accept("https://llm.example.com/v1/"));
        assert!(accept("https://llm.example.com:443/v1/deployments/a"));
        assert!(accept("HTTPS://LLM.EXAMPLE.COM/v1"));
        assert!(!accept("https://llm.example.com/v10"));
        assert!(!accept("https://llm.example.com/v1evil"));
        assert!(!accept("https://llm.example.com/"));
        assert!(!accept("https://llm.example.com/v1/../admin"));
        assert!(!accept("http://llm.example.com/v1"));
        assert!(!accept("https://llm.example.com:8443/v1"));
        assert!(!accept("https://llm.example.com.evil.net/v1"));
        assert!(!accept("https://evil.net/v1"));
        let root = EndpointUrl::parse("http://10.0.0.5:8000").expect("parse");
        assert!(root.covers(&EndpointUrl::parse("http://10.0.0.5:8000/anything").unwrap()));
    }

    #[test]
    fn admit_accepts_configured_and_allow_listed_endpoints_only() {
        let policy = policy(&["https://llm.example.com/v1"]);
        assert_eq!(policy.admit(None).unwrap(), None);
        assert_eq!(policy.admit(Some("  ")).unwrap(), None);
        assert_eq!(policy.admit(Some("null")).unwrap(), None);
        // Configured endpoints keep their configured spelling.
        assert_eq!(
            policy
                .admit(Some("http://192.168.1.66:18080/v1/?x=1"))
                .unwrap()
                .as_deref(),
            Some("http://192.168.1.66:18080/v1")
        );
        assert_eq!(
            policy.admit(Some("http://qc02:11434")).unwrap().as_deref(),
            Some("qc02:11434")
        );
        assert_eq!(
            policy
                .admit(Some("https://integrate.api.nvidia.com/v1"))
                .unwrap()
                .as_deref(),
            Some(NVIDIA_DEFAULT_BASE_URL)
        );
        // Configured endpoints match exactly, not by prefix.
        assert!(
            policy
                .admit(Some("http://192.168.1.66:18080/v1/admin"))
                .is_err()
        );
        assert!(policy.admit(Some("http://192.168.1.66:18080")).is_err());
        // Allow-listed endpoints match by prefix and are canonicalised.
        assert_eq!(
            policy
                .admit(Some("https://llm.example.com/v1/team-a/?debug=1#x"))
                .unwrap()
                .as_deref(),
            Some("https://llm.example.com/v1/team-a")
        );
        for refused in [
            "https://attacker.example/v1",
            "http://169.254.169.254/latest/meta-data",
            "http://127.0.0.1:8080/v1",
            "https://user:pass@llm.example.com/v1",
            "https://llm.example.com/v2",
        ] {
            let error = policy.admit(Some(refused)).expect_err(refused);
            assert!(matches!(error, GailError::BadRequest(_)), "{refused}");
            assert!(!error.to_string().contains("pass"), "{error}");
        }
    }

    #[test]
    fn server_credentials_follow_only_configured_endpoints_of_the_same_type() {
        let policy = policy(&["https://llm.example.com/v1"]);
        assert!(policy.server_credentials_allowed("openai", None));
        assert!(policy.server_credentials_allowed("openai", Some("")));
        assert!(policy.server_credentials_allowed("openai", Some("http://192.168.1.66:18080/v1/")));
        assert!(policy.server_credentials_allowed("chatgpt", Some("https://api.openai.com/v1")));
        assert!(
            policy.server_credentials_allowed("nim", Some("https://integrate.api.nvidia.com/v1"))
        );
        // Another provider type's endpoint does not receive this type's key.
        assert!(!policy.server_credentials_allowed("nvidia", Some("http://192.168.1.66:18080/v1")));
        assert!(
            !policy
                .server_credentials_allowed("openai", Some("https://integrate.api.nvidia.com/v1"))
        );
        // Allow-listed endpoints receive caller credentials only.
        assert!(!policy.server_credentials_allowed("openai", Some("https://llm.example.com/v1")));
        assert!(!policy.server_credentials_allowed("openai", Some("https://attacker.example/v1")));
        assert!(!policy.server_credentials_allowed("openai", Some("file:///etc/passwd")));
    }

    #[test]
    fn configured_endpoint_with_embedded_credentials_matches_only_verbatim() {
        let config = GailConfig {
            providers: vec![ProviderProfile {
                provider_type: "ollama".to_string(),
                base_url: Some("http://svc:secret@ollama.internal:11434".to_string()),
                ..ProviderProfile::default()
            }],
            ..GailConfig::default()
        };
        let policy =
            RequestEndpointPolicy::from_config(&config, "http://localhost:11434").expect("policy");
        assert_eq!(
            policy
                .admit(Some("http://svc:secret@ollama.internal:11434/"))
                .unwrap()
                .as_deref(),
            Some("http://svc:secret@ollama.internal:11434")
        );
        assert!(
            policy.server_credentials_allowed(
                "ollama",
                Some("http://svc:secret@ollama.internal:11434")
            )
        );
        assert!(
            policy
                .admit(Some("http://other:pw@ollama.internal:11434"))
                .is_err()
        );
        assert!(policy.admit(Some("http://ollama.internal:11434")).is_err());
    }

    #[test]
    fn invalid_allow_list_entries_are_configuration_errors() {
        for entry in [
            "ftp://llm.example.com",
            "https://user:pass@llm.example.com/v1",
            "https://llm.example.com/v1?key=1",
            "https://llm.example.com/v1#frag",
        ] {
            let mut config = GailConfig::default();
            config.security.allowed_request_endpoints = vec![entry.to_string()];
            let error = RequestEndpointPolicy::from_config(&config, "http://localhost:11434")
                .expect_err(entry);
            assert!(matches!(error, GailError::InvalidConfig(_)), "{entry}");
            assert!(!error.to_string().contains("pass"), "{error}");
        }
    }

    #[test]
    fn same_endpoint_ignores_trailing_slash_case_and_default_port() {
        assert!(same_endpoint(
            "http://Host:80/v1/",
            "http://host/v1?ignored=1"
        ));
        assert!(!same_endpoint("http://host/v1", "http://host/v2"));
        assert!(!same_endpoint("http://host/v1", "https://host/v1"));
    }
}
