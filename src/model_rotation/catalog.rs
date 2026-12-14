//! Release discovery on the Hugging Face Hub (public, unauthenticated API).
//!
//! For each configured family the catalog lists the newest original
//! checkpoints of the family's authors, keeps chat-capable LLMs, finds a GGUF
//! conversion from a trusted publisher and records every GGUF file with its
//! size and LFS sha256, pinned to the GGUF repository's commit.

use std::{collections::BTreeMap, time::Duration};

use once_cell::sync::Lazy;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    Generation, ModelRotationConfig, RotationFamilyConfig, alias_for_model, now_rfc3339,
    parse_generation, parse_parameter_counts,
};
use crate::errors::{GailError, Result};

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GgufFile {
    pub name: String,
    pub size: u64,
    pub sha256: Option<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GgufQuant {
    pub quant: String,
    /// Model shards in load order (the first holds the metadata).
    pub files: Vec<GgufFile>,
    pub total_bytes: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct GgufRepo {
    pub repo: String,
    /// Commit the file list was read at; downloads are pinned to it.
    pub revision: Option<String>,
    pub quants: Vec<GgufQuant>,
    /// Vision projectors and MTP sidecars, listed but not planned.
    pub sidecars: Vec<GgufFile>,
    /// llama.cpp pull request the model card names as required, if any.
    pub llama_cpp_pull: Option<u32>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct CatalogModel {
    pub id: String,
    pub family: String,
    pub alias: String,
    pub generation: Option<Generation>,
    pub params_b: Option<f64>,
    pub active_params_b: Option<f64>,
    pub created_at: String,
    pub pipeline_tag: Option<String>,
    /// llama.cpp/transformers architecture tag (`qwen4_moe`).
    pub architecture: Option<String>,
    pub num_layers: Option<u32>,
    pub gguf: Option<GgufRepo>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct SkippedModel {
    pub id: String,
    pub reason: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct FamilyCatalog {
    pub family: String,
    /// Candidates, newest generation first, then larger, then newer.
    pub models: Vec<CatalogModel>,
    pub skipped: Vec<SkippedModel>,
}

impl FamilyCatalog {
    pub fn newest(&self) -> Option<&CatalogModel> {
        self.models.first()
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct Catalog {
    pub fetched_at: String,
    pub source: String,
    pub families: Vec<FamilyCatalog>,
}

impl Catalog {
    pub fn family(&self, name: &str) -> Option<&FamilyCatalog> {
        self.families
            .iter()
            .find(|family| family.family.eq_ignore_ascii_case(name))
    }
}

/// Order candidates: generation (newest first), then total parameters
/// (largest first), then creation time (newest first), then id.
pub fn sort_candidates(models: &mut [CatalogModel]) {
    models.sort_by(|left, right| {
        right
            .generation
            .cmp(&left.generation)
            .then(
                right
                    .params_b
                    .unwrap_or(0.0)
                    .partial_cmp(&left.params_b.unwrap_or(0.0))
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
            .then(right.created_at.cmp(&left.created_at))
            .then(left.id.cmp(&right.id))
    });
}

/// Why a Hub listing entry is not a candidate, or `None` when it is.
pub fn rejection_reason(family: &RotationFamilyConfig, entry: &Value) -> Option<String> {
    let id = entry.get("id").and_then(Value::as_str).unwrap_or_default();
    if id.is_empty() {
        return Some("missing id".to_string());
    }
    let pipeline = entry.get("pipeline_tag").and_then(Value::as_str);
    match pipeline {
        Some(tag)
            if family
                .allowed_pipeline_tags
                .iter()
                .any(|allowed| allowed.eq_ignore_ascii_case(tag)) => {}
        Some(tag) => return Some(format!("pipeline `{tag}` is not a chat LLM")),
        None => return Some("no pipeline tag".to_string()),
    }
    let tags = string_list(entry.get("tags"));
    if tags
        .iter()
        .any(|tag| tag.starts_with("base_model:quantized:"))
    {
        return Some("quantised derivative".to_string());
    }
    let tail = id.rsplit('/').next().unwrap_or(id);
    for pattern in &family.exclude_name_patterns {
        if let Ok(regex) = Regex::new(&format!("(?i){pattern}"))
            && regex.is_match(tail)
        {
            return Some(format!("excluded by `{pattern}`"));
        }
    }
    if parse_generation(&family.name, tail).is_none() {
        return Some("no generation in name".to_string());
    }
    None
}

static SPLIT_SUFFIX: Lazy<Regex> = Lazy::new(|| Regex::new(r"(?i)-\d{5}-of-\d{5}$").unwrap());
static QUANT_TOKEN: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r"(?i)^(i?q\d(_[a-z0-9]+)*|f16|bf16|f32|mxfp4(_[a-z0-9]+)*|tq\d_\d)$").unwrap()
});
static LLAMA_CPP_PULL: Lazy<Regex> =
    Lazy::new(|| Regex::new(r"github\.com/ggml-org/llama\.cpp/pull/(\d+)").unwrap());

/// Group a repository's `.gguf` files by quantisation. Sidecars (`mmproj-*`,
/// `mtp-*`) are listed separately; files without a recognisable quant token
/// are ignored.
pub fn group_gguf_files(siblings: &[Value]) -> (Vec<GgufQuant>, Vec<GgufFile>) {
    let mut quants: BTreeMap<String, Vec<GgufFile>> = BTreeMap::new();
    let mut sidecars = Vec::new();
    for sibling in siblings {
        let Some(name) = sibling.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        if !name.to_ascii_lowercase().ends_with(".gguf") {
            continue;
        }
        let size = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| sibling.get("size").and_then(Value::as_u64))
            .unwrap_or(0);
        let sha256 = sibling
            .get("lfs")
            .and_then(|lfs| lfs.get("sha256"))
            .and_then(Value::as_str)
            .map(str::to_ascii_lowercase);
        let file = GgufFile {
            name: name.to_string(),
            size,
            sha256,
        };
        let base = name.rsplit('/').next().unwrap_or(name);
        let lowered = base.to_ascii_lowercase();
        if lowered.starts_with("mmproj") || lowered.starts_with("mtp-") {
            sidecars.push(file);
            continue;
        }
        let stem = &base[..base.len() - ".gguf".len()];
        let stem = SPLIT_SUFFIX.replace(stem, "");
        let Some(token) = stem.rsplit(['-', '.']).next() else {
            continue;
        };
        if !QUANT_TOKEN.is_match(token) {
            continue;
        }
        quants
            .entry(token.to_ascii_uppercase())
            .or_default()
            .push(file);
    }
    let quants = quants
        .into_iter()
        .map(|(quant, mut files)| {
            files.sort_by(|left, right| left.name.cmp(&right.name));
            let total_bytes = files.iter().map(|file| file.size).sum();
            GgufQuant {
                quant,
                files,
                total_bytes,
            }
        })
        .collect();
    (quants, sidecars)
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// The architecture tag of a Hub listing entry (`qwen4_moe`), i.e. the tag
/// that is neither a library, task, licence, region nor relation tag.
fn architecture_tag(tags: &[String], pipeline: Option<&str>) -> Option<String> {
    const GENERIC: [&str; 9] = [
        "transformers",
        "safetensors",
        "gguf",
        "conversational",
        "endpoints_compatible",
        "eval-results",
        "text-generation-inference",
        "custom_code",
        "imatrix",
    ];
    tags.iter()
        .find(|tag| {
            !tag.contains(':')
                && !GENERIC.contains(&tag.as_str())
                && Some(tag.as_str()) != pipeline
                && tag
                    .chars()
                    .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_')
                && tag.chars().any(|ch| ch.is_ascii_digit())
        })
        .cloned()
}

/// Hub client. All requests are unauthenticated GETs with a timeout and a
/// short pause between them.
pub struct HubClient {
    client: Client,
    base: String,
    pause: Duration,
}

impl HubClient {
    pub fn new(base: &str, timeout: Duration) -> Result<Self> {
        let client = Client::builder()
            .timeout(timeout)
            .user_agent(concat!("gail-model-rotation/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self {
            client,
            base: base.trim_end_matches('/').to_string(),
            pause: Duration::from_millis(250),
        })
    }

    #[cfg(test)]
    pub(crate) fn without_pause(mut self) -> Self {
        self.pause = Duration::ZERO;
        self
    }

    async fn get_json(&self, path_and_query: &str) -> Result<Value> {
        if !self.pause.is_zero() {
            tokio::time::sleep(self.pause).await;
        }
        let url = format!("{}{}", self.base, path_and_query);
        let response = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|error| GailError::upstream("huggingface", None, error.to_string()))?;
        let status = response.status();
        if !status.is_success() {
            return Err(GailError::upstream(
                "huggingface",
                Some(status),
                format!("GET {path_and_query} returned {status}"),
            ));
        }
        response
            .json()
            .await
            .map_err(|error| GailError::upstream("huggingface", Some(status), error.to_string()))
    }

    async fn get_text(&self, path: &str) -> Option<String> {
        if !self.pause.is_zero() {
            tokio::time::sleep(self.pause).await;
        }
        let response = self
            .client
            .get(format!("{}{}", self.base, path))
            .send()
            .await
            .ok()?;
        if !response.status().is_success() {
            return None;
        }
        response.text().await.ok()
    }

    /// Find and describe the GGUF conversion of `model_id` from the first
    /// trusted publisher that has one. The canonical `<Name>-GGUF` repo is
    /// preferred; renamed copies such as `-GGUF-old` are ignored.
    pub async fn gguf_repo(
        &self,
        family: &RotationFamilyConfig,
        model_id: &str,
    ) -> Result<Option<GgufRepo>> {
        let tail = model_id.rsplit('/').next().unwrap_or(model_id);
        let canonical = format!("{tail}-GGUF").to_ascii_lowercase();
        for publisher in &family.gguf_publishers {
            let listing = self
                .get_json(&format!(
                    "/api/models?filter=base_model:quantized:{model_id}&author={publisher}&limit=20"
                ))
                .await?;
            let repos = listing
                .as_array()
                .map(|items| {
                    items
                        .iter()
                        .filter_map(|item| item.get("id").and_then(Value::as_str))
                        .map(str::to_string)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let Some(repo) = repos.into_iter().find(|repo| {
                repo.rsplit('/')
                    .next()
                    .is_some_and(|name| name.to_ascii_lowercase() == canonical)
            }) else {
                continue;
            };
            let detail = self
                .get_json(&format!("/api/models/{repo}?blobs=true"))
                .await?;
            let siblings = detail
                .get("siblings")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default();
            let (quants, sidecars) = group_gguf_files(&siblings);
            if quants.is_empty() {
                continue;
            }
            let revision = detail
                .get("sha")
                .and_then(Value::as_str)
                .map(str::to_string);
            let card_path = match revision.as_deref() {
                Some(sha) => format!("/{repo}/resolve/{sha}/README.md"),
                None => format!("/{repo}/resolve/main/README.md"),
            };
            let llama_cpp_pull = self.get_text(&card_path).await.and_then(|card| {
                LLAMA_CPP_PULL
                    .captures(&card)
                    .and_then(|captures| captures.get(1))
                    .and_then(|value| value.as_str().parse().ok())
            });
            return Ok(Some(GgufRepo {
                repo,
                revision,
                quants,
                sidecars,
                llama_cpp_pull,
            }));
        }
        Ok(None)
    }

    async fn num_layers(&self, model_id: &str) -> Option<u32> {
        let text = self
            .get_text(&format!("/{model_id}/resolve/main/config.json"))
            .await?;
        let config: Value = serde_json::from_str(&text).ok()?;
        config
            .get("text_config")
            .and_then(|inner| inner.get("num_hidden_layers"))
            .or_else(|| config.get("num_hidden_layers"))
            .and_then(Value::as_u64)
            .and_then(|value| u32::try_from(value).ok())
    }

    /// Discover one family's candidates. Only the newest generation that has
    /// a GGUF conversion (and the next one when generation fallback is on)
    /// is resolved in full; older entries are kept as names only.
    pub async fn family_catalog(
        &self,
        family: &RotationFamilyConfig,
        limit: usize,
    ) -> Result<FamilyCatalog> {
        let mut models = Vec::new();
        let mut skipped = Vec::new();
        for author in &family.authors {
            let listing = self
                .get_json(&format!(
                    "/api/models?author={author}&sort=createdAt&direction=-1&limit={limit}"
                ))
                .await?;
            for entry in listing.as_array().cloned().unwrap_or_default() {
                let id = entry
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if let Some(reason) = rejection_reason(family, &entry) {
                    skipped.push(SkippedModel { id, reason });
                    continue;
                }
                let tags = string_list(entry.get("tags"));
                let pipeline = entry.get("pipeline_tag").and_then(Value::as_str);
                let (params_b, active_params_b) = parse_parameter_counts(&id);
                models.push(CatalogModel {
                    family: family.name.clone(),
                    alias: alias_for_model(&id),
                    generation: parse_generation(&family.name, &id),
                    params_b,
                    active_params_b,
                    created_at: entry
                        .get("createdAt")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    pipeline_tag: pipeline.map(str::to_string),
                    architecture: architecture_tag(&tags, pipeline),
                    num_layers: None,
                    gguf: None,
                    id,
                });
            }
        }
        sort_candidates(&mut models);
        // Resolve GGUF files for the newest generations only: the planner
        // never needs more, and it keeps each poll to a few requests.
        let mut resolved_generations = Vec::new();
        let generations_needed = if family.generation_fallback { 3 } else { 1 };
        for model in &mut models {
            let Some(generation) = model.generation else {
                continue;
            };
            if !resolved_generations.contains(&generation) {
                if resolved_generations.len() >= generations_needed {
                    break;
                }
                resolved_generations.push(generation);
            }
            model.gguf = self.gguf_repo(family, &model.id).await?;
            if model.gguf.is_some() {
                model.num_layers = self.num_layers(&model.id).await;
            }
        }
        // A generation with no GGUF anywhere does not count as "newest": drop
        // unresolvable heads so the planner sees the newest runnable release.
        let before = models.len();
        let first_runnable = models
            .iter()
            .position(|model| model.gguf.is_some())
            .unwrap_or(before);
        let newest_runnable_generation = models
            .get(first_runnable)
            .and_then(|model| model.generation);
        let mut kept = Vec::with_capacity(before);
        for model in models {
            let unresolved_newer = model.gguf.is_none()
                && newest_runnable_generation.is_some_and(|newest| {
                    model
                        .generation
                        .is_some_and(|generation| generation > newest)
                });
            if unresolved_newer {
                skipped.push(SkippedModel {
                    id: model.id,
                    reason: "no GGUF from a trusted publisher yet".to_string(),
                });
            } else {
                kept.push(model);
            }
        }
        Ok(FamilyCatalog {
            family: family.name.clone(),
            models: kept,
            skipped,
        })
    }
}

/// Fetch the catalog for every configured family.
pub async fn fetch_catalog(config: &ModelRotationConfig) -> Result<Catalog> {
    let hub = HubClient::new(
        &config.hf_api_base,
        Duration::from_secs(config.request_timeout_seconds),
    )?;
    fetch_catalog_with(&hub, config).await
}

pub(crate) async fn fetch_catalog_with(
    hub: &HubClient,
    config: &ModelRotationConfig,
) -> Result<Catalog> {
    let mut families = Vec::new();
    for family in &config.families {
        families.push(
            hub.family_catalog(family, config.max_catalog_models)
                .await?,
        );
    }
    Ok(Catalog {
        fetched_at: now_rfc3339(),
        source: config.hf_api_base.clone(),
        families,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;
    use wiremock::{
        Mock, MockServer, ResponseTemplate,
        matchers::{method, path, query_param},
    };

    pub(crate) fn listing_entry(id: &str, created: &str, pipeline: &str, tags: &[&str]) -> Value {
        json!({
            "id": id,
            "createdAt": created,
            "pipeline_tag": pipeline,
            "tags": tags,
        })
    }

    pub(crate) fn gguf_detail(repo: &str, sha: &str, files: &[(&str, u64)]) -> Value {
        json!({
            "id": repo,
            "sha": sha,
            "siblings": files.iter().map(|(name, size)| json!({
                "rfilename": name,
                "size": size,
                "lfs": {"sha256": format!("{:0>64}", size), "size": size},
            })).collect::<Vec<_>>(),
        })
    }

    pub(crate) const GIB_U64: u64 = 1024 * 1024 * 1024;

    /// A Hub mock with the real December 2026 Qwen listing shape: Qwen4
    /// (MoE, image-text-to-text) newest, Qwen3.8-27B older, plus non-LLMs.
    pub(crate) async fn mock_hub(server: &MockServer, include_qwen5: bool) {
        let mut listing = vec![
            listing_entry(
                "Qwen/Qwen4-35B-A3B-FP8",
                "2026-12-03T02:46:44.000Z",
                "image-text-to-text",
                &[
                    "qwen4_moe",
                    "base_model:quantized:Qwen/Qwen4-35B-A3B",
                    "fp8",
                ],
            ),
            listing_entry(
                "Qwen/Qwen4-35B-A3B",
                "2026-12-03T02:45:46.000Z",
                "image-text-to-text",
                &[
                    "transformers",
                    "safetensors",
                    "qwen4_moe",
                    "image-text-to-text",
                ],
            ),
            listing_entry(
                "Qwen/Qwen-Image-2.1-Turbo",
                "2026-10-09T04:50:01.000Z",
                "text-to-image",
                &[],
            ),
            listing_entry(
                "Qwen/Qwen3-ASR-1.7B-hf",
                "2026-06-26T08:34:21.000Z",
                "automatic-speech-recognition",
                &[],
            ),
            listing_entry(
                "Qwen/Qwen-AgentWorld-35B-A3B",
                "2026-06-22T14:49:37.000Z",
                "text-generation",
                &[],
            ),
            listing_entry(
                "Qwen/Qwen3.8-27B",
                "2026-08-05T08:22:59.000Z",
                "image-text-to-text",
                &["qwen3_8"],
            ),
        ];
        if include_qwen5 {
            listing.insert(
                0,
                listing_entry(
                    "Qwen/Qwen5-14B-A2B",
                    "2027-03-01T00:00:00.000Z",
                    "text-generation",
                    &["qwen5_moe"],
                ),
            );
        }
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .and(query_param("author", "Qwen"))
            .and(query_param("sort", "createdAt"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!(listing)))
            .mount(server)
            .await;
        let quantized = |model: &str, repos: Vec<&str>| {
            Mock::given(method("GET"))
                .and(path("/api/models"))
                .and(query_param(
                    "filter",
                    format!("base_model:quantized:{model}"),
                ))
                .and(query_param("author", "ggml-org"))
                .respond_with(ResponseTemplate::new(200).set_body_json(json!(
                    repos.iter().map(|id| json!({"id": id})).collect::<Vec<_>>()
                )))
        };
        quantized(
            "Qwen/Qwen4-35B-A3B",
            vec![
                "ggml-org/Qwen4-35B-A3B-GGUF-old",
                "ggml-org/Qwen4-35B-A3B-GGUF",
            ],
        )
        .mount(server)
        .await;
        quantized("Qwen/Qwen3.8-27B", vec!["ggml-org/Qwen3.8-27B-GGUF"])
            .mount(server)
            .await;
        quantized("Qwen/Qwen5-14B-A2B", vec!["ggml-org/Qwen5-14B-A2B-GGUF"])
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/models"))
            .and(query_param("author", "Qwen"))
            .and(query_param("limit", "20"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!([])))
            .mount(server)
            .await;
        // Real ggml-org shard sizes (bytes) for Qwen4-35B-A3B.
        Mock::given(method("GET"))
            .and(path("/api/models/ggml-org/Qwen4-35B-A3B-GGUF"))
            .respond_with(ResponseTemplate::new(200).set_body_json(gguf_detail(
                "ggml-org/Qwen4-35B-A3B-GGUF",
                "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
                &[
                    ("Qwen4-35B-A3B-Q2_K-00001-of-00003.gguf", 9_000_000),
                    ("Qwen4-35B-A3B-Q2_K-00002-of-00003.gguf", 23_459_811_904),
                    ("Qwen4-35B-A3B-Q2_K-00003-of-00003.gguf", 4_391_000_000),
                    ("Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf", 9_000_000),
                    ("Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf", 27_992_000_000),
                    ("Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf", 4_896_000_000),
                    ("Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf", 9_000_000),
                    ("Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf", 42_617_000_000),
                    ("Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf", 6_378_000_000),
                    ("mmproj-Qwen4-35B-A3B-Q8_0.gguf", 612_000_000),
                    ("mtp-Qwen4-35B-A3B-Q4_0.gguf", 1_084_000_000),
                ],
            )))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/models/ggml-org/Qwen3.8-27B-GGUF"))
            .respond_with(ResponseTemplate::new(200).set_body_json(gguf_detail(
                "ggml-org/Qwen3.8-27B-GGUF",
                "b3",
                &[
                    ("Qwen3.8-27B-Q4_K_M.gguf", 16 * GIB_U64),
                    ("Qwen3.8-27B-Q8_0.gguf", 29 * GIB_U64),
                ],
            )))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/api/models/ggml-org/Qwen5-14B-A2B-GGUF"))
            .respond_with(ResponseTemplate::new(200).set_body_json(gguf_detail(
                "ggml-org/Qwen5-14B-A2B-GGUF",
                "c5",
                &[
                    ("Qwen5-14B-A2B-Q4_K_M.gguf", 9 * GIB_U64),
                    ("Qwen5-14B-A2B-Q8_0.gguf", 15 * GIB_U64),
                ],
            )))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path(
                "/ggml-org/Qwen4-35B-A3B-GGUF/resolve/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11/README.md",
            ))
            .respond_with(ResponseTemplate::new(200).set_body_string(
                "- Requires a llama.cpp build with `qwen4_moe` support: https://github.com/ggml-org/llama.cpp/pull/33626\n",
            ))
            .mount(server)
            .await;
        Mock::given(method("GET"))
            .and(path("/Qwen/Qwen4-35B-A3B/resolve/main/config.json"))
            .respond_with(ResponseTemplate::new(200).set_body_json(json!({
                "model_type": "qwen4_moe",
                "text_config": {"num_hidden_layers": 40},
            })))
            .mount(server)
            .await;
    }

    pub(crate) fn test_config(base: &str) -> ModelRotationConfig {
        let mut config = ModelRotationConfig {
            enabled: true,
            hf_api_base: base.to_string(),
            ..ModelRotationConfig::default()
        };
        config.normalize().unwrap();
        config
    }

    #[tokio::test]
    async fn discovers_qwen4_as_newest_and_ignores_non_llms() {
        let server = MockServer::start().await;
        mock_hub(&server, false).await;
        let config = test_config(&server.uri());
        let hub = HubClient::new(&server.uri(), Duration::from_secs(5))
            .unwrap()
            .without_pause();
        let catalog = fetch_catalog_with(&hub, &config).await.unwrap();
        let family = catalog.family("qwen").unwrap();
        let newest = family.newest().unwrap();
        assert_eq!(newest.id, "Qwen/Qwen4-35B-A3B");
        assert_eq!(newest.alias, "qwen4:35b-a3b");
        assert_eq!(newest.generation, Some(Generation::new(4, 0)));
        assert_eq!(newest.active_params_b, Some(3.0));
        assert_eq!(newest.architecture.as_deref(), Some("qwen4_moe"));
        assert_eq!(newest.num_layers, Some(40));
        let gguf = newest.gguf.as_ref().unwrap();
        assert_eq!(
            gguf.repo, "ggml-org/Qwen4-35B-A3B-GGUF",
            "-old copy ignored"
        );
        assert_eq!(gguf.llama_cpp_pull, Some(33626));
        let quants: Vec<_> = gguf
            .quants
            .iter()
            .map(|quant| quant.quant.as_str())
            .collect();
        assert_eq!(quants, vec!["Q2_K", "Q4_K_M", "Q8_0"]);
        assert_eq!(gguf.quants[1].files.len(), 3);
        assert_eq!(gguf.sidecars.len(), 2);
        // Qwen3.8-27B is listed (older generation) after Qwen4.
        assert!(
            family
                .models
                .iter()
                .any(|model| model.id == "Qwen/Qwen3.8-27B")
        );
        let skipped: Vec<_> = family.skipped.iter().map(|item| item.id.as_str()).collect();
        for id in [
            "Qwen/Qwen4-35B-A3B-FP8",
            "Qwen/Qwen-Image-2.1-Turbo",
            "Qwen/Qwen3-ASR-1.7B-hf",
            "Qwen/Qwen-AgentWorld-35B-A3B",
        ] {
            assert!(skipped.contains(&id), "{id} should be skipped: {skipped:?}");
        }
    }

    #[test]
    fn groups_split_and_single_file_quants() {
        let siblings = vec![
            json!({"rfilename": "Model-Q4_K_M-00002-of-00002.gguf", "size": 20}),
            json!({"rfilename": "Model-Q4_K_M-00001-of-00002.gguf", "size": 1}),
            json!({"rfilename": "Model-IQ4_XS.gguf", "size": 7}),
            json!({"rfilename": "Model-BF16.gguf", "size": 70}),
            json!({"rfilename": "mmproj-Model-F16.gguf", "size": 2}),
            json!({"rfilename": "README.md", "size": 1}),
            json!({"rfilename": "imatrix.dat", "size": 1}),
        ];
        let (quants, sidecars) = group_gguf_files(&siblings);
        let names: Vec<_> = quants.iter().map(|quant| quant.quant.as_str()).collect();
        assert_eq!(names, vec!["BF16", "IQ4_XS", "Q4_K_M"]);
        let q4 = quants.iter().find(|quant| quant.quant == "Q4_K_M").unwrap();
        assert_eq!(q4.total_bytes, 21);
        assert_eq!(q4.files[0].name, "Model-Q4_K_M-00001-of-00002.gguf");
        assert_eq!(sidecars.len(), 1);
    }
}
