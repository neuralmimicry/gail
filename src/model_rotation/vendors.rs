//! Challenger vendor discovery: which model families the world runs.
//!
//! The owner's rule (23 December 2026): other model vendors are those on
//! ollama.com and the Hugging Face Hub, and a good indicator is the number
//! of downloads of a family of models. A brand-new release may have been
//! downloaded only a few times when checked, while its earlier versions were
//! downloaded many times, so a family is ranked by its downloads summed over
//! **all** its versions and sizes. A new release inherits its family's rank;
//! its own count is never looked at.
//!
//! Downloads only nominate and rank challengers. The top eligible families
//! (licence Apache-2.0 or MIT, since the product is commercial; GGUF builds
//! from an official or well-known publisher; a release within
//! `recent_release_days`) are added to the catalog as challenger families,
//! with sha256 required on every file. They show up in each endpoint's
//! comparison rows with their family download totals. Switching an endpoint
//! to another family still needs Gail's own eval plus a margin
//! (`policy.cross_family.switch`, off by default). Families under another licence
//! are listed and flagged for the owner, never nominated.
//!
//! Fetches run in the background (at most once a day), send a generic
//! User-Agent with no user, estate or host details, and are cached; a failed
//! fetch keeps the last good list. Nothing is fetched in the request path.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use once_cell::sync::Lazy;
use regex::Regex;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use super::{
    ModelRotationConfig, RotationFamilyConfig,
    catalog::{HubClient, MAX_RESPONSE_BYTES, read_capped},
    format_unix_rfc3339, now_rfc3339,
};
use crate::errors::{GailError, Result};

/// Sent to ollama.com and the Hub: the software and its version only.
pub const USER_AGENT: &str = concat!("gail-model-rotation/", env!("CARGO_PKG_VERSION"));

/// What the discovery reads, and how it nominates.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct VendorDiscoveryConfig {
    pub enabled: bool,
    /// At least a day between fetches.
    pub refresh_seconds: u64,
    pub cache_path: String,
    pub ollama_base: String,
    /// Hub models read per listing (text-generation, and GGUF), by downloads.
    pub hf_listing_limit: u32,
    /// Eligible families added to the catalog as challengers.
    pub max_challengers: usize,
    /// A family whose newest original release is older is not nominated.
    pub recent_release_days: u64,
    /// Licences a commercial product may use without the owner's review.
    pub eligible_licences: Vec<String>,
    /// Well-known GGUF publishers trusted besides `ggml-org` and the
    /// family's own organisation.
    pub trusted_gguf_publishers: Vec<String>,
    /// Each family's own Hub organisations: the only originals listed, and
    /// (with `ggml-org` and `trusted_gguf_publishers`) the only GGUF
    /// publishers trusted. Never inferred from download tallies, so a
    /// popular repacker never becomes trusted; a family missing here is
    /// listed but not nominated.
    pub family_orgs: BTreeMap<String, Vec<String>>,
    /// Family keys never nominated.
    pub exclude_families: Vec<String>,
    /// Ranked families shown in the plan.
    pub show_top: usize,
    /// A cached ranking older than this is marked stale in the plan.
    pub stale_after_days: u64,
}

impl Default for VendorDiscoveryConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            refresh_seconds: 24 * 3600,
            // Empty: next to `status_dir` (see ModelRotationConfig::normalize).
            cache_path: String::new(),
            ollama_base: "https://ollama.com".to_string(),
            hf_listing_limit: 500,
            max_challengers: 3,
            recent_release_days: 365,
            eligible_licences: vec!["apache-2.0".to_string(), "mit".to_string()],
            trusted_gguf_publishers: ["unsloth", "bartowski", "lmstudio-community"]
                .into_iter()
                .map(str::to_string)
                .collect(),
            family_orgs: [
                ("qwen", &["Qwen"][..]),
                ("gemma", &["google"]),
                ("gpt-oss", &["openai"]),
                ("mistral", &["mistralai"]),
                ("llama", &["meta-llama"]),
                ("deepseek", &["deepseek-ai"]),
                ("phi", &["microsoft"]),
                ("granite", &["ibm-granite"]),
                ("olmo", &["allenai"]),
                ("smollm", &["HuggingFaceTB"]),
                ("glm", &["zai-org", "THUDM"]),
                ("kimi", &["moonshotai"]),
                ("minimax", &["MiniMaxAI"]),
                ("falcon", &["tiiuae"]),
                ("nemotron", &["nvidia"]),
                ("exaone", &["LGAI-EXAONE"]),
            ]
            .into_iter()
            .map(|(family, orgs)| {
                (
                    family.to_string(),
                    orgs.iter().map(|org| org.to_string()).collect(),
                )
            })
            .collect(),
            exclude_families: Vec::new(),
            show_top: 15,
            stale_after_days: 7,
        }
    }
}

impl VendorDiscoveryConfig {
    pub fn normalize(&mut self) {
        self.refresh_seconds = self.refresh_seconds.max(24 * 3600);
        self.ollama_base = self.ollama_base.trim().trim_end_matches('/').to_string();
        self.hf_listing_limit = self.hf_listing_limit.clamp(50, 1000);
        self.max_challengers = self.max_challengers.min(8);
        self.recent_release_days = self.recent_release_days.clamp(30, 3650);
        self.show_top = self.show_top.clamp(1, 50);
        self.stale_after_days = self.stale_after_days.clamp(2, 365);
        for licence in &mut self.eligible_licences {
            *licence = licence.trim().to_ascii_lowercase();
        }
        self.family_orgs = std::mem::take(&mut self.family_orgs)
            .into_iter()
            .map(|(family, orgs)| (family.trim().to_ascii_lowercase(), orgs))
            .collect();
    }

    /// The family's own organisations (the allow-list), if known.
    pub fn orgs_of(&self, family: &str) -> &[String] {
        self.family_orgs
            .get(&family.to_ascii_lowercase())
            .map(Vec::as_slice)
            .unwrap_or_default()
    }
}

/// One family as the world uses it.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct VendorFamily {
    /// Family key (`qwen`, `gemma`, `gpt-oss`, `mistral`).
    pub family: String,
    /// 1 = most used.
    pub rank: u32,
    /// Hub downloads (last 30 days) summed over every repo of the family
    /// in the listings: originals, fine-tunes and GGUF conversions.
    pub hf_downloads_30d: u64,
    pub hf_repos: u32,
    /// ollama.com pulls (all time) summed over the family's library models.
    pub ollama_pulls: u64,
    /// The family's library models on ollama.com, most pulled first (5 at
    /// most).
    pub ollama_models: Vec<String>,
    /// Share of the Hub total plus share of the ollama.com total (the
    /// ranking score; the two counts are not on the same scale).
    pub share: f64,
    /// The family's own organisations, from `family_orgs` (the allow-list):
    /// the originals the catalog lists.
    pub authors: Vec<String>,
    /// Original publishers seen in the listings, by downloads: information
    /// only, never trusted.
    pub observed_authors: Vec<String>,
    /// Allow-listed GGUF publishers (ggml-org, the family's organisations,
    /// `trusted_gguf_publishers`) that publish this family, in that order.
    pub gguf_publishers: Vec<String>,
    /// Every GGUF publisher seen for the family (lower case, by downloads):
    /// the evidence the allow-list is matched against.
    pub gguf_seen: Vec<String>,
    /// Licence of the family's most downloaded original repo.
    pub licence: Option<String>,
    pub other_licences: Vec<String>,
    /// Licence allows commercial use without review (Apache-2.0, MIT).
    pub eligible: bool,
    /// Why the owner should look before it is used.
    pub flag: Option<String>,
    pub newest_release: Option<String>,
    /// Already a configured family.
    pub configured: bool,
    /// Added to the catalog as a challenger.
    pub nominated: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct VendorReport {
    pub fetched_at: String,
    pub fetched_at_unix: u64,
    pub sources: Vec<String>,
    /// Ranked, most used first.
    pub families: Vec<VendorFamily>,
}

impl VendorReport {
    /// Older than `stale_after_days`.
    pub fn is_stale(&self, config: &VendorDiscoveryConfig, now_unix: u64) -> bool {
        now_unix.saturating_sub(self.fetched_at_unix)
            > config.stale_after_days.saturating_mul(86_400)
    }

    /// Re-derive trust and nomination from the stored counts under the
    /// current configuration (licences, allow-lists, exclusions, limits,
    /// configured families). A cached report never carries a nomination
    /// the configuration no longer allows.
    /// A stale ranking (older than `stale_after_days`) nominates nothing:
    /// its counts may no longer say which families are worth a canary.
    pub fn renominate(&mut self, config: &ModelRotationConfig, now_unix: u64) {
        renominate_families(&mut self.families, config, now_unix);
        if self.is_stale(&config.vendor_discovery, now_unix) {
            for family in &mut self.families {
                family.nominated = false;
            }
        }
    }
}

/// See [`VendorReport::renominate`]; `families` is in rank order.
fn renominate_families(families: &mut [VendorFamily], config: &ModelRotationConfig, now_unix: u64) {
    {
        let discovery = &config.vendor_discovery;
        let cutoff = format_unix_rfc3339(
            now_unix.saturating_sub(discovery.recent_release_days.saturating_mul(86_400)),
        );
        let configured: BTreeSet<String> = config
            .families
            .iter()
            .filter(|family| !family.discovered)
            .map(|family| family.name.to_ascii_lowercase())
            .collect();
        let excluded: BTreeSet<String> = discovery
            .exclude_families
            .iter()
            .map(|name| name.trim().to_ascii_lowercase())
            .collect();
        let mut nominated = 0;
        for family in families.iter_mut() {
            let key = family.family.to_ascii_lowercase();
            family.authors = discovery.orgs_of(&key).to_vec();
            let seen: BTreeSet<String> = family
                .gguf_seen
                .iter()
                .map(|name| name.to_ascii_lowercase())
                .collect();
            let mut publishers: Vec<String> = Vec::new();
            for candidate in std::iter::once("ggml-org".to_string())
                .chain(family.authors.iter().cloned())
                .chain(discovery.trusted_gguf_publishers.iter().cloned())
            {
                if seen.contains(&candidate.to_ascii_lowercase())
                    && !publishers
                        .iter()
                        .any(|known| known.eq_ignore_ascii_case(&candidate))
                {
                    publishers.push(candidate);
                }
            }
            family.gguf_publishers = publishers;
            family.configured = configured.contains(&key);
            family.eligible = family.licence.as_deref().is_some_and(|licence| {
                discovery
                    .eligible_licences
                    .iter()
                    .any(|eligible| eligible.eq_ignore_ascii_case(licence))
            });
            family.flag = if !family.eligible {
                Some(match family.licence.as_deref() {
                    Some(licence) => format!(
                        "licence `{licence}` is not Apache-2.0 or MIT: the owner reviews it before commercial use"
                    ),
                    None => "licence unknown (no original repo in the Hub listings): the owner reviews it before commercial use".to_string(),
                })
            } else if family.authors.is_empty() {
                Some(format!(
                    "organisation unknown: add vendor_discovery.family_orgs.{key} to compare it"
                ))
            } else {
                None
            };
            let recent = family.newest_release.as_deref().is_some_and(|newest| {
                newest.get(..19).unwrap_or(newest) >= cutoff.get(..19).unwrap_or(&cutoff)
            });
            family.nominated = nominated < discovery.max_challengers
                && !family.configured
                && family.eligible
                && !family.authors.is_empty()
                && !family.gguf_publishers.is_empty()
                && recent
                && !excluded.contains(&key);
            if family.nominated {
                nominated += 1;
            }
        }
    }
}

impl VendorReport {
    pub fn family(&self, name: &str) -> Option<&VendorFamily> {
        self.families
            .iter()
            .find(|family| family.family.eq_ignore_ascii_case(name))
    }

    /// Challenger family configurations for the nominated families: their
    /// original organisations, trusted GGUF publishers only, sha256 on every
    /// file, no routing aliases.
    pub fn challenger_families(
        &self,
        discovery: &VendorDiscoveryConfig,
    ) -> Vec<RotationFamilyConfig> {
        self.families
            .iter()
            .filter(|family| family.nominated)
            .filter(|family| {
                !discovery
                    .exclude_families
                    .iter()
                    .any(|excluded| excluded.trim().eq_ignore_ascii_case(&family.family))
            })
            .map(|family| RotationFamilyConfig {
                name: family.family.clone(),
                authors: family.authors.clone(),
                gguf_publishers: family.gguf_publishers.clone(),
                aliases: Vec::new(),
                // The version follows the family name, perhaps after one
                // product word (`Mistral-Small-3.2`); a size (`-20b`) is
                // never a version, and a name without one (`gpt-oss-20b`)
                // is the family's first generation.
                generation_pattern: Some(format!(
                    r"(?:^|[/_\-:\s]){}(?:[-_][a-z]+)?(?:[-_]?v?(\d+)(?:\.(\d+))?)?(?:$|[^0-9a-z.])",
                    regex::escape(&family.family)
                )),
                require_sha256: true,
                discovered: true,
                // Each release is checked under its own licence.
                eligible_licences: discovery.eligible_licences.clone(),
                ..RotationFamilyConfig::default()
            })
            .collect()
    }
}

/// Not chat LLMs: embeddings, rerankers, OCR, speech, vision-only.
static NON_CHAT: Lazy<Regex> = Lazy::new(|| {
    Regex::new(
        r"(?i)(?:^|[-_./:\s\d])(?:embed\w*|embedding\w*|rerank\w*|ocr|minilm|bge\w*|clip|whisper|tts|asr|speech|audio|music|llava|guard\w*|moondream|vision|vl|diffusion|sdxl|flux)(?:$|[-_./:\s\d])",
    )
    .unwrap()
});

/// Words that name a variant or a size within a family, not the family.
const VARIANT_WORDS: &[&str] = &[
    "instruct",
    "chat",
    "it",
    "base",
    "preview",
    "thinking",
    "reasoning",
    "hf",
    "gguf",
    "distill",
    "uncensored",
    "abliterated",
    "heretic",
    "coder",
    "code",
    "math",
    "moe",
    "mini",
    "small",
    "medium",
    "large",
    "nano",
    "tiny",
    "flash",
    "pro",
    "max",
    "lite",
    "next",
    "super",
    "ultra",
    "plus",
    "scout",
    "maverick",
    "nemo",
];

/// The family a model name belongs to: the name up to its first version
/// number or variant word (`Qwen4-35B-A3B` → `qwen`, `llama3.1` → `llama`,
/// `gpt-oss-20b` → `gpt-oss`, `Mistral-Small-3.2-24B` → `mistral`,
/// `deepseek-r1` → `deepseek`). `None` for names that are not chat LLMs.
pub fn family_key(name: &str) -> Option<String> {
    let tail = name.rsplit('/').next().unwrap_or(name).trim();
    let lower = tail.to_ascii_lowercase();
    let lower = lower.strip_suffix("-gguf").unwrap_or(&lower);
    if NON_CHAT.is_match(lower) {
        return None;
    }
    let mut parts: Vec<String> = Vec::new();
    for token in lower
        .split(['-', '_', ' ', ':'])
        .filter(|token| !token.is_empty())
    {
        if parts.is_empty() && token == "meta" {
            continue;
        }
        if token.chars().any(|ch| ch.is_ascii_digit()) {
            let prefix: String = token
                .chars()
                .take_while(|ch| ch.is_ascii_alphabetic())
                .collect();
            if prefix.len() >= 2 && !VARIANT_WORDS.contains(&prefix.as_str()) {
                parts.push(prefix);
            }
            break;
        }
        if VARIANT_WORDS.contains(&token) || parts.len() >= 3 {
            break;
        }
        parts.push(token.to_string());
    }
    let key = parts.join("-");
    (key.len() >= 2 && key.chars().any(|ch| ch.is_ascii_alphabetic())).then_some(key)
}

/// `122.1M`, `9.9K`, `1,234`.
pub fn parse_count(text: &str) -> Option<u64> {
    let text = text.trim().replace(',', "");
    let (number, scale) = match text.chars().last()? {
        'K' | 'k' => (&text[..text.len() - 1], 1e3),
        'M' | 'm' => (&text[..text.len() - 1], 1e6),
        'B' | 'b' => (&text[..text.len() - 1], 1e9),
        _ => (text.as_str(), 1.0),
    };
    let value: f64 = number.trim().parse().ok()?;
    (value.is_finite() && value >= 0.0).then(|| (value * scale).round() as u64)
}

static OLLAMA_PULLS: Lazy<Regex> = Lazy::new(|| {
    Regex::new(r">\s*([0-9][0-9.,]*\s*[KMBkmb]?)\s*</span>\s*<span[^>]*>(?:&nbsp;|\s)*Pulls")
        .unwrap()
});
static OLLAMA_NAME: Lazy<Regex> =
    Lazy::new(|| Regex::new(r#"^([A-Za-z0-9][A-Za-z0-9._\-]{0,63})""#).unwrap());

/// `(model, pulls)` from the ollama.com library page.
pub fn parse_ollama_library(html: &str) -> Vec<(String, u64)> {
    let mut models = Vec::new();
    let mut seen = BTreeSet::new();
    for part in html.split("href=\"/library/").skip(1) {
        let Some(name) = OLLAMA_NAME
            .captures(part)
            .and_then(|captures| captures.get(1))
            .map(|name| name.as_str().to_string())
        else {
            continue;
        };
        let Some(pulls) = OLLAMA_PULLS
            .captures(part)
            .and_then(|captures| captures.get(1))
            .and_then(|count| parse_count(count.as_str()))
        else {
            continue;
        };
        if seen.insert(name.clone()) {
            models.push((name, pulls));
        }
    }
    models
}

/// One Hub listing entry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct HubEntry {
    pub id: String,
    pub author: String,
    pub downloads: u64,
    pub licence: Option<String>,
    /// The `base_model:` it derives from (fine-tune or quantisation).
    pub base: Option<String>,
    pub gguf: bool,
    pub created_at: Option<String>,
    pub pipeline: Option<String>,
}

pub fn parse_hub_listing(listing: &Value) -> Vec<HubEntry> {
    listing
        .as_array()
        .map(|items| {
            items
                .iter()
                .filter_map(|item| {
                    let id = item.get("id").and_then(Value::as_str)?.to_string();
                    let tags: Vec<&str> = item
                        .get("tags")
                        .and_then(Value::as_array)
                        .map(|tags| tags.iter().filter_map(Value::as_str).collect())
                        .unwrap_or_default();
                    let licence = tags
                        .iter()
                        .find_map(|tag| tag.strip_prefix("license:"))
                        .map(|licence| licence.to_ascii_lowercase());
                    // `base_model:<id>` (the plain form) names the parent.
                    let base = tags
                        .iter()
                        .filter_map(|tag| tag.strip_prefix("base_model:"))
                        .find(|rest| rest.contains('/') && !rest.contains(':'))
                        .map(str::to_string);
                    Some(HubEntry {
                        author: id.split('/').next().unwrap_or_default().to_string(),
                        downloads: item.get("downloads").and_then(Value::as_u64).unwrap_or(0),
                        licence,
                        base,
                        gguf: tags.iter().any(|tag| tag.eq_ignore_ascii_case("gguf"))
                            || id.to_ascii_lowercase().ends_with("-gguf"),
                        created_at: item
                            .get("createdAt")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        pipeline: item
                            .get("pipeline_tag")
                            .and_then(Value::as_str)
                            .map(str::to_string),
                        id,
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

#[derive(Default)]
struct Tally {
    hf_downloads: u64,
    hf_repos: u32,
    ollama_pulls: u64,
    ollama_models: Vec<(String, u64)>,
    /// Origin organisation → downloads.
    authors: BTreeMap<String, u64>,
    /// Licence → downloads (originals only).
    licences: BTreeMap<String, u64>,
    /// (downloads, licence) of the most downloaded original.
    top_original: Option<(u64, Option<String>)>,
    gguf_authors: BTreeSet<String>,
    newest_release: Option<String>,
}

/// Rank the families of the Hub listings and the ollama.com library.
pub fn aggregate(
    config: &ModelRotationConfig,
    hub: &[HubEntry],
    ollama: &[(String, u64)],
    now_unix: u64,
) -> Vec<VendorFamily> {
    let discovery = &config.vendor_discovery;
    let repackers: BTreeSet<String> = discovery
        .trusted_gguf_publishers
        .iter()
        .chain(["ggml-org".to_string(), "mlx-community".to_string()].iter())
        .map(|name| name.to_ascii_lowercase())
        .collect();
    let mut tallies: BTreeMap<String, Tally> = BTreeMap::new();
    let mut seen = BTreeSet::new();
    for entry in hub {
        if !seen.insert(entry.id.to_ascii_lowercase()) {
            continue;
        }
        if let Some(pipeline) = entry.pipeline.as_deref()
            && !matches!(pipeline, "text-generation" | "image-text-to-text")
        {
            continue;
        }
        let origin = entry.base.as_deref().unwrap_or(&entry.id);
        let Some(key) = family_key(origin) else {
            continue;
        };
        let tally = tallies.entry(key).or_default();
        tally.hf_downloads += entry.downloads;
        tally.hf_repos += 1;
        let origin_author = origin.split('/').next().unwrap_or_default().to_string();
        if !repackers.contains(&origin_author.to_ascii_lowercase()) {
            *tally.authors.entry(origin_author.clone()).or_default() += entry.downloads;
        }
        if entry.gguf {
            tally.gguf_authors.insert(entry.author.to_ascii_lowercase());
        }
        let original = entry.base.is_none()
            || entry
                .base
                .as_deref()
                .and_then(|base| base.split('/').next())
                .is_some_and(|author| author.eq_ignore_ascii_case(&entry.author));
        if original && !entry.gguf {
            if let Some(licence) = &entry.licence {
                *tally.licences.entry(licence.clone()).or_default() += entry.downloads;
            }
            if tally
                .top_original
                .as_ref()
                .is_none_or(|(downloads, _)| entry.downloads > *downloads)
            {
                tally.top_original = Some((entry.downloads, entry.licence.clone()));
            }
            if let Some(created) = &entry.created_at
                && tally
                    .newest_release
                    .as_ref()
                    .is_none_or(|newest| created > newest)
            {
                tally.newest_release = Some(created.clone());
            }
        }
    }
    for (name, pulls) in ollama {
        let Some(key) = family_key(name) else {
            continue;
        };
        let tally = tallies.entry(key).or_default();
        tally.ollama_pulls += pulls;
        tally.ollama_models.push((name.clone(), *pulls));
    }
    let hf_total: u64 = tallies.values().map(|tally| tally.hf_downloads).sum();
    let ollama_total: u64 = tallies.values().map(|tally| tally.ollama_pulls).sum();
    let share = |part: u64, total: u64| {
        if total == 0 {
            0.0
        } else {
            part as f64 / total as f64
        }
    };
    let mut families: Vec<VendorFamily> = tallies
        .into_iter()
        .map(|(key, mut tally)| {
            let mut observed: Vec<(String, u64)> = tally.authors.into_iter().collect();
            observed.sort_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
            let observed_authors: Vec<String> =
                observed.into_iter().take(3).map(|(name, _)| name).collect();
            let licence = tally
                .top_original
                .as_ref()
                .and_then(|(_, licence)| licence.clone())
                .or_else(|| {
                    tally
                        .licences
                        .iter()
                        .max_by_key(|(_, downloads)| **downloads)
                        .map(|(licence, _)| licence.clone())
                });
            let other_licences: Vec<String> = tally
                .licences
                .keys()
                .filter(|other| Some(*other) != licence.as_ref())
                .cloned()
                .collect();
            tally
                .ollama_models
                .sort_by_key(|model| std::cmp::Reverse(model.1));
            VendorFamily {
                share: ((share(tally.hf_downloads, hf_total)
                    + share(tally.ollama_pulls, ollama_total))
                    * 10_000.0)
                    .round()
                    / 10_000.0,
                configured: false,
                hf_downloads_30d: tally.hf_downloads,
                hf_repos: tally.hf_repos,
                ollama_pulls: tally.ollama_pulls,
                ollama_models: tally
                    .ollama_models
                    .iter()
                    .take(5)
                    .map(|(name, _)| name.clone())
                    .collect(),
                // Filled by renominate_families from the allow-lists.
                authors: Vec::new(),
                observed_authors,
                gguf_publishers: Vec::new(),
                gguf_seen: tally.gguf_authors.into_iter().collect(),
                licence,
                other_licences,
                eligible: false,
                flag: None,
                newest_release: tally.newest_release,
                family: key,
                rank: 0,
                nominated: false,
            }
        })
        .collect();
    families.sort_by(|left, right| {
        right
            .share
            .total_cmp(&left.share)
            .then(left.family.cmp(&right.family))
    });
    for (index, family) in families.iter_mut().enumerate() {
        family.rank = index as u32 + 1;
    }
    renominate_families(&mut families, config, now_unix);
    families
}

/// Fetch both sources and rank. Either source failing fails the fetch (the
/// caller keeps the last good report).
pub async fn fetch(config: &ModelRotationConfig, hub: &HubClient) -> Result<VendorReport> {
    let discovery = &config.vendor_discovery;
    let limit = discovery.hf_listing_limit;
    let mut entries = parse_hub_listing(
        &hub.get_json(&format!(
            "/api/models?pipeline_tag=text-generation&sort=downloads&direction=-1&limit={limit}"
        ))
        .await?,
    );
    entries.extend(parse_hub_listing(
        &hub.get_json(&format!(
            "/api/models?filter=gguf&sort=downloads&direction=-1&limit={limit}"
        ))
        .await?,
    ));
    let client = Client::builder()
        .timeout(Duration::from_secs(config.request_timeout_seconds))
        .user_agent(USER_AGENT)
        .build()?;
    let url = format!("{}/library?sort=popular", discovery.ollama_base);
    let response = client
        .get(&url)
        .send()
        .await
        .map_err(|error| GailError::upstream("ollama.com", None, error.to_string()))?;
    let status = response.status();
    if !status.is_success() {
        return Err(GailError::upstream(
            "ollama.com",
            Some(status),
            format!("GET /library returned {status}"),
        ));
    }
    let html = String::from_utf8_lossy(
        &read_capped(response, MAX_RESPONSE_BYTES)
            .await
            .map_err(|error| GailError::upstream("ollama.com", Some(status), error))?,
    )
    .into_owned();
    let ollama = parse_ollama_library(&html);
    if ollama.is_empty() {
        return Err(GailError::upstream(
            "ollama.com",
            Some(status),
            "the library page listed no models (format changed?)".to_string(),
        ));
    }
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();
    Ok(VendorReport {
        fetched_at: now_rfc3339(),
        fetched_at_unix: now,
        sources: vec![config.hf_api_base.clone(), discovery.ollama_base.clone()],
        families: aggregate(config, &entries, &ollama, now),
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn family_keys_span_versions_sizes_and_variants() {
        for (name, key) in [
            ("Qwen/Qwen4-35B-A3B", Some("qwen")),
            ("qwen2.5-coder", Some("qwen")),
            ("unsloth/Qwen3.8-27B-GGUF", Some("qwen")),
            ("llama3.1", Some("llama")),
            ("meta-llama/Meta-Llama-3-8B-Instruct", Some("llama")),
            ("meta-llama/Llama-4-Scout-17B-16E", Some("llama")),
            ("google/gemma-3-27b-it", Some("gemma")),
            ("gemma3n", Some("gemma")),
            ("openai/gpt-oss-20b", Some("gpt-oss")),
            ("openai-community/gpt2", Some("gpt")),
            (
                "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                Some("mistral"),
            ),
            ("mistral-small3.2", Some("mistral")),
            ("deepseek-r1", Some("deepseek")),
            ("deepseek-ai/DeepSeek-V3.2", Some("deepseek")),
            ("deepseek-coder-v2", Some("deepseek")),
            ("phi4", Some("phi")),
            ("nomic-embed-text", None),
            ("qwen3-vl", None),
            ("qwen2.5vl", None),
            ("llama3.2-vision", None),
            ("bge-m3", None),
            ("glm-ocr", None),
        ] {
            assert_eq!(family_key(name).as_deref(), key, "{name}");
        }
    }

    #[test]
    fn counts_and_the_ollama_library_page_parse() {
        assert_eq!(parse_count("122.1M"), Some(122_100_000));
        assert_eq!(parse_count("9.9K"), Some(9_900));
        assert_eq!(parse_count("1,234"), Some(1_234));
        assert_eq!(parse_count("32M"), Some(32_000_000));
        assert_eq!(parse_count("x"), None);
        // The page's shape as served on 23 December 2026.
        let card = |name: &str, pulls: &str| {
            format!(
                r#"<li class="flex"><a href="/library/{name}" class="group w-full"><div title="{name}"><span class="truncate">{name}</span></div>
                <p class="flex"><span class="flex items-center"><svg></svg>
                <span >{pulls}</span>
                <span class="hidden sm:flex">&nbsp;Pulls</span></span></p></a></li>"#
            )
        };
        let html = [
            card("llama3.1", "122.1M"),
            card("qwen3", "48.9M"),
            card("qwen3", "48.9M"),
            card("gemma3", "42.9M"),
        ]
        .join("\n");
        assert_eq!(
            parse_ollama_library(&html),
            vec![
                ("llama3.1".to_string(), 122_100_000),
                ("qwen3".to_string(), 48_900_000),
                ("gemma3".to_string(), 42_900_000),
            ]
        );
        assert!(parse_ollama_library("<html>changed</html>").is_empty());
    }

    fn entry(
        created: &str,
        id: &str,
        downloads: u64,
        licence: &str,
        base: Option<&str>,
        gguf: bool,
    ) -> Value {
        let mut tags = vec![format!("license:{licence}")];
        if let Some(base) = base {
            tags.push(format!("base_model:{base}"));
            tags.push(format!(
                "base_model:{}:{base}",
                if gguf { "quantized" } else { "finetune" }
            ));
        }
        if gguf {
            tags.push("gguf".to_string());
        }
        json!({
            "id": id,
            "downloads": downloads,
            "tags": tags,
            "pipeline_tag": "text-generation",
            "createdAt": created,
        })
    }

    fn hub_listing() -> Value {
        hub_listing_released("2026-11-01T00:00:00.000Z")
    }

    /// Hub listing entries, the recent ones released at `created`.
    pub(crate) fn hub_listing_released(created: &str) -> Value {
        let recent = |id: &str, downloads, licence, base: Option<&str>, gguf| {
            entry(created, id, downloads, licence, base, gguf)
        };
        let qwen4 = Some("Qwen/Qwen4-35B-A3B");
        let gemma = Some("google/gemma-3-27b-it");
        let gpt_oss = Some("openai/gpt-oss-20b");
        let mistral = Some("mistralai/Mistral-Small-3.2-24B-Instruct-2506");
        Value::Array(vec![
            // A brand-new Qwen release with few downloads of its own.
            recent("Qwen/Qwen4-35B-A3B", 900, "apache-2.0", None, false),
            recent("Qwen/Qwen3-14B", 11_000_000, "apache-2.0", None, false),
            recent("Qwen/Qwen3-8B", 4_700_000, "apache-2.0", None, false),
            recent(
                "unsloth/Qwen4-35B-A3B-GGUF",
                42_000_000,
                "apache-2.0",
                qwen4,
                true,
            ),
            recent(
                "ggml-org/Qwen4-35B-A3B-GGUF",
                1_000_000,
                "apache-2.0",
                qwen4,
                true,
            ),
            recent("google/gemma-3-27b-it", 3_000_000, "gemma", None, false),
            recent(
                "unsloth/gemma-3-27b-it-GGUF",
                2_000_000,
                "gemma",
                gemma,
                true,
            ),
            recent("openai/gpt-oss-20b", 4_900_000, "apache-2.0", None, false),
            recent(
                "ggml-org/gpt-oss-20b-GGUF",
                900_000,
                "apache-2.0",
                gpt_oss,
                true,
            ),
            // An unknown uploader: counted, never trusted for GGUF.
            recent(
                "randomuser/gpt-oss-20b-abliterated-GGUF",
                800_000,
                "apache-2.0",
                gpt_oss,
                true,
            ),
            recent(
                "mistralai/Mistral-Small-3.2-24B-Instruct-2506",
                1_500_000,
                "apache-2.0",
                None,
                false,
            ),
            recent(
                "bartowski/Mistral-Small-3.2-24B-Instruct-2506-GGUF",
                700_000,
                "apache-2.0",
                mistral,
                true,
            ),
            recent("deepseek-ai/DeepSeek-V3.2", 14_000_000, "mit", None, false),
            // Old and tiny: popular, never nominated.
            entry(
                "2022-03-02T23:29:04.000Z",
                "openai-community/gpt2",
                27_000_000,
                "mit",
                None,
                false,
            ),
            // Not a chat LLM.
            recent("BAAI/bge-m3", 9_000_000, "mit", None, false),
        ])
    }

    pub(crate) fn ollama() -> Vec<(String, u64)> {
        vec![
            ("llama3.1".to_string(), 122_100_000),
            ("deepseek-r1".to_string(), 96_200_000),
            ("qwen3".to_string(), 48_900_000),
            ("qwen2.5".to_string(), 52_600_000),
            ("gemma3".to_string(), 42_900_000),
            ("gpt-oss".to_string(), 16_800_000),
            ("mistral".to_string(), 34_500_000),
            ("nomic-embed-text".to_string(), 101_600_000),
        ]
    }

    /// The ollama.com library page for `models`, in its 23 December 2026
    /// shape.
    pub(crate) fn ollama_html(models: &[(String, u64)]) -> String {
        models
            .iter()
            .map(|(name, pulls)| {
                format!(
                    r#"<li class="flex"><a href="/library/{name}" class="group w-full"><div title="{name}"><span class="truncate">{name}</span></div>
                    <p class="flex"><span class="flex items-center"><svg></svg>
                    <span >{:.1}M</span>
                    <span class="hidden sm:flex">&nbsp;Pulls</span></span></p></a></li>"#,
                    *pulls as f64 / 1e6
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn families_are_ranked_by_downloads_over_all_versions() {
        let config = ModelRotationConfig::default();
        let now = 1_798_000_000; // 2026-12-23
        let families = aggregate(&config, &parse_hub_listing(&hub_listing()), &ollama(), now);
        let qwen = families
            .iter()
            .find(|family| family.family == "qwen")
            .unwrap();
        // The new release inherits the family's downloads: every Qwen repo
        // and both ollama models count.
        assert_eq!(
            qwen.hf_downloads_30d,
            900 + 11_000_000 + 4_700_000 + 42_000_000 + 1_000_000
        );
        assert_eq!(qwen.ollama_pulls, 48_900_000 + 52_600_000);
        assert_eq!(qwen.rank, 1);
        assert!(qwen.configured && !qwen.nominated, "already configured");
        assert_eq!(qwen.authors, vec!["Qwen".to_string()]);
        assert_eq!(
            qwen.gguf_publishers,
            vec!["ggml-org".to_string(), "unsloth".to_string()]
        );
        assert!(
            families
                .iter()
                .all(|family| family.family != "bge" && family.family != "nomic")
        );
        // Licence: Apache-2.0/MIT families are eligible; others flagged.
        let gemma = families
            .iter()
            .find(|family| family.family == "gemma")
            .unwrap();
        assert!(!gemma.eligible && !gemma.nominated);
        assert!(gemma.flag.as_deref().unwrap().contains("`gemma`"));
        // Only trusted publishers, never a random uploader.
        let gpt_oss = families
            .iter()
            .find(|family| family.family == "gpt-oss")
            .unwrap();
        assert_eq!(gpt_oss.gguf_publishers, vec!["ggml-org".to_string()]);
        assert!(gpt_oss.nominated);
        let mistral = families
            .iter()
            .find(|family| family.family == "mistral")
            .unwrap();
        assert_eq!(mistral.gguf_publishers, vec!["bartowski".to_string()]);
        assert!(mistral.nominated);
        // MIT, but no GGUF from a trusted publisher in the listings.
        let deepseek = families
            .iter()
            .find(|family| family.family == "deepseek")
            .unwrap();
        assert!(deepseek.eligible && !deepseek.nominated);
        // Popular but nothing released within a year.
        let gpt2 = families
            .iter()
            .find(|family| family.family == "gpt")
            .unwrap();
        assert!(!gpt2.nominated);
        // The ranks are 1..n, by share.
        let ranks: Vec<u32> = families.iter().map(|family| family.rank).collect();
        assert_eq!(ranks, (1..=families.len() as u32).collect::<Vec<_>>());
    }

    #[test]
    fn nominated_families_become_challengers_with_checksums_required() {
        let mut config = ModelRotationConfig::default();
        config.vendor_discovery.max_challengers = 1;
        let report = VendorReport {
            families: aggregate(
                &config,
                &parse_hub_listing(&hub_listing()),
                &ollama(),
                1_798_000_000,
            ),
            ..VendorReport::default()
        };
        let challengers = report.challenger_families(&config.vendor_discovery);
        assert_eq!(challengers.len(), 1, "max_challengers");
        let family = &challengers[0];
        assert!(family.require_sha256 && family.discovered);
        assert!(family.aliases.is_empty(), "challengers never take an alias");
        assert!(!family.authors.is_empty());
        let challenger = |name: &str| {
            VendorReport {
                families: vec![VendorFamily {
                    family: name.to_string(),
                    nominated: true,
                    ..VendorFamily::default()
                }],
                ..VendorReport::default()
            }
            .challenger_families(&VendorDiscoveryConfig::default())
            .remove(0)
        };
        // Sizes are never versions: an unversioned name is the first
        // generation, and a product word may precede the version.
        let gpt_oss = challenger("gpt-oss");
        let generation = super::super::Generation::new;
        assert_eq!(
            gpt_oss.generation_of("openai/gpt-oss-20b"),
            Some(generation(1, 0))
        );
        assert_eq!(
            gpt_oss.generation_of("openai/gpt-oss-2-120b"),
            Some(generation(2, 0))
        );
        assert_eq!(gpt_oss.generation_of("gpt-oss:20b"), Some(generation(1, 0)));
        assert_eq!(gpt_oss.generation_of("openai/whisper-large-v3"), None);
        assert_eq!(gpt_oss.generation_of("openai/gpt-ossify-7b"), None);
        assert_eq!(
            challenger("deepseek").generation_of("deepseek-ai/DeepSeek-V3.2"),
            Some(generation(3, 2))
        );
        let mistral = challenger("mistral");
        assert_eq!(
            mistral.generation_of("mistralai/Mistral-Small-3.2-24B-Instruct-2506"),
            Some(super::super::Generation::new(3, 2))
        );
        assert_eq!(
            challenger("gemma").generation_of("google/gemma-3-27b-it"),
            Some(super::super::Generation::new(3, 0))
        );
    }

    #[test]
    fn untagged_repackers_and_unknown_organisations_are_never_trusted() {
        let config = ModelRotationConfig::default();
        let created = "2026-11-01T00:00:00.000Z";
        let mut listing = hub_listing();
        let extra = [
            // Popular, with no base_model tag: its own id is the origin, so
            // download tallies alone would have made it a trusted publisher.
            entry(
                created,
                "randomuser/gpt-oss-20b-GGUF",
                30_000_000,
                "apache-2.0",
                None,
                true,
            ),
            // A family nobody has allow-listed, even from its own uploader.
            entry(created, "acme/Zorro-2-7B", 9_000_000, "mit", None, false),
            entry(
                created,
                "acme/Zorro-2-7B-GGUF",
                8_000_000,
                "mit",
                None,
                true,
            ),
            entry(
                created,
                "bartowski/Zorro-2-7B-GGUF",
                7_000_000,
                "mit",
                Some("acme/Zorro-2-7B"),
                true,
            ),
        ];
        listing.as_array_mut().unwrap().extend(extra);
        let families = aggregate(
            &config,
            &parse_hub_listing(&listing),
            &ollama(),
            1_798_000_000,
        );
        let find = |name: &str| {
            families
                .iter()
                .find(|family| family.family == name)
                .unwrap()
        };
        let gpt_oss = find("gpt-oss");
        assert_eq!(gpt_oss.authors, vec!["openai".to_string()]);
        assert!(
            gpt_oss.observed_authors.contains(&"randomuser".to_string()),
            "seen, for information"
        );
        assert_eq!(gpt_oss.gguf_publishers, vec!["ggml-org".to_string()]);
        let zorro = find("zorro");
        assert!(zorro.eligible && !zorro.nominated);
        assert!(zorro.authors.is_empty() && zorro.gguf_publishers == vec!["bartowski".to_string()]);
        assert!(
            zorro.flag.as_deref().unwrap().contains("family_orgs.zorro"),
            "{:?}",
            zorro.flag
        );
        // Allow-listing the organisation is the owner's decision; then the
        // family's own GGUF counts too.
        let mut allowed = config.clone();
        allowed
            .vendor_discovery
            .family_orgs
            .insert("zorro".to_string(), vec!["acme".to_string()]);
        let families = aggregate(
            &allowed,
            &parse_hub_listing(&listing),
            &ollama(),
            1_798_000_000,
        );
        let zorro = families
            .iter()
            .find(|family| family.family == "zorro")
            .unwrap();
        assert_eq!(
            zorro.gguf_publishers,
            vec!["acme".to_string(), "bartowski".to_string()]
        );
        assert!(zorro.flag.is_none());
    }

    #[test]
    fn cached_nominations_are_rechecked_against_the_current_configuration() {
        let now = 1_798_000_000;
        let report = VendorReport {
            fetched_at_unix: now,
            families: aggregate(
                &ModelRotationConfig::default(),
                &parse_hub_listing(&hub_listing()),
                &ollama(),
                now,
            ),
            ..VendorReport::default()
        };
        let nominated = |report: &VendorReport| -> Vec<String> {
            let mut names: Vec<String> = report
                .families
                .iter()
                .filter(|family| family.nominated)
                .map(|family| family.family.clone())
                .collect();
            names.sort();
            names
        };
        assert_eq!(nominated(&report), vec!["gpt-oss", "mistral"]);
        // A cache written before the owner excluded a family.
        let mut config = ModelRotationConfig::default();
        config.vendor_discovery.exclude_families = vec!["GPT-OSS".to_string()];
        let mut cached = report.clone();
        cached.renominate(&config, now);
        assert_eq!(nominated(&cached), vec!["mistral"]);
        assert!(
            config
                .with_challengers(Some(&report))
                .family("gpt-oss")
                .is_none(),
            "with_challengers re-checks whatever report it is given"
        );
        // Fewer challengers allowed.
        let mut config = ModelRotationConfig::default();
        config.vendor_discovery.max_challengers = 0;
        let mut cached = report.clone();
        cached.renominate(&config, now);
        assert!(nominated(&cached).is_empty());
        // A narrower licence list.
        let mut config = ModelRotationConfig::default();
        config.vendor_discovery.eligible_licences = vec!["mit".to_string()];
        let mut cached = report.clone();
        cached.renominate(&config, now);
        assert!(nominated(&cached).is_empty());
        assert!(cached.family("mistral").unwrap().flag.is_some());
        // A cache from before the publisher evidence was stored trusts
        // nobody until the next refresh.
        let mut old = serde_json::to_value(&report).unwrap();
        for family in old["families"].as_array_mut().unwrap() {
            family.as_object_mut().unwrap().remove("gguf_seen");
        }
        let mut old: VendorReport = serde_json::from_value(old).unwrap();
        old.renominate(&ModelRotationConfig::default(), now);
        assert!(nominated(&old).is_empty());
        // Staleness: a stale ranking nominates nothing.
        let discovery = VendorDiscoveryConfig::default();
        assert!(!report.is_stale(&discovery, now + 6 * 86_400));
        assert!(report.is_stale(&discovery, now + 8 * 86_400));
        let mut stale = report.clone();
        stale.renominate(&ModelRotationConfig::default(), now + 6 * 86_400);
        assert_eq!(nominated(&stale), vec!["gpt-oss", "mistral"]);
        stale.renominate(&ModelRotationConfig::default(), now + 8 * 86_400);
        assert!(nominated(&stale).is_empty());
    }

    #[test]
    fn challengers_check_each_release_under_its_own_licence() {
        let config = ModelRotationConfig::default();
        let report = VendorReport {
            families: aggregate(
                &config,
                &parse_hub_listing(&hub_listing()),
                &ollama(),
                1_798_000_000,
            ),
            ..VendorReport::default()
        };
        let challengers = report.challenger_families(&config.vendor_discovery);
        assert!(!challengers.is_empty());
        for family in challengers {
            assert_eq!(
                family.eligible_licences, config.vendor_discovery.eligible_licences,
                "{}",
                family.name
            );
        }
        // Configured families keep the owner's choice (no check).
        assert!(config.family("qwen").unwrap().eligible_licences.is_empty());
    }
}
