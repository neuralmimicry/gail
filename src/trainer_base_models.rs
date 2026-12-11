//! Base-model families the Gail trainer can fine-tune.
//!
//! The trainer is configured with a serving tag (`trainer.ollama_base_model`,
//! for example `qwen3.5:4b`). Training, adapter conversion and serving each
//! need facts that the tag alone does not carry: the Hugging Face repository
//! the PEFT trainer loads, whether the adapter must be converted to a GGUF
//! LoRA before llama.cpp/Ollama can load it, how the tokenizer is loaded, and
//! whether the base is too large to train without an explicit opt-in. This
//! table is the single Rust-side source of those facts.
//!
//! The Python PEFT runner (`scripts/trainer/qlora_sft.py`) selects LoRA target
//! modules and tokenizer handling from the checkpoint's `model_type`, because
//! the Slurm job passes it a local snapshot directory rather than a tag. Its
//! Qwen4 target expression must equal [`QWEN4_MOE_LORA_TARGET_REGEX`]; a unit
//! test below checks that the two copies agree.

/// LoRA targets for Qwen4 MoE checkpoints: full-attention projections, the
/// gated-delta-net output projection and the shared expert.
///
/// Excluded on purpose:
/// - `linear_attn.in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b`: the
///   llama.cpp converter merges these into `attn_qkv_gate` and `ssm_beta_alpha`
///   in the base GGUF, so an adapter tensor for them has no base tensor and
///   llama.cpp refuses the adapter ("does not exist in base model").
/// - routed experts (`mlp.experts.gate_up_proj`, `down_proj`): fused 3-D
///   parameters, not `nn.Linear`; bitsandbytes does not quantise them and the
///   pinned llama.cpp LoRA converter cannot export PEFT parameter adapters.
/// - router, shared-expert gate, hyper-connections, PLE n-gram table, QSA
///   indexer, embeddings, `lm_head`, vision tower and MTP head.
pub const QWEN4_MOE_LORA_TARGET_REGEX: &str = r"(?:model\.)?(?:language_model\.)?layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.out_proj|mlp\.shared_expert\.(?:gate_proj|up_proj|down_proj))";

/// How the trainer selects LoRA target modules for a family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LoraTargets {
    /// Every module whose leaf name is one of these.
    Leaves(&'static [&'static str]),
    /// Full module names matched by this regular expression (PEFT `fullmatch`).
    Regex(&'static str),
}

/// Facts shared by every size of one model family.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseModelFamily {
    /// Stable key used in logs, errors and documentation.
    pub key: &'static str,
    /// Hugging Face `model_type` values of the checkpoint (top level and text).
    pub hf_model_types: &'static [&'static str],
    pub lora_targets: LoraTargets,
    /// Tokenizer subfolder inside the HF repository, if not the root.
    pub tokenizer_subfolder: Option<&'static str>,
    /// Whether loading the tokenizer or model needs repository code.
    pub trust_remote_code: bool,
    /// Where the chat template used for training comes from.
    pub chat_template: &'static str,
    /// Ollama cannot import this family's Safetensors adapters; the adapter
    /// must be converted to a GGUF LoRA (see `trainer.ollama_adapter_conversion_command`).
    pub requires_gguf_adapter: bool,
    /// Training needs far more memory than the 4B default; refused unless
    /// `trainer.allow_heavy_base_models` is set.
    pub heavy: bool,
    /// First Transformers release that loads the checkpoint, if newer than
    /// the trainer's general floor.
    pub min_transformers: Option<&'static str>,
    /// First llama.cpp release (`bNNNNN`) that converts and serves the family.
    pub min_llama_cpp_release: Option<u32>,
}

/// One size of a family, keyed by its serving tag.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseModelVariant {
    pub ollama_tag: &'static str,
    pub hf_repo: &'static str,
    /// GGUF repository the serving hosts load the base from, when known.
    pub gguf_repo: Option<&'static str>,
    pub family: &'static BaseModelFamily,
}

const DENSE_LEAVES: &[&str] = &[
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

pub const QWEN25_CODER: BaseModelFamily = BaseModelFamily {
    key: "qwen2.5-coder",
    hf_model_types: &["qwen2"],
    lora_targets: LoraTargets::Leaves(DENSE_LEAVES),
    tokenizer_subfolder: None,
    trust_remote_code: true,
    chat_template: "tokenizer_config.json",
    requires_gguf_adapter: false,
    heavy: false,
    min_transformers: None,
    min_llama_cpp_release: None,
};

pub const QWEN25: BaseModelFamily = BaseModelFamily {
    key: "qwen2.5",
    ..QWEN25_CODER
};

pub const QWEN35: BaseModelFamily = BaseModelFamily {
    key: "qwen3.5",
    hf_model_types: &["qwen3_5", "qwen3_5_text"],
    lora_targets: LoraTargets::Leaves(DENSE_LEAVES),
    tokenizer_subfolder: None,
    trust_remote_code: true,
    chat_template: "tokenizer_config.json",
    requires_gguf_adapter: true,
    heavy: false,
    min_transformers: None,
    min_llama_cpp_release: None,
};

pub const QWEN4_MOE: BaseModelFamily = BaseModelFamily {
    key: "qwen4-moe",
    hf_model_types: &["qwen4_moe", "qwen4_moe_text"],
    lora_targets: LoraTargets::Regex(QWEN4_MOE_LORA_TARGET_REGEX),
    // The repository root tokenizer is a tiktoken class that needs
    // trust_remote_code; tokenizer-compat/ holds the same BPE vocabulary as a
    // standard tokenizer.json plus the Jinja chat template llama.cpp embeds.
    tokenizer_subfolder: Some("tokenizer-compat"),
    trust_remote_code: false,
    chat_template: "tokenizer-compat/chat_template.jinja",
    requires_gguf_adapter: true,
    heavy: true,
    min_transformers: Some("5.26.0"),
    min_llama_cpp_release: Some(13_141),
};

pub const VARIANTS: &[BaseModelVariant] = &[
    BaseModelVariant {
        ollama_tag: "qwen2.5-coder:0.5b",
        hf_repo: "Qwen/Qwen2.5-Coder-0.5B",
        gguf_repo: None,
        family: &QWEN25_CODER,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5-coder:1.5b",
        hf_repo: "Qwen/Qwen2.5-Coder-1.5B",
        gguf_repo: None,
        family: &QWEN25_CODER,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5-coder:3b",
        hf_repo: "Qwen/Qwen2.5-Coder-3B",
        gguf_repo: None,
        family: &QWEN25_CODER,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5-coder:7b",
        hf_repo: "Qwen/Qwen2.5-Coder-7B",
        gguf_repo: None,
        family: &QWEN25_CODER,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5:0.5b",
        hf_repo: "Qwen/Qwen2.5-0.5B",
        gguf_repo: None,
        family: &QWEN25,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5:1.5b",
        hf_repo: "Qwen/Qwen2.5-1.5B",
        gguf_repo: None,
        family: &QWEN25,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5:3b",
        hf_repo: "Qwen/Qwen2.5-3B",
        gguf_repo: None,
        family: &QWEN25,
    },
    BaseModelVariant {
        ollama_tag: "qwen2.5:7b",
        hf_repo: "Qwen/Qwen2.5-7B",
        gguf_repo: None,
        family: &QWEN25,
    },
    BaseModelVariant {
        ollama_tag: "qwen3.5:0.8b",
        hf_repo: "Qwen/Qwen3.5-0.8B",
        gguf_repo: None,
        family: &QWEN35,
    },
    BaseModelVariant {
        ollama_tag: "qwen3.5:2b",
        hf_repo: "Qwen/Qwen3.5-2B",
        gguf_repo: None,
        family: &QWEN35,
    },
    BaseModelVariant {
        ollama_tag: "qwen3.5:4b",
        hf_repo: "Qwen/Qwen3.5-4B",
        gguf_repo: None,
        family: &QWEN35,
    },
    // Qwen published no smaller Qwen4 checkpoint: on 2026-12-10 the Qwen
    // organisation lists only Qwen4-35B-A3B and its FP8 variant.
    BaseModelVariant {
        ollama_tag: "qwen4:35b-a3b",
        hf_repo: "Qwen/Qwen4-35B-A3B",
        gguf_repo: Some("ggml-org/Qwen4-35B-A3B-GGUF"),
        family: &QWEN4_MOE,
    },
];

/// Family of a lowercased model name such as `qwen3.5:4b`, `qwen4-35b-a3b`.
fn family_from_name(name: &str) -> Option<&'static BaseModelFamily> {
    // `qwen4` must not match a hypothetical `qwen40`, hence the digit check.
    let starts = |prefix: &str| {
        name.strip_prefix(prefix)
            .is_some_and(|rest| !rest.starts_with(|character: char| character.is_ascii_digit()))
    };
    if starts("qwen4") {
        Some(&QWEN4_MOE)
    } else if starts("qwen3.5") || starts("qwen3_5") || starts("qwen3-5") {
        Some(&QWEN35)
    } else if starts("qwen2.5-coder") || starts("qwen2_5_coder") {
        Some(&QWEN25_CODER)
    } else if starts("qwen2.5") || starts("qwen2_5") {
        Some(&QWEN25)
    } else {
        None
    }
}

/// Find a variant by serving tag or Hugging Face repository (case-insensitive).
pub fn variant(base_model: &str) -> Option<&'static BaseModelVariant> {
    let wanted = base_model.trim().to_ascii_lowercase();
    if wanted.is_empty() {
        return None;
    }
    VARIANTS.iter().find(|variant| {
        variant.ollama_tag == wanted || variant.hf_repo.to_ascii_lowercase() == wanted
    })
}

/// Find the family of a tag, Hugging Face repository or local snapshot path.
///
/// Known variants resolve exactly. Unknown sizes resolve by name so that, for
/// example, a future `qwen4:9b` is still treated as Qwen4 (GGUF conversion
/// required, heavy until proven otherwise) rather than as a dense model.
pub fn family(base_model: &str) -> Option<&'static BaseModelFamily> {
    if let Some(variant) = variant(base_model) {
        return Some(variant.family);
    }
    // A Hugging Face cache path ends in models--Org--Name/snapshots/<sha>;
    // a repository is Org/Name; a provider model may be provider/tag@host.
    // Use the model name in every case.
    let lowered = base_model.trim().to_ascii_lowercase();
    lowered
        .split('/')
        .rev()
        .filter(|part| part.starts_with("models--") || part.starts_with("qwen"))
        .map(|part| part.rsplit("--").next().unwrap_or(part))
        .find_map(family_from_name)
}

/// Hugging Face repository for a serving tag, when the size is known.
pub fn hf_repo(base_model: &str) -> Option<&'static str> {
    variant(base_model).map(|variant| variant.hf_repo)
}

/// Whether the family's Safetensors adapters must become GGUF LoRAs first.
pub fn requires_gguf_adapter(base_model: &str) -> bool {
    family(base_model).is_some_and(|family| family.requires_gguf_adapter)
}

/// Refuse heavy bases unless the operator opted in.
pub fn check_heavy_opt_in(base_model: &str, allow_heavy: bool) -> Result<(), String> {
    match family(base_model) {
        Some(family) if family.heavy && !allow_heavy => Err(format!(
            "trainer base model {base_model} is a {} checkpoint; LoRA training it needs far more memory than the estate's GPUs or CPU Slurm ranks provide (see docs/trainer-base-models.md). Set trainer.allow_heavy_base_models: true only on hardware sized for it",
            family.key
        )),
        _ => Ok(()),
    }
}

/// Refuse an override that names a different family from the serving tag.
///
/// The PEFT base and the GGUF conversion base must be the model the adapter
/// will be loaded on. An environment override left at an older default (for
/// example `Qwen/Qwen3.5-4B` after the tag moved to Qwen4) would otherwise
/// train or convert against the wrong architecture.
pub fn check_same_family(serving_tag: &str, hf_model: &str) -> Result<(), String> {
    match (family(serving_tag), family(hf_model)) {
        (Some(expected), Some(actual)) if expected.key != actual.key => Err(format!(
            "Hugging Face base {hf_model} is a {} model but the trainer base {serving_tag} is {}; update the override (GAIL_TRAIN_HF_BASE_MODEL / GAIL_GGUF_BASE_MODEL_ID) to match",
            actual.key, expected.key
        )),
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_base_stays_qwen35_4b_and_maps_to_hf() {
        let variant = variant("qwen3.5:4b").expect("qwen3.5:4b is known");
        assert_eq!(variant.hf_repo, "Qwen/Qwen3.5-4B");
        assert_eq!(variant.family.key, "qwen3.5");
        assert!(!variant.family.heavy);
        assert!(variant.family.requires_gguf_adapter);
    }

    #[test]
    fn qwen4_tag_maps_to_hf_and_gguf_repositories() {
        let variant = variant(" Qwen4:35B-A3B ").expect("qwen4:35b-a3b is known");
        assert_eq!(variant.hf_repo, "Qwen/Qwen4-35B-A3B");
        assert_eq!(variant.gguf_repo, Some("ggml-org/Qwen4-35B-A3B-GGUF"));
        assert_eq!(variant.family.key, "qwen4-moe");
        assert_eq!(variant.family.tokenizer_subfolder, Some("tokenizer-compat"));
        assert!(!variant.family.trust_remote_code);
        assert_eq!(variant.family.min_transformers, Some("5.26.0"));
        assert_eq!(variant.family.min_llama_cpp_release, Some(13_141));
        assert_eq!(hf_repo("Qwen/Qwen4-35B-A3B"), Some("Qwen/Qwen4-35B-A3B"));
    }

    #[test]
    fn families_resolve_from_tags_repositories_and_snapshot_paths() {
        assert_eq!(family("qwen4:9b").map(|f| f.key), Some("qwen4-moe"));
        assert_eq!(
            family("/srv/cache/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b8").map(|f| f.key),
            Some("qwen4-moe")
        );
        assert_eq!(family("Qwen/Qwen3.5-9B").map(|f| f.key), Some("qwen3.5"));
        assert_eq!(family("qwen3.5:9b").map(|f| f.key), Some("qwen3.5"));
        assert_eq!(
            family("qwen2.5-coder:14b").map(|f| f.key),
            Some("qwen2.5-coder")
        );
        assert_eq!(family("qwen2.5:14b").map(|f| f.key), Some("qwen2.5"));
        assert_eq!(
            family("openai/qwen3.5:9b@192_168_1_68_18080_v1").map(|f| f.key),
            Some("qwen3.5")
        );
        assert_eq!(
            family("hf.co/unsloth/Qwen3.5-4B-GGUF:Q4_K_M").map(|f| f.key),
            Some("qwen3.5")
        );
        assert_eq!(family("qwen3:32b"), None);
        assert_eq!(family("qwen40:1b"), None);
        assert_eq!(family("llama3.2:3b"), None);
        assert_eq!(family(""), None);
    }

    #[test]
    fn gguf_conversion_is_required_for_hybrid_and_moe_qwen() {
        assert!(requires_gguf_adapter("qwen3.5:4b"));
        assert!(requires_gguf_adapter("qwen4:35b-a3b"));
        assert!(!requires_gguf_adapter("qwen2.5-coder:1.5b"));
        assert!(!requires_gguf_adapter("llama3.2:3b"));
    }

    #[test]
    fn heavy_bases_need_an_explicit_opt_in() {
        let error = check_heavy_opt_in("qwen4:35b-a3b", false).expect_err("refused");
        assert!(error.contains("qwen4-moe"));
        assert!(error.contains("allow_heavy_base_models"));
        check_heavy_opt_in("qwen4:35b-a3b", true).expect("opted in");
        check_heavy_opt_in("qwen3.5:4b", false).expect("4B is not heavy");
        check_heavy_opt_in("unknown:1b", false).expect("unknown is not gated");
    }

    #[test]
    fn overrides_must_name_the_serving_family() {
        check_same_family("qwen4:35b-a3b", "Qwen/Qwen4-35B-A3B").expect("same family");
        check_same_family(
            "qwen3.5:4b",
            "/srv/models--Qwen--Qwen3.5-4B/snapshots/851bf6e8",
        )
        .expect("snapshot path of the same family");
        check_same_family("custom:1b", "Qwen/Qwen3.5-4B").expect("unknown tag is not checked");
        let error = check_same_family("qwen4:35b-a3b", "Qwen/Qwen3.5-4B").expect_err("mismatch");
        assert!(error.contains("qwen3.5") && error.contains("qwen4-moe"));
    }

    #[test]
    fn every_variant_tag_is_lowercase_and_unique() {
        let mut seen = std::collections::BTreeSet::new();
        for variant in VARIANTS {
            assert_eq!(variant.ollama_tag, variant.ollama_tag.to_ascii_lowercase());
            assert!(seen.insert(variant.ollama_tag), "{}", variant.ollama_tag);
            assert!(variant.hf_repo.contains('/'));
            assert_eq!(family(variant.ollama_tag), Some(variant.family));
        }
    }

    #[test]
    fn python_runner_uses_the_same_qwen4_targets() {
        let runner = include_str!("../scripts/trainer/qlora_sft.py");
        let quoted = format!("r\"{QWEN4_MOE_LORA_TARGET_REGEX}\"");
        assert!(
            runner.contains(&quoted),
            "qlora_sft.py must define the Qwen4 target regex {quoted}"
        );
    }
}
