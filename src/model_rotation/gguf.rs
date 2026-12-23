//! Minimal GGUF header reader: `general.architecture` from the first shard,
//! a check that a llama.cpp build knows that architecture, and the tensor
//! table of every shard, which [`classify`] turns into tensor classes
//! (dense, routed experts, lazy tables, embeddings) for the per-tier fit.
//!
//! Headers are parsed from a byte prefix, so the catalog can read them with
//! HTTP range requests on each shard's first few hundred KiB instead of
//! downloading the model.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

use regex::Regex;
use serde::{Deserialize, Serialize};

const MAX_STRING_BYTES: u64 = 1 << 20;
const MAX_KV: u64 = 100_000;
/// Arrays nested deeper than this are rejected (real files nest at most
/// one level; a crafted header must not exhaust the stack or memory).
const MAX_ARRAY_DEPTH: usize = 8;

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut buffer = [0u8; 4];
    reader.read_exact(&mut buffer)?;
    Ok(u32::from_le_bytes(buffer))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut buffer = [0u8; 8];
    reader.read_exact(&mut buffer)?;
    Ok(u64::from_le_bytes(buffer))
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

fn read_string(reader: &mut impl Read) -> io::Result<String> {
    let length = read_u64(reader)?;
    if length > MAX_STRING_BYTES {
        return Err(invalid("GGUF string too long"));
    }
    let mut buffer = vec![0u8; length as usize];
    reader.read_exact(&mut buffer)?;
    String::from_utf8(buffer).map_err(|_| invalid("GGUF string is not UTF-8"))
}

fn skip(reader: &mut impl Read, bytes: u64) -> io::Result<()> {
    let copied = io::copy(&mut reader.take(bytes), &mut io::sink())?;
    if copied != bytes {
        return Err(invalid("GGUF value truncated"));
    }
    Ok(())
}

fn scalar_size(value_type: u32) -> Option<u64> {
    match value_type {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

/// Skip one metadata value without recursion: nested arrays are walked
/// with an explicit stack of (element type, elements left).
fn skip_value(reader: &mut impl Read, value_type: u32) -> io::Result<()> {
    let mut stack: Vec<(u32, u64)> = Vec::new();
    let mut next = Some(value_type);
    loop {
        if let Some(value_type) = next.take() {
            if let Some(size) = scalar_size(value_type) {
                skip(reader, size)?;
            } else {
                match value_type {
                    8 => {
                        let length = read_u64(reader)?;
                        skip(reader, length)?;
                    }
                    9 => {
                        let element_type = read_u32(reader)?;
                        let count = read_u64(reader)?;
                        if let Some(size) = scalar_size(element_type) {
                            skip(reader, size.saturating_mul(count))?;
                        } else if stack.len() >= MAX_ARRAY_DEPTH {
                            return Err(invalid("GGUF arrays nested too deeply"));
                        } else {
                            stack.push((element_type, count));
                        }
                    }
                    _ => return Err(invalid("unknown GGUF value type")),
                }
            }
        }
        match stack.last_mut() {
            None => return Ok(()),
            Some((_, 0)) => {
                stack.pop();
            }
            Some((element_type, left)) => {
                *left -= 1;
                next = Some(*element_type);
            }
        }
    }
}

/// Read `general.architecture` from a GGUF file's metadata.
pub fn read_architecture(path: &Path) -> io::Result<Option<String>> {
    let mut reader = BufReader::new(File::open(path)?);
    read_architecture_from(&mut reader)
}

pub fn read_architecture_from(reader: &mut impl Read) -> io::Result<Option<String>> {
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != b"GGUF" {
        return Err(invalid("not a GGUF file"));
    }
    let version = read_u32(reader)?;
    if version < 2 {
        return Err(invalid("GGUF v1 is not supported"));
    }
    let _tensor_count = read_u64(reader)?;
    let kv_count = read_u64(reader)?.min(MAX_KV);
    for _ in 0..kv_count {
        let key = read_string(reader)?;
        let value_type = read_u32(reader)?;
        if key == "general.architecture" && value_type == 8 {
            return read_string(reader).map(Some);
        }
        skip_value(reader, value_type)?;
    }
    Ok(None)
}

/// Block size (elements) and bytes per block of a ggml tensor type, for the
/// types GGUF files use today. `None` for types this reader does not know;
/// their sizes come from the tensor offsets instead.
pub fn ggml_type_size(ggml_type: u32) -> Option<(u64, u64)> {
    Some(match ggml_type {
        0 => (1, 4),     // F32
        1 => (1, 2),     // F16
        2 => (32, 18),   // Q4_0
        3 => (32, 20),   // Q4_1
        6 => (32, 22),   // Q5_0
        7 => (32, 24),   // Q5_1
        8 => (32, 34),   // Q8_0
        9 => (32, 36),   // Q8_1
        10 => (256, 84), // Q2_K
        11 => (256, 110),
        12 => (256, 144),
        13 => (256, 176),
        14 => (256, 210),
        15 => (256, 292),
        16 => (256, 66), // IQ2_XXS
        17 => (256, 74),
        18 => (256, 98),
        19 => (256, 50),
        20 => (32, 18), // IQ4_NL
        21 => (256, 110),
        22 => (256, 82),
        23 => (256, 136),
        24 => (1, 1), // I8
        25 => (1, 2),
        26 => (1, 4),
        27 => (1, 8),
        28 => (1, 8), // F64
        29 => (256, 56),
        30 => (1, 2), // BF16
        34 => (256, 54),
        35 => (256, 66),
        39 => (32, 17), // MXFP4
        _ => return None,
    })
}

/// One entry of a shard's tensor table.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub ggml_type: u32,
    pub elements: u64,
    /// Offset from the start of the shard's data section.
    pub offset: u64,
    /// Size in bytes; from the type table, else from the next offset.
    pub bytes: Option<u64>,
}

/// What a byte prefix of one GGUF shard says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GgufHeader {
    pub architecture: Option<String>,
    /// Integer metadata (`<arch>.expert_count`, `split.count`, ...).
    pub ints: BTreeMap<String, i64>,
    pub tensor_count: u64,
    pub tensors: Vec<TensorInfo>,
    /// Every tensor-table entry was read.
    pub complete: bool,
    /// The prefix reached the `tokenizer.*` keys, so every architecture key
    /// (they come first) has been read.
    pub reached_tokenizer: bool,
    /// Bytes of header read when complete (data starts at the next
    /// `general.alignment` boundary).
    pub header_len: u64,
}

impl GgufHeader {
    /// Enough of this shard for classification: the full tensor table, or,
    /// for a metadata-only first shard, every architecture key.
    pub fn sufficient(&self) -> bool {
        self.complete || (self.tensor_count == 0 && self.reached_tokenizer)
    }

    pub fn arch_int(&self, key: &str) -> Option<i64> {
        let arch = self.architecture.as_deref()?;
        self.ints.get(&format!("{arch}.{key}")).copied()
    }
}

struct Cursor<'a> {
    bytes: &'a [u8],
    position: usize,
}

/// The prefix ended before the value did.
struct Truncated;

impl<'a> Cursor<'a> {
    fn take(&mut self, count: u64) -> Result<&'a [u8], Truncated> {
        let count = usize::try_from(count).map_err(|_| Truncated)?;
        let end = self.position.checked_add(count).ok_or(Truncated)?;
        if end > self.bytes.len() {
            return Err(Truncated);
        }
        let slice = &self.bytes[self.position..end];
        self.position = end;
        Ok(slice)
    }

    fn u32(&mut self) -> Result<u32, Truncated> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }

    fn u64(&mut self) -> Result<u64, Truncated> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }

    fn string(&mut self) -> Result<Result<String, &'static str>, Truncated> {
        let length = self.u64()?;
        if length > MAX_STRING_BYTES {
            return Ok(Err("GGUF string too long"));
        }
        let raw = self.take(length)?;
        Ok(String::from_utf8(raw.to_vec()).map_err(|_| "GGUF string is not UTF-8"))
    }
}

enum Step<T> {
    Value(T),
    Truncated,
    Invalid(&'static str),
}

fn integer_value(cursor: &mut Cursor<'_>, value_type: u32) -> Result<Option<i64>, Truncated> {
    Ok(match value_type {
        0 => Some(cursor.take(1)?[0] as i64),
        1 => Some(cursor.take(1)?[0] as i8 as i64),
        2 => Some(u16::from_le_bytes(cursor.take(2)?.try_into().unwrap()) as i64),
        3 => Some(i16::from_le_bytes(cursor.take(2)?.try_into().unwrap()) as i64),
        4 => Some(cursor.u32()? as i64),
        5 => Some(cursor.u32()? as i32 as i64),
        10 => i64::try_from(cursor.u64()?).ok(),
        11 => Some(cursor.u64()? as i64),
        _ => None,
    })
}

/// [`skip_value`] over a byte prefix (iterative, depth-limited).
fn skip_cursor_value(cursor: &mut Cursor<'_>, value_type: u32) -> Step<()> {
    let mut stack: Vec<(u32, u64)> = Vec::new();
    let mut next = Some(value_type);
    loop {
        if let Some(value_type) = next.take() {
            let step = if let Some(size) = scalar_size(value_type) {
                cursor.take(size).map(|_| ())
            } else {
                match value_type {
                    8 => cursor
                        .u64()
                        .and_then(|length| cursor.take(length).map(|_| ())),
                    9 => match cursor.u32().and_then(|t| Ok((t, cursor.u64()?))) {
                        Ok((element_type, count)) => {
                            if let Some(size) = scalar_size(element_type) {
                                cursor.take(size.saturating_mul(count)).map(|_| ())
                            } else if stack.len() >= MAX_ARRAY_DEPTH {
                                return Step::Invalid("GGUF arrays nested too deeply");
                            } else {
                                stack.push((element_type, count));
                                Ok(())
                            }
                        }
                        Err(Truncated) => Err(Truncated),
                    },
                    _ => return Step::Invalid("unknown GGUF value type"),
                }
            };
            if step.is_err() {
                return Step::Truncated;
            }
        }
        match stack.last_mut() {
            None => return Step::Value(()),
            Some((_, 0)) => {
                stack.pop();
            }
            Some((element_type, left)) => {
                *left -= 1;
                next = Some(*element_type);
            }
        }
    }
}

/// Parse as much of a GGUF header as `bytes` (a prefix of the shard) holds.
/// A short prefix is not an error: the result says whether it was
/// [`GgufHeader::sufficient`]. Malformed data is an error.
pub fn parse_header(bytes: &[u8]) -> io::Result<GgufHeader> {
    let mut cursor = Cursor { bytes, position: 0 };
    let mut header = GgufHeader::default();
    let truncated = |header: GgufHeader| Ok(header);
    let Ok(magic) = cursor.take(4) else {
        return truncated(header);
    };
    if magic != b"GGUF" {
        return Err(invalid("not a GGUF file"));
    }
    let Ok(version) = cursor.u32() else {
        return truncated(header);
    };
    if version < 2 {
        return Err(invalid("GGUF v1 is not supported"));
    }
    let (Ok(tensor_count), Ok(kv_count)) = (cursor.u64(), cursor.u64()) else {
        return truncated(header);
    };
    header.tensor_count = tensor_count;
    for _ in 0..kv_count.min(MAX_KV) {
        let key = match cursor.string() {
            Ok(Ok(key)) => key,
            Ok(Err(message)) => return Err(invalid(message)),
            Err(Truncated) => return truncated(header),
        };
        if key.starts_with("tokenizer.") {
            header.reached_tokenizer = true;
        }
        let Ok(value_type) = cursor.u32() else {
            return truncated(header);
        };
        if key == "general.architecture" && value_type == 8 {
            match cursor.string() {
                Ok(Ok(value)) => header.architecture = Some(value),
                Ok(Err(message)) => return Err(invalid(message)),
                Err(Truncated) => return truncated(header),
            }
            continue;
        }
        let start = cursor.position;
        match integer_value(&mut cursor, value_type) {
            Ok(Some(value)) => {
                header.ints.insert(key, value);
                continue;
            }
            Ok(None) => cursor.position = start,
            Err(Truncated) => return truncated(header),
        }
        match skip_cursor_value(&mut cursor, value_type) {
            Step::Value(()) => {}
            Step::Truncated => return truncated(header),
            Step::Invalid(message) => return Err(invalid(message)),
        }
    }
    for _ in 0..tensor_count.min(1_000_000) {
        let name = match cursor.string() {
            Ok(Ok(name)) => name,
            Ok(Err(message)) => return Err(invalid(message)),
            Err(Truncated) => return truncated(header),
        };
        let Ok(dims) = cursor.u32() else {
            return truncated(header);
        };
        if dims > 8 {
            return Err(invalid("GGUF tensor has too many dimensions"));
        }
        let mut elements: u64 = 1;
        for _ in 0..dims {
            let Ok(dim) = cursor.u64() else {
                return truncated(header);
            };
            elements = elements.saturating_mul(dim);
        }
        let (Ok(ggml_type), Ok(offset)) = (cursor.u32(), cursor.u64()) else {
            return truncated(header);
        };
        let bytes = ggml_type_size(ggml_type)
            .filter(|(block, _)| *block > 0 && elements.is_multiple_of(*block))
            .map(|(block, size)| elements / block * size);
        header.tensors.push(TensorInfo {
            name,
            ggml_type,
            elements,
            offset,
            bytes,
        });
    }
    header.complete = true;
    header.header_len = cursor.position as u64;
    // Tensors of unknown types: size from the next tensor's offset.
    let mut order: Vec<usize> = (0..header.tensors.len()).collect();
    order.sort_by_key(|index| header.tensors[*index].offset);
    for pair in order.windows(2) {
        let (this, next) = (pair[0], pair[1]);
        if header.tensors[this].bytes.is_none() {
            let delta = header.tensors[next]
                .offset
                .saturating_sub(header.tensors[this].offset);
            header.tensors[this].bytes = Some(delta);
        }
    }
    Ok(header)
}

/// Tensor classes of one quantisation, summed over its shards.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct TensorClasses {
    pub architecture: Option<String>,
    /// Attention/recurrent mixing, norms, routers, shared experts and small
    /// per-layer projections: read for every token.
    pub dense_bytes: u64,
    /// Routed expert banks: `expert_used_count / expert_count` of each layer's
    /// bank is read per token.
    pub expert_bytes: u64,
    /// Lazily read tables (per-layer n-gram embeddings, engrams): a few rows
    /// per token.
    pub lazy_bytes: u64,
    /// Token embedding table (one row per token; llama.cpp keeps it on the CPU).
    pub embedding_bytes: u64,
    /// Output head, read for every token (0 when tied to the embedding).
    pub output_bytes: u64,
    /// Tensors whose size could not be determined (left out above).
    pub unknown_tensors: u32,
    pub block_count: Option<u32>,
    /// Layers that carry routed expert banks.
    pub expert_layers: u32,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    /// Rows of the lazy tables read per token (PLE: heads x (n-gram - 1)).
    pub lazy_rows_per_token: Option<u32>,
    /// KV cache and recurrent-state geometry, when the header gives it.
    pub kv: Option<KvGeometry>,
    /// [`CLASSES_VERSION`] of the classifier that produced these classes.
    pub version: u32,
}

/// Bump when [`classify`] learns something new, so cached classes are
/// re-read from the headers.
pub const CLASSES_VERSION: u32 = 2;

/// What the KV cache and the recurrent state cost per token / sequence.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct KvGeometry {
    /// Layers with full attention (each holds K and V for every token).
    pub attention_layers: u32,
    pub head_count_kv: u32,
    pub key_length: u32,
    pub value_length: u32,
    /// Sparse-attention indexer keys per attention layer and token.
    pub indexer_key_length: u32,
    /// Recurrent (linear-attention / SSM) layers and the f32 state each
    /// holds per sequence.
    pub recurrent_layers: u32,
    pub recurrent_state_bytes_per_layer: u64,
}

/// Bytes per element of a llama.cpp KV cache type (`-ctk` / `-ctv`).
pub fn cache_type_bytes(cache_type: Option<&str>) -> f64 {
    match cache_type
        .unwrap_or("f16")
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "f32" => 4.0,
        "q8_0" => 34.0 / 32.0,
        "q5_0" => 22.0 / 32.0,
        "q5_1" => 24.0 / 32.0,
        "q4_0" | "iq4_nl" => 18.0 / 32.0,
        "q4_1" => 20.0 / 32.0,
        _ => 2.0,
    }
}

impl KvGeometry {
    /// KV cache plus recurrent state for `ctx` tokens over `parallel`
    /// sequences, bytes (llama-server allocates the whole `-c` up front).
    pub fn bytes(&self, ctx: u32, parallel: u32, k_bytes: f64, v_bytes: f64) -> f64 {
        let per_token = self.attention_layers as f64
            * (self.head_count_kv as f64
                * (self.key_length as f64 * k_bytes + self.value_length as f64 * v_bytes)
                + self.indexer_key_length as f64 * k_bytes);
        per_token * ctx as f64
            + self.recurrent_layers as f64
                * self.recurrent_state_bytes_per_layer as f64
                * parallel.max(1) as f64
    }

    /// From a header's integer metadata (`None` when the attention shape is
    /// missing, e.g. per-layer arrays this reader does not keep).
    pub fn from_header(meta: &GgufHeader) -> Option<Self> {
        let positive = |key: &str| {
            meta.arch_int(key)
                .filter(|value| *value > 0)
                .and_then(|value| u32::try_from(value).ok())
        };
        let blocks = positive("block_count")?;
        let head_count_kv =
            positive("attention.head_count_kv").or(positive("attention.head_count"))?;
        let head_dim = positive("embedding_length")
            .zip(positive("attention.head_count"))
            .map(|(embedding, heads)| embedding / heads);
        let key_length = positive("attention.key_length").or(head_dim)?;
        let value_length = positive("attention.value_length").unwrap_or(key_length);
        // Hybrid models (Qwen3-Next style): every `full_attention_interval`th
        // layer attends; the others carry recurrent state.
        let interval = positive("full_attention_interval").unwrap_or(1).max(1);
        let attention_layers = if interval > 1 {
            (blocks / interval).max(1)
        } else {
            blocks
        };
        let recurrent_layers = blocks - attention_layers;
        let recurrent_state_bytes_per_layer = if recurrent_layers > 0 {
            let inner = positive("ssm.inner_size").unwrap_or(0) as u64;
            let state = positive("ssm.state_size").unwrap_or(0) as u64;
            let groups = positive("ssm.group_count").unwrap_or(1) as u64;
            let kernel = positive("ssm.conv_kernel").unwrap_or(4) as u64;
            (inner * state + kernel.saturating_sub(1) * (inner + 2 * groups * state)) * 4
        } else {
            0
        };
        Some(Self {
            attention_layers,
            head_count_kv,
            key_length,
            value_length,
            indexer_key_length: positive("attention.indexer.key_length").unwrap_or(0),
            recurrent_layers,
            recurrent_state_bytes_per_layer,
        })
    }
}

impl TensorClasses {
    pub fn total_bytes(&self) -> u64 {
        self.dense_bytes
            + self.expert_bytes
            + self.lazy_bytes
            + self.embedding_bytes
            + self.output_bytes
    }

    pub fn is_moe(&self) -> bool {
        self.expert_bytes > 0
    }

    /// Share of each expert bank read per token.
    pub fn expert_active_fraction(&self) -> f64 {
        match (self.expert_used_count, self.expert_count) {
            (Some(used), Some(count)) if count > 0 && used <= count => used as f64 / count as f64,
            _ => 1.0,
        }
    }

    /// Bytes read for one generated token (lazy rows and the embedding row
    /// are negligible).
    pub fn active_bytes_per_token(&self) -> f64 {
        let output = if self.output_bytes == 0 {
            // Tied head: the embedding table doubles as the output matrix.
            self.embedding_bytes
        } else {
            self.output_bytes
        };
        self.dense_bytes as f64
            + output as f64
            + self.expert_bytes as f64 * self.expert_active_fraction()
    }
}

fn compile(patterns: &[String]) -> Vec<Regex> {
    patterns
        .iter()
        .filter_map(|pattern| Regex::new(pattern).ok())
        .collect()
}

/// Classify the tensors of every shard of one quantisation. `headers` must
/// all be [`GgufHeader::sufficient`]; the first carries the metadata.
pub fn classify(
    headers: &[GgufHeader],
    expert_patterns: &[String],
    lazy_patterns: &[String],
) -> TensorClasses {
    let experts = compile(expert_patterns);
    let lazy = compile(lazy_patterns);
    let mut classes = TensorClasses {
        version: CLASSES_VERSION,
        ..TensorClasses::default()
    };
    let first_with_arch = headers.iter().find(|header| header.architecture.is_some());
    if let Some(meta) = first_with_arch {
        classes.architecture = meta.architecture.clone();
        let positive = |value: Option<i64>| {
            value
                .filter(|value| *value > 0)
                .and_then(|value| u32::try_from(value).ok())
        };
        classes.block_count = positive(meta.arch_int("block_count"));
        classes.expert_count = positive(meta.arch_int("expert_count"));
        classes.expert_used_count = positive(meta.arch_int("expert_used_count"));
        let heads = positive(meta.arch_int("ple.heads_per_ngram"));
        let ngram = positive(meta.arch_int("ple.ngram_size"));
        if let (Some(heads), Some(ngram)) = (heads, ngram) {
            classes.lazy_rows_per_token =
                Some(heads.saturating_mul(ngram.saturating_sub(1).max(1)));
        }
        classes.kv = KvGeometry::from_header(meta);
    }
    let mut expert_layers = BTreeSet::new();
    for tensor in headers.iter().flat_map(|header| header.tensors.iter()) {
        let Some(bytes) = tensor.bytes else {
            classes.unknown_tensors += 1;
            continue;
        };
        let name = tensor.name.as_str();
        if experts.iter().any(|regex| regex.is_match(name)) {
            classes.expert_bytes += bytes;
            if let Some(layer) = name
                .strip_prefix("blk.")
                .and_then(|rest| rest.split('.').next())
                .and_then(|layer| layer.parse::<u32>().ok())
            {
                expert_layers.insert(layer);
            }
        } else if lazy.iter().any(|regex| regex.is_match(name)) {
            classes.lazy_bytes += bytes;
        } else if name.starts_with("token_embd.") {
            classes.embedding_bytes += bytes;
        } else if name.starts_with("output.") {
            classes.output_bytes += bytes;
        } else {
            classes.dense_bytes += bytes;
        }
    }
    classes.expert_layers = expert_layers.len() as u32;
    classes
}

/// Whether a llama.cpp build in `bin_dir` names `architecture`: llama.cpp
/// compiles every architecture name into `libllama` (or the statically
/// linked server), so an unknown architecture is absent from the binaries.
pub fn llama_build_knows_architecture(
    server_binary: &Path,
    architecture: &str,
) -> io::Result<bool> {
    let needle = architecture.as_bytes();
    if needle.is_empty() {
        return Ok(false);
    }
    let mut candidates = vec![server_binary.to_path_buf()];
    if let Some(dir) = server_binary.parent() {
        for entry in std::fs::read_dir(dir)?.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with("libllama") && name.contains(".so") {
                candidates.push(entry.path());
            }
        }
    }
    for candidate in candidates {
        if file_contains_nul_terminated(&candidate, needle)? {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Search for `needle` followed by a NUL byte (a C string literal), so
/// `qwen4` does not match inside `qwen4_moe`.
fn file_contains_nul_terminated(path: &Path, needle: &[u8]) -> io::Result<bool> {
    let mut file = match File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(false),
        Err(error) => return Err(error),
    };
    let mut pattern = needle.to_vec();
    pattern.push(0);
    let mut carry: Vec<u8> = Vec::new();
    let mut buffer = vec![0u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer)?;
        if read == 0 {
            return Ok(false);
        }
        carry.extend_from_slice(&buffer[..read]);
        if carry
            .windows(pattern.len())
            .any(|window| window == pattern.as_slice())
        {
            return Ok(true);
        }
        let keep = pattern.len().saturating_sub(1).min(carry.len());
        carry.drain(..carry.len() - keep);
    }
}

#[cfg(test)]
pub(crate) fn synthetic_gguf(architecture: &str) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend(0u64.to_le_bytes());
    bytes.extend(3u64.to_le_bytes());
    let push_key = |bytes: &mut Vec<u8>, key: &str| {
        bytes.extend((key.len() as u64).to_le_bytes());
        bytes.extend(key.as_bytes());
    };
    push_key(&mut bytes, "general.alignment");
    bytes.extend(4u32.to_le_bytes());
    bytes.extend(32u32.to_le_bytes());
    push_key(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend(9u32.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    for token in ["a", "bc"] {
        bytes.extend((token.len() as u64).to_le_bytes());
        bytes.extend(token.as_bytes());
    }
    push_key(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    bytes.extend((architecture.len() as u64).to_le_bytes());
    bytes.extend(architecture.as_bytes());
    bytes
}

/// A synthetic GGUF header with integer metadata and a tensor table, for
/// tests. `tensors` are (name, ggml type, dims).
#[cfg(test)]
pub(crate) fn synthetic_gguf_tensors(
    architecture: &str,
    ints: &[(&str, u32)],
    tensors: &[(&str, u32, &[u64])],
) -> Vec<u8> {
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    bytes.extend(((ints.len() + 2) as u64).to_le_bytes());
    let push_string = |bytes: &mut Vec<u8>, value: &str| {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    };
    push_string(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    push_string(&mut bytes, architecture);
    for (key, value) in ints {
        push_string(&mut bytes, &format!("{architecture}.{key}"));
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(value.to_le_bytes());
    }
    push_string(&mut bytes, "tokenizer.ggml.tokens");
    bytes.extend(9u32.to_le_bytes());
    bytes.extend(8u32.to_le_bytes());
    bytes.extend(2u64.to_le_bytes());
    for token in ["a", "bc"] {
        push_string(&mut bytes, token);
    }
    let mut offset = 0u64;
    for (name, ggml_type, dims) in tensors {
        push_string(&mut bytes, name);
        bytes.extend((dims.len() as u32).to_le_bytes());
        for dim in *dims {
            bytes.extend(dim.to_le_bytes());
        }
        bytes.extend(ggml_type.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        let elements: u64 = dims.iter().product();
        offset += ggml_type_size(*ggml_type)
            .map(|(block, size)| elements / block * size)
            .unwrap_or(64);
    }
    bytes
}

/// The three shard headers of a Qwen4-35B-A3B Q4_K_M split GGUF, with the
/// real tensor shapes and types (sizes in aggregate: experts 16.9 GiB, PLE
/// 10.7 GiB, dense 1.8 GiB, output and embedding 0.5 GiB each).
#[cfg(test)]
pub(crate) fn qwen4_q4km_shard_headers() -> [Vec<u8>; 3] {
    // Integer keys as in the real header (read 23 December 2026).
    let ints = [
        ("block_count", 40),
        ("embedding_length", 2048),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.key_length", 128),
        ("full_attention_interval", 4),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("ssm.group_count", 16),
        ("ssm.inner_size", 4096),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("ple.heads_per_ngram", 8),
        ("ple.ngram_size", 3),
    ];
    let meta = synthetic_gguf_tensors("qwen4exp", &ints, &[]);
    let mut expert_names = Vec::new();
    for layer in 0..40 {
        for kind in ["gate", "up", "down"] {
            expert_names.push(format!("blk.{layer}.ffn_{kind}_exps.weight"));
        }
    }
    let mut experts: Vec<(&str, u32, &[u64])> = expert_names
        .iter()
        .map(|name| (name.as_str(), 12u32, &[2048u64, 512, 256][..]))
        .collect();
    experts.push(("per_layer_token_embd.weight", 20, &[128, 160_003_584]));
    let shard2 = synthetic_gguf_tensors("qwen4exp", &[], &experts);
    let mut dense_names = Vec::new();
    for layer in 0..40 {
        for (suffix, kind) in [
            ("attn_qkv_gate.weight", 0),
            ("ssm_out.weight", 1),
            ("ffn_gate_shexp.weight", 2),
            ("ffn_up_shexp.weight", 2),
            ("ffn_down_shexp.weight", 2),
            ("hc_attn_up.weight", 3),
            ("hc_ffn_up.weight", 3),
        ] {
            dense_names.push((format!("blk.{layer}.{suffix}"), kind));
        }
    }
    const SHAPES: [(u32, &[u64]); 4] = [
        (8, &[2048, 12288]),
        (8, &[4096, 2048]),
        (8, &[2048, 512]),
        (30, &[256, 8192]),
    ];
    let mut dense: Vec<(&str, u32, &[u64])> = dense_names
        .iter()
        .map(|(name, kind)| (name.as_str(), SHAPES[*kind].0, SHAPES[*kind].1))
        .collect();
    dense.push(("output.weight", 8, &[2048, 248_320]));
    dense.push(("token_embd.weight", 8, &[2048, 248_320]));
    let shard3 = synthetic_gguf_tensors("qwen4exp", &[], &dense);
    [meta, shard2, shard3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tensor_tables_and_classifies_a_moe_model() {
        // A small Qwen4-shaped model: 2 layers, 8 experts (top 2), a PLE
        // table, tied-free output head, one tensor of an unknown type.
        let bytes = synthetic_gguf_tensors(
            "qwen4exp",
            &[
                ("block_count", 2),
                ("expert_count", 8),
                ("expert_used_count", 2),
                ("ple.heads_per_ngram", 8),
                ("ple.ngram_size", 3),
            ],
            &[
                ("token_embd.weight", 8, &[256, 1000]),
                ("per_layer_token_embd.weight", 20, &[128, 4096]),
                ("blk.0.attn_qkv_gate.weight", 8, &[256, 768]),
                ("blk.0.ffn_gate_exps.weight", 12, &[256, 64, 8]),
                ("blk.0.ffn_down_shexp.weight", 8, &[64, 256]),
                ("blk.1.ffn_up_exps.weight", 12, &[256, 64, 8]),
                ("blk.1.mystery.weight", 99, &[32]),
                ("output.weight", 8, &[256, 1000]),
            ],
        );
        let header = parse_header(&bytes).unwrap();
        assert!(header.complete && header.sufficient());
        assert_eq!(header.architecture.as_deref(), Some("qwen4exp"));
        assert_eq!(header.arch_int("expert_count"), Some(8));
        assert_eq!(header.tensors.len(), 8);
        let defaults = crate::model_rotation::TieringConfig::default();
        let classes = classify(
            &[header],
            &defaults.expert_patterns,
            &defaults.lazy_table_patterns,
        );
        let q8 = |elements: u64| elements / 32 * 34;
        let q4k = |elements: u64| elements / 256 * 144;
        assert_eq!(classes.expert_bytes, 2 * q4k(256 * 64 * 8));
        assert_eq!(classes.expert_layers, 2);
        assert_eq!(classes.lazy_bytes, 128 * 4096 / 32 * 18);
        assert_eq!(classes.embedding_bytes, q8(256_000));
        assert_eq!(classes.output_bytes, q8(256_000));
        // Shared experts and the unknown-typed tensor (sized from the next
        // offset) are dense.
        assert_eq!(
            classes.dense_bytes,
            q8(256 * 768) + q8(64 * 256) + 64,
            "{classes:?}"
        );
        assert_eq!(classes.unknown_tensors, 0);
        assert_eq!(classes.expert_active_fraction(), 0.25);
        assert_eq!(classes.lazy_rows_per_token, Some(16));
        let active = classes.active_bytes_per_token();
        assert!(active < classes.total_bytes() as f64 / 2.0, "{active}");
    }

    #[test]
    fn qwen4_shards_classify_like_the_real_header() {
        let headers: Vec<GgufHeader> = qwen4_q4km_shard_headers()
            .iter()
            .map(|bytes| parse_header(bytes).unwrap())
            .collect();
        assert!(headers.iter().all(GgufHeader::sufficient));
        let defaults = crate::model_rotation::TieringConfig::default();
        let classes = classify(
            &headers,
            &defaults.expert_patterns,
            &defaults.lazy_table_patterns,
        );
        let gib = |bytes: u64| bytes as f64 / crate::model_rotation::GIB;
        assert!(
            (gib(classes.expert_bytes) - 16.875).abs() < 0.01,
            "{classes:?}"
        );
        assert!((gib(classes.lazy_bytes) - 10.729).abs() < 0.01);
        assert!((gib(classes.output_bytes) - 0.503).abs() < 0.01);
        assert_eq!(classes.expert_layers, 40);
        assert_eq!(classes.expert_count, Some(256));
        assert_eq!(classes.architecture.as_deref(), Some("qwen4exp"));
        // "3B active": about 3 GiB per token of a 30 GiB file.
        let active = gib(classes.active_bytes_per_token() as u64);
        assert!((2.5..3.5).contains(&active), "{active}");
        // Hybrid attention: 10 of 40 layers hold KV (2 heads x 256 + 256,
        // plus the 128-wide indexer key); 30 carry recurrent state.
        let kv = classes.kv.as_ref().unwrap();
        assert_eq!(kv.attention_layers, 10);
        assert_eq!(kv.recurrent_layers, 30);
        let per_token = kv.bytes(1, 0, 2.0, 2.0) - kv.bytes(0, 0, 2.0, 2.0);
        assert_eq!(per_token, 10.0 * (2.0 * 512.0 * 2.0 + 128.0 * 2.0));
        // At -c 32768 the KV cache is about 0.7 GiB, not a fixed 2 GiB.
        let at_32k = gib(kv.bytes(32768, 1, 2.0, 2.0) as u64);
        assert!((0.65..0.8).contains(&at_32k), "{at_32k}");
        assert_eq!(classes.version, CLASSES_VERSION);
    }

    #[test]
    fn short_prefixes_are_partial_not_errors() {
        let bytes = synthetic_gguf_tensors(
            "qwen4exp",
            &[("block_count", 2)],
            &[("blk.0.ffn_up_exps.weight", 12, &[256, 64, 8])],
        );
        for cut in [0, 3, 10, 40, bytes.len() - 1] {
            let header = parse_header(&bytes[..cut]).unwrap();
            assert!(!header.complete, "cut {cut}");
        }
        // A metadata-only first shard is sufficient once the tokenizer keys
        // start: every architecture key precedes them.
        let meta = synthetic_gguf_tensors("qwen4exp", &[("expert_count", 256)], &[]);
        let cut = meta.len() - 3;
        let header = parse_header(&meta[..cut]).unwrap();
        assert!(!header.complete && header.reached_tokenizer && header.sufficient());
        assert_eq!(header.arch_int("expert_count"), Some(256));
        assert!(parse_header(b"NOPE....").is_err());
    }

    /// `depth` arrays nested in each other (array of array of ... of u8).
    fn nested_array_value(depth: usize) -> Vec<u8> {
        let mut bytes = Vec::new();
        for _ in 0..depth {
            bytes.extend(9u32.to_le_bytes()); // element type: array
            bytes.extend(1u64.to_le_bytes()); // one element
        }
        bytes.extend(0u32.to_le_bytes()); // innermost: u8 elements
        bytes.extend(0u64.to_le_bytes());
        bytes
    }

    fn gguf_with_value(value_type: u32, value: &[u8]) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        bytes.extend(3u32.to_le_bytes());
        bytes.extend(0u64.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        let key = |bytes: &mut Vec<u8>, key: &str| {
            bytes.extend((key.len() as u64).to_le_bytes());
            bytes.extend(key.as_bytes());
        };
        key(&mut bytes, "x.nested");
        bytes.extend(value_type.to_le_bytes());
        bytes.extend(value);
        key(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(4u64.to_le_bytes());
        bytes.extend(b"test");
        bytes
    }

    #[test]
    fn nested_arrays_are_skipped_without_recursion_and_depth_limited() {
        // Arrays of arrays of strings (real files nest one level).
        let mut outer = Vec::new();
        outer.extend(9u32.to_le_bytes()); // outer elements are arrays
        outer.extend(2u64.to_le_bytes());
        for words in [["a", "bc"], ["d", "ef"]] {
            outer.extend(8u32.to_le_bytes());
            outer.extend(2u64.to_le_bytes());
            for word in words {
                outer.extend((word.len() as u64).to_le_bytes());
                outer.extend(word.as_bytes());
            }
        }
        let ok = gguf_with_value(9, &outer);
        assert_eq!(
            read_architecture_from(&mut ok.as_slice())
                .unwrap()
                .as_deref(),
            Some("test")
        );
        assert_eq!(
            parse_header(&ok).unwrap().architecture.as_deref(),
            Some("test")
        );
        // Shallow nesting is fine; a crafted header nested a million levels
        // deep (12 bytes a level) is rejected, not a stack overflow.
        let shallow = gguf_with_value(9, &nested_array_value(MAX_ARRAY_DEPTH - 1));
        assert!(parse_header(&shallow).is_ok());
        assert!(read_architecture_from(&mut shallow.as_slice()).is_ok());
        let deep = gguf_with_value(9, &nested_array_value(1_000_000));
        assert!(parse_header(&deep).is_err());
        assert!(read_architecture_from(&mut deep.as_slice()).is_err());
    }

    #[test]
    fn reads_architecture_after_skipping_arrays() {
        let bytes = synthetic_gguf("qwen4_moe");
        let architecture = read_architecture_from(&mut bytes.as_slice()).unwrap();
        assert_eq!(architecture.as_deref(), Some("qwen4_moe"));
        assert!(read_architecture_from(&mut b"NOPE".as_slice()).is_err());
    }

    #[test]
    fn finds_architecture_names_in_binaries() {
        let dir = tempfile::tempdir().unwrap();
        let server = dir.path().join("llama-server");
        std::fs::write(&server, b"\x7fELF...main\0").unwrap();
        std::fs::write(dir.path().join("libllama.so"), b"..qwen35\0qwen4_moe\0..").unwrap();
        assert!(llama_build_knows_architecture(&server, "qwen4_moe").unwrap());
        assert!(!llama_build_knows_architecture(&server, "qwen4").unwrap());
        assert!(!llama_build_knows_architecture(&server, "qwen5_moe").unwrap());
    }
}
