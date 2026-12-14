//! Minimal GGUF header reader: enough to read `general.architecture` from the
//! first shard and to check that a llama.cpp build knows that architecture.

use std::{
    fs::File,
    io::{self, BufReader, Read},
    path::Path,
};

const MAX_STRING_BYTES: u64 = 1 << 20;
const MAX_KV: u64 = 100_000;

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

fn skip_value(reader: &mut impl Read, value_type: u32) -> io::Result<()> {
    if let Some(size) = scalar_size(value_type) {
        return skip(reader, size);
    }
    match value_type {
        8 => {
            let length = read_u64(reader)?;
            skip(reader, length)
        }
        9 => {
            let element_type = read_u32(reader)?;
            let count = read_u64(reader)?;
            if let Some(size) = scalar_size(element_type) {
                skip(reader, size.saturating_mul(count))
            } else {
                for _ in 0..count {
                    skip_value(reader, element_type)?;
                }
                Ok(())
            }
        }
        _ => Err(invalid("unknown GGUF value type")),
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

#[cfg(test)]
mod tests {
    use super::*;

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
