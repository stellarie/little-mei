//! Pure-Rust GGUF BPE tokenizer (GPT-2 byte-level unicode + merges + special tokens).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use mei_gguf::GgufError;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

pub struct GgufTokenizer {
    pub id_to_token: Vec<String>,
    pub token_to_id: HashMap<String, u32>,
    pub merges: HashMap<(String, String), usize>,
    pub special_tokens: Vec<(String, u32)>,
    pub eos_ids: Vec<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut extra = 0u32;
    for b in 0..256usize {
        let ch = if is_direct[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b] = ch;
        char_to_byte.insert(ch, b as u8);
    }
    (byte_to_char, char_to_byte)
}

fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String, GgufError> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| GgufError::InvalidUtf8)
}

fn skip_bytes<R: Read + Seek>(r: &mut R, n: u64) -> io::Result<()> {
    r.seek(SeekFrom::Current(n as i64))?;
    Ok(())
}

fn skip_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<(), GgufError> {
    match vtype {
        0 | 1 | 7 => skip_bytes(r, 1)?,
        2 | 3 => skip_bytes(r, 2)?,
        4 | 5 | 6 => skip_bytes(r, 4)?,
        10 | 11 | 12 => skip_bytes(r, 8)?,
        8 => {
            let len = read_u64(r)?;
            skip_bytes(r, len)?;
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            match elem_type {
                0 | 1 | 7 => skip_bytes(r, count)?,
                2 | 3 => skip_bytes(r, count.saturating_mul(2))?,
                4 | 5 | 6 => skip_bytes(r, count.saturating_mul(4))?,
                10 | 11 | 12 => skip_bytes(r, count.saturating_mul(8))?,
                8 => {
                    for _ in 0..count {
                        let len = read_u64(r)?;
                        skip_bytes(r, len)?;
                    }
                }
                9 => {
                    for _ in 0..count {
                        skip_value(r, 9)?;
                    }
                }
                other => return Err(GgufError::UnsupportedValueType(other)),
            }
        }
        other => return Err(GgufError::UnsupportedValueType(other)),
    }
    Ok(())
}

fn read_gguf_tokenizer_arrays(path: &Path) -> Result<(Vec<String>, Vec<String>), GgufError> {
    let file = File::open(path)?;
    let mut r = BufReader::with_capacity(256 * 1024, file);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic(magic));
    }
    let version = read_u32(&mut r)?;
    if !(2..=3).contains(&version) {
        return Err(GgufError::UnsupportedVersion(version));
    }
    let _tensor_count = read_u64(&mut r)?;
    let kv_count = read_u64(&mut r)?;

    let mut tokens = Vec::new();
    let mut merges = Vec::new();

    for _ in 0..kv_count {
        let key = read_string(&mut r)?;
        let vtype = read_u32(&mut r)?;
        if (key == "tokenizer.ggml.tokens" || key == "tokenizer.ggml.merges") && vtype == 9 {
            let elem_type = read_u32(&mut r)?;
            let count = read_u64(&mut r)? as usize;
            if elem_type == 8 {
                let mut arr = Vec::with_capacity(count);
                for _ in 0..count {
                    arr.push(read_string(&mut r)?);
                }
                if key == "tokenizer.ggml.tokens" {
                    tokens = arr;
                } else {
                    merges = arr;
                }
                continue;
            }
            return Err(GgufError::UnsupportedValueType(elem_type));
        }
        skip_value(&mut r, vtype)?;
    }

    Ok((tokens, merges))
}

impl GgufTokenizer {
    pub fn from_gguf(path: &Path) -> Result<Self, String> {
        let (id_to_token, merge_lines) =
            read_gguf_tokenizer_arrays(path).map_err(|e| format!("read tokenizer: {e}"))?;
        if id_to_token.is_empty() {
            return Err("GGUF missing tokenizer.ggml.tokens".to_string());
        }

        let mut token_to_id = HashMap::with_capacity(id_to_token.len());
        let mut special_map: BTreeMap<String, u32> = BTreeMap::new();
        for (i, tok) in id_to_token.iter().enumerate() {
            let id = i as u32;
            token_to_id.insert(tok.clone(), id);
            if (tok.starts_with("<|") && tok.ends_with("|>"))
                || tok == "<think>"
                || tok == "</think>"
            {
                special_map.insert(tok.clone(), id);
            }
        }

        let mut special_tokens: Vec<(String, u32)> = special_map.into_iter().collect();
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let mut eos_ids = Vec::new();
        for name in ["<|im_end|>", "<|endoftext|>"] {
            if let Some(&id) = token_to_id.get(name) {
                eos_ids.push(id);
            }
        }

        let mut merges = HashMap::with_capacity(merge_lines.len());
        for (rank, line) in merge_lines.into_iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        Ok(Self {
            id_to_token,
            token_to_id,
            merges,
            special_tokens,
            eos_ids,
            byte_to_char,
            char_to_byte,
        })
    }

    pub fn is_eos(&self, id: u32) -> bool {
        self.eos_ids.contains(&id)
    }

    /// Looks up a token's ID in O(1) (works for both normal and special tokens).
    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.token_to_id.get(token).copied()
    }

    /// Pre-tokenizes normal text into GPT-2/Qwen-style chunks (keeping leading space with words).
    fn pretokenize(text: &str) -> Vec<&str> {
        let mut chunks = Vec::new();
        let bytes = text.as_bytes();
        let n = bytes.len();
        let mut i = 0usize;
        while i < n {
            if bytes[i] == b'\n' || bytes[i] == b'\r' {
                let start = i;
                while i < n && (bytes[i] == b'\n' || bytes[i] == b'\r') {
                    i += 1;
                }
                chunks.push(&text[start..i]);
            } else if bytes[i] == b' ' {
                let start = i;
                i += 1;
                if i < n && bytes[i].is_ascii_alphabetic() {
                    while i < n && bytes[i].is_ascii_alphabetic() {
                        i += 1;
                    }
                } else if i < n && bytes[i].is_ascii_digit() {
                    // Qwen splits digits individually
                } else if i < n && !bytes[i].is_ascii_whitespace() {
                    // Punctuation or non-ASCII attached to leading space
                    let ch = text[i..].chars().next().unwrap();
                    i += ch.len_utf8();
                }
                chunks.push(&text[start..i]);
            } else if bytes[i].is_ascii_alphabetic() {
                let start = i;
                while i < n && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                chunks.push(&text[start..i]);
            } else if bytes[i].is_ascii_digit() {
                chunks.push(&text[i..i + 1]);
                i += 1;
            } else {
                let ch = text[i..].chars().next().unwrap();
                chunks.push(&text[i..i + ch.len_utf8()]);
                i += ch.len_utf8();
            }
        }
        chunks
    }

    fn bpe_encode_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        let mut pieces: Vec<String> = chunk
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();

        while pieces.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_idx = usize::MAX;
            for i in 0..pieces.len() - 1 {
                if let Some(&rank) = self.merges.get(&(pieces[i].clone(), pieces[i + 1].clone())) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                    }
                }
            }
            if best_idx == usize::MAX {
                break;
            }
            let merged = format!("{}{}", pieces[best_idx], pieces[best_idx + 1]);
            pieces[best_idx] = merged;
            pieces.remove(best_idx + 1);
        }

        for p in pieces {
            if let Some(&id) = self.token_to_id.get(&p) {
                out.push(id);
            }
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Find earliest special token
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (stok, id) in &self.special_tokens {
                if let Some(pos) = rest.find(stok.as_str()) {
                    if earliest.map_or(true, |(p, _, _)| pos < p) {
                        earliest = Some((pos, stok.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        for chunk in Self::pretokenize(&rest[..pos]) {
                            self.bpe_encode_chunk(chunk, &mut out);
                        }
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    for chunk in Self::pretokenize(rest) {
                        self.bpe_encode_chunk(chunk, &mut out);
                    }
                    break;
                }
            }
        }
        out
    }

    /// Appends the raw decoded bytes of a single token to `out` for incremental streaming UTF-8 decoding.
    /// Skips `<|...|>` control tokens when `skip_special` is true.
    pub fn decode_token_bytes(&self, id: u32, skip_special: bool, out: &mut Vec<u8>) {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return;
        };
        if skip_special && tok.starts_with("<|") && tok.ends_with("|>") {
            return;
        }
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            self.decode_token_bytes(id, true, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tokenizer() -> GgufTokenizer {
        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let space_ch = byte_to_char[b' ' as usize];
        let b0 = byte_to_char[0xE6];
        let b1 = byte_to_char[0x97];
        let b2 = byte_to_char[0xA5];
        let id_to_token = vec![
            "hello".to_string(),
            format!("{space_ch}world"),
            "<|im_end|>".to_string(),
            "<tool_call>".to_string(),
            "</tool_call>".to_string(),
            format!("{b0}{b1}"),
            format!("{b2}"),
        ];
        let mut token_to_id = HashMap::new();
        for (i, t) in id_to_token.iter().enumerate() {
            token_to_id.insert(t.clone(), i as u32);
        }
        GgufTokenizer {
            id_to_token,
            token_to_id,
            merges: HashMap::new(),
            special_tokens: vec![("<|im_end|>".to_string(), 2)],
            eos_ids: vec![2],
            byte_to_char,
            char_to_byte,
        }
    }

    #[test]
    fn token_id_lookup() {
        let tok = sample_tokenizer();
        assert_eq!(tok.token_id("hello"), Some(0));
        assert_eq!(tok.token_id("<|im_end|>"), Some(2));
        assert_eq!(tok.token_id("<tool_call>"), Some(3));
        assert_eq!(tok.token_id("</tool_call>"), Some(4));
        assert_eq!(tok.token_id("<missing>"), None);
    }

    #[test]
    fn decode_token_bytes_streaming_and_special() {
        let tok = sample_tokenizer();
        let mut out = Vec::new();

        tok.decode_token_bytes(0, true, &mut out);
        tok.decode_token_bytes(1, true, &mut out);
        assert_eq!(out, b"hello world");

        // Control token skipped when skip_special=true, included when skip_special=false
        tok.decode_token_bytes(2, true, &mut out);
        assert_eq!(out, b"hello world");
        tok.decode_token_bytes(2, false, &mut out);
        assert_eq!(out, b"hello world<|im_end|>");

        // Split multi-byte UTF-8 ("日" = E6 97 A5) across two tokens
        let mut utf8_buf = Vec::new();
        tok.decode_token_bytes(5, true, &mut utf8_buf);
        assert!(std::str::from_utf8(&utf8_buf).is_err());
        tok.decode_token_bytes(6, true, &mut utf8_buf);
        assert_eq!(std::str::from_utf8(&utf8_buf).unwrap(), "日");

        // Out-of-bounds token ID is a no-op
        tok.decode_token_bytes(999, false, &mut utf8_buf);
        assert_eq!(std::str::from_utf8(&utf8_buf).unwrap(), "日");
    }
}
