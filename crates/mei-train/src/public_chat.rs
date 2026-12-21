//! Public chat/dialogue dataset loader & `CompactTrie` (`V=2,048`) `MEIS` shard builder.
//!
//! Zero external dependencies: parses:
//! - `databricks-dolly-15k.jsonl` (`instruction`, `context`, `response`)
//! - `alpaca_data_cleaned.json` (`instruction`, `input`, `output`)
//! - `bonsai_chat_distill.jsonl` (multi-turn `messages` array)
//! - Programmatic multi-turn recall/routing samples from `mei_core::DatasetGenerator`
//!
//! Encodes every conversation with `CompactTrie::p0_default()` into
//! `<|user|>...<|end|><|assistant|>...<|end|>` with strict assistant-only loss masking,
//! splits 95/5 into `public_chat_train.meis` and `public_chat_val.meis`, and writes them
//! directly to disk so training streams with O(batch) Host RSS.

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use mei_core::dataset::{DatasetGenerator, XorShift64};
use mei_core::trie::{CompactTrie, TOK_ASSISTANT, TOK_END, TOK_PAD, TOK_USER};

const SHARD_MAGIC: [u8; 4] = *b"MEIS";

#[derive(Debug, Clone, Copy)]
pub struct PublicChatStats {
    pub num_conversations: usize,
    pub train_seqs: usize,
    pub val_seqs: usize,
    pub total_tokens: usize,
    pub assistant_tokens: usize,
}

/// Encodes a list of `(user, assistant)` turns with `CompactTrie::p0_default()` into
/// `(tokens, masks)` matching `mei-runtime --chat` (`<|user|>...<|end|><|assistant|>...<|end|>`).
fn encode_turns(trie: &CompactTrie, turns: &[(String, String)]) -> (Vec<u16>, Vec<u8>) {
    let mut tokens = Vec::new();
    let mut masks = Vec::new();
    for (user, assistant) in turns {
        let u = user.trim();
        let a = assistant.trim();
        if u.is_empty() || a.is_empty() {
            continue;
        }
        tokens.push(TOK_USER);
        masks.push(0);
        let u_toks = trie.encode_str(u);
        tokens.extend_from_slice(&u_toks);
        masks.resize(masks.len() + u_toks.len(), 0);
        tokens.push(TOK_END);
        masks.push(0);

        tokens.push(TOK_ASSISTANT);
        masks.push(0);
        let a_toks = trie.encode_str(a);
        tokens.extend_from_slice(&a_toks);
        masks.resize(masks.len() + a_toks.len(), 1);
        tokens.push(TOK_END);
        masks.push(1);
    }
    (tokens, masks)
}

/// Parses a JSON string literal starting at `bytes[*pos]` (which must be `b'"'`),
/// advancing `*pos` past the closing quote.
fn parse_json_string(bytes: &[u8], pos: &mut usize) -> Option<String> {
    if *pos >= bytes.len() || bytes[*pos] != b'"' {
        return None;
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Some(out);
        }
        if b == b'\\' {
            *pos += 1;
            if *pos >= bytes.len() {
                return None;
            }
            match bytes[*pos] {
                b'"' => {
                    out.push('"');
                    *pos += 1;
                }
                b'\\' => {
                    out.push('\\');
                    *pos += 1;
                }
                b'/' => {
                    out.push('/');
                    *pos += 1;
                }
                b'n' => {
                    out.push('\n');
                    *pos += 1;
                }
                b'r' => {
                    out.push('\r');
                    *pos += 1;
                }
                b't' => {
                    out.push('\t');
                    *pos += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    *pos += 1;
                }
                b'f' => {
                    out.push('\u{000C}');
                    *pos += 1;
                }
                b'u' => {
                    *pos += 1;
                    if *pos + 4 <= bytes.len() {
                        if let Ok(hex) = std::str::from_utf8(&bytes[*pos..*pos + 4]) {
                            if let Ok(code) = u16::from_str_radix(hex, 16) {
                                if let Some(ch) = char::from_u32(code as u32) {
                                    out.push(ch);
                                }
                            }
                        }
                        *pos += 4;
                    }
                }
                other => {
                    out.push(other as char);
                    *pos += 1;
                }
            }
        } else {
            let start = *pos;
            while *pos < bytes.len() && bytes[*pos] != b'"' && bytes[*pos] != b'\\' {
                *pos += 1;
            }
            if let Ok(s) = std::str::from_utf8(&bytes[start..*pos]) {
                out.push_str(s);
            }
        }
    }
    None
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

/// Skips an arbitrary JSON value (string, number, bool, null, object, array).
fn skip_json_value(bytes: &[u8], pos: &mut usize) {
    skip_ws(bytes, pos);
    if *pos >= bytes.len() {
        return;
    }
    match bytes[*pos] {
        b'"' => {
            let _ = parse_json_string(bytes, pos);
        }
        b'{' => {
            let mut depth = 0usize;
            while *pos < bytes.len() {
                match bytes[*pos] {
                    b'"' => {
                        let _ = parse_json_string(bytes, pos);
                    }
                    b'{' => {
                        depth += 1;
                        *pos += 1;
                    }
                    b'}' => {
                        depth -= 1;
                        *pos += 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => *pos += 1,
                }
            }
        }
        b'[' => {
            let mut depth = 0usize;
            while *pos < bytes.len() {
                match bytes[*pos] {
                    b'"' => {
                        let _ = parse_json_string(bytes, pos);
                    }
                    b'[' => {
                        depth += 1;
                        *pos += 1;
                    }
                    b']' => {
                        depth -= 1;
                        *pos += 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    _ => *pos += 1,
                }
            }
        }
        _ => {
            while *pos < bytes.len()
                && !matches!(bytes[*pos], b',' | b'}' | b']' | b' ' | b'\n' | b'\r' | b'\t')
            {
                *pos += 1;
            }
        }
    }
}

/// Parses a flat JSON object (`{ "k": "v", ... }`) extracting only string fields.
fn parse_flat_json_object(bytes: &[u8], pos: &mut usize) -> Option<Vec<(String, String)>> {
    skip_ws(bytes, pos);
    if *pos >= bytes.len() || bytes[*pos] != b'{' {
        return None;
    }
    *pos += 1;
    let mut fields = Vec::new();
    loop {
        skip_ws(bytes, pos);
        if *pos >= bytes.len() {
            return None;
        }
        if bytes[*pos] == b'}' {
            *pos += 1;
            return Some(fields);
        }
        if bytes[*pos] == b',' {
            *pos += 1;
            continue;
        }
        let key = parse_json_string(bytes, pos)?;
        skip_ws(bytes, pos);
        if *pos >= bytes.len() || bytes[*pos] != b':' {
            return None;
        }
        *pos += 1;
        skip_ws(bytes, pos);
        if *pos < bytes.len() && bytes[*pos] == b'"' {
            let val = parse_json_string(bytes, pos)?;
            fields.push((key, val));
        } else {
            skip_json_value(bytes, pos);
        }
    }
}

/// Parses `databricks-dolly-15k.jsonl` into encoded `(tokens, masks)` conversations.
fn load_dolly_jsonl(path: &Path, trie: &CompactTrie, out: &mut Vec<(Vec<u16>, Vec<u8>)>) -> Result<usize, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut count = 0usize;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut pos = 0usize;
        if let Some(fields) = parse_flat_json_object(trimmed.as_bytes(), &mut pos) {
            let mut instruction = String::new();
            let mut context = String::new();
            let mut response = String::new();
            for (k, v) in fields {
                match k.as_str() {
                    "instruction" => instruction = v,
                    "context" => context = v,
                    "response" => response = v,
                    _ => {}
                }
            }
            if instruction.trim().is_empty() || response.trim().is_empty() {
                continue;
            }
            let user = if context.trim().is_empty() {
                instruction
            } else {
                format!("{}\n\n{}", instruction.trim(), context.trim())
            };
            let encoded = encode_turns(trie, &[(user, response)]);
            if !encoded.0.is_empty() {
                out.push(encoded);
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Parses `alpaca_data_cleaned.json` (JSON array of `{instruction, input, output}`)
/// into encoded `(tokens, masks)` conversations.
fn load_alpaca_json(path: &Path, trie: &CompactTrie, out: &mut Vec<(Vec<u16>, Vec<u8>)>) -> Result<usize, String> {
    let raw = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut pos = 0usize;
    skip_ws(&raw, &mut pos);
    if pos >= raw.len() || raw[pos] != b'[' {
        return Err(format!("{}: expected JSON array", path.display()));
    }
    pos += 1;
    let mut count = 0usize;
    loop {
        skip_ws(&raw, &mut pos);
        if pos >= raw.len() || raw[pos] == b']' {
            break;
        }
        if raw[pos] == b',' {
            pos += 1;
            continue;
        }
        if let Some(fields) = parse_flat_json_object(&raw, &mut pos) {
            let mut instruction = String::new();
            let mut input = String::new();
            let mut output = String::new();
            for (k, v) in fields {
                match k.as_str() {
                    "instruction" => instruction = v,
                    "input" => input = v,
                    "output" => output = v,
                    _ => {}
                }
            }
            if instruction.trim().is_empty() || output.trim().is_empty() {
                continue;
            }
            let user = if input.trim().is_empty() {
                instruction
            } else {
                format!("{}\n\n{}", instruction.trim(), input.trim())
            };
            let encoded = encode_turns(trie, &[(user, output)]);
            if !encoded.0.is_empty() {
                out.push(encoded);
                count += 1;
            }
        } else {
            break;
        }
    }
    Ok(count)
}

/// Parses `bonsai_chat_distill.jsonl` (multi-turn `messages` array) into encoded conversations.
fn load_bonsai_jsonl(
    path: &Path,
    trie: &CompactTrie,
    oversample: usize,
    out: &mut Vec<(Vec<u16>, Vec<u8>)>,
) -> Result<usize, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut count = 0usize;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let bytes = line.as_bytes();
        // Find `"messages":[`
        let Some(msg_idx) = line.find("\"messages\"") else {
            continue;
        };
        let mut pos = msg_idx + "\"messages\"".len();
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b':' {
            continue;
        }
        pos += 1;
        skip_ws(bytes, &mut pos);
        if pos >= bytes.len() || bytes[pos] != b'[' {
            continue;
        }
        pos += 1;

        let mut turns: Vec<(String, String)> = Vec::new();
        let mut pending_user: Option<String> = None;
        loop {
            skip_ws(bytes, &mut pos);
            if pos >= bytes.len() || bytes[pos] == b']' {
                break;
            }
            if bytes[pos] == b',' {
                pos += 1;
                continue;
            }
            if let Some(fields) = parse_flat_json_object(bytes, &mut pos) {
                let mut role = String::new();
                let mut content = String::new();
                for (k, v) in fields {
                    match k.as_str() {
                        "role" => role = v,
                        "content" => content = v,
                        _ => {}
                    }
                }
                match role.as_str() {
                    "user" => pending_user = Some(content),
                    "assistant" => {
                        if let Some(u) = pending_user.take() {
                            turns.push((u, content));
                        }
                    }
                    _ => {}
                }
            } else {
                break;
            }
        }
        if !turns.is_empty() {
            let encoded = encode_turns(trie, &turns);
            if !encoded.0.is_empty() {
                for _ in 0..oversample.max(1) {
                    out.push(encoded.clone());
                }
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Packs encoded conversations into fixed `seq_len` sequences and writes a `MEIS` shard directly to `path`.
/// Returns `(num_seqs, total_tokens, assistant_tokens)`.
fn write_packed_meis(
    samples: &[(Vec<u16>, Vec<u8>)],
    indices: &[usize],
    seq_len: usize,
    path: &Path,
) -> Result<(usize, usize, usize), String> {
    // First pack into flat contiguous token & mask vectors
    let mut all_toks: Vec<u16> = Vec::new();
    let mut all_masks: Vec<u8> = Vec::new();
    let mut total_tokens = 0usize;
    let mut assistant_tokens = 0usize;

    for &idx in indices {
        let (ref toks, ref masks) = samples[idx];
        total_tokens += toks.len();
        assistant_tokens += masks.iter().filter(|&&m| m != 0).count();
        all_toks.extend_from_slice(toks);
        all_masks.extend_from_slice(masks);
    }

    if all_toks.is_empty() {
        return Err(format!("no tokens to write for {}", path.display()));
    }
    let rem = all_toks.len() % seq_len;
    if rem != 0 {
        let pad = seq_len - rem;
        all_toks.resize(all_toks.len() + pad, TOK_PAD);
        all_masks.resize(all_masks.len() + pad, 0);
    }
    let num_seqs = all_toks.len() / seq_len;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create dir {}: {e}", parent.display()))?;
    }
    let f = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
    let mut w = BufWriter::new(f);
    w.write_all(&SHARD_MAGIC).map_err(|e| e.to_string())?;
    w.write_all(&(seq_len as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&(num_seqs as u32).to_le_bytes())
        .map_err(|e| e.to_string())?;
    w.write_all(&0u32.to_le_bytes())
        .map_err(|e| e.to_string())?;

    for &t in &all_toks {
        w.write_all(&t.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.write_all(&all_masks).map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;

    Ok((num_seqs, total_tokens, assistant_tokens))
}

/// Builds `public_chat_train.meis` and `public_chat_val.meis` (95/5 split) from `datasets_dir`
/// + optional `bonsai_jsonl` + programmatic multi-turn recall/routing turns.
pub fn build_public_chat_shards(
    datasets_dir: &Path,
    bonsai_jsonl: Option<&Path>,
    train_out: &Path,
    val_out: &Path,
    seq_len: usize,
) -> Result<PublicChatStats, String> {
    let trie = CompactTrie::p0_default();
    let mut samples: Vec<(Vec<u16>, Vec<u8>)> = Vec::new();

    let dolly_path = datasets_dir.join("databricks-dolly-15k.jsonl");
    if dolly_path.exists() {
        let n = load_dolly_jsonl(&dolly_path, &trie, &mut samples)?;
        println!("[public-chat] loaded {} conversations from {}", n, dolly_path.display());
    }

    let alpaca_path = datasets_dir.join("alpaca_data_cleaned.json");
    if alpaca_path.exists() {
        let n = load_alpaca_json(&alpaca_path, &trie, &mut samples)?;
        println!("[public-chat] loaded {} conversations from {}", n, alpaca_path.display());
    }

    if let Some(bp) = bonsai_jsonl {
        if bp.exists() {
            let n = load_bonsai_jsonl(bp, &trie, 5, &mut samples)?;
            println!(
                "[public-chat] loaded {} multi-turn conversations (5x oversampled) from {}",
                n,
                bp.display()
            );
        }
    }

    // Add 500 programmatic multi-turn recall/routing samples
    let mut gen = DatasetGenerator::new(&trie, 2026_05);
    for _ in 0..500 {
        let s = gen.gen_multiturn_chat_sample();
        // Strip leading TOK_BOS / trailing TOK_EOS if present so format matches `<|user|>...<|end|><|assistant|>...<|end|>`
        let start = if s.tokens.first().copied() == Some(mei_core::TOK_BOS) {
            1
        } else {
            0
        };
        let end = if s.tokens.last().copied() == Some(mei_core::TOK_EOS) {
            s.tokens.len().saturating_sub(1)
        } else {
            s.tokens.len()
        };
        if start < end {
            samples.push((s.tokens[start..end].to_vec(), s.mask[start..end].to_vec()));
        }
    }

    if samples.is_empty() {
        return Err(format!(
            "no public chat datasets found in {}",
            datasets_dir.display()
        ));
    }

    // Deterministic Fisher-Yates shuffle
    let mut indices: Vec<usize> = (0..samples.len()).collect();
    let mut rng = XorShift64::new(2026_1221);
    for i in (1..indices.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        indices.swap(i, j);
    }

    let val_count = (indices.len() / 20).max(1);
    let train_count = indices.len().saturating_sub(val_count).max(1);
    let train_idx = &indices[..train_count];
    let val_idx = &indices[train_count..];

    let (train_seqs, train_toks, train_asst) =
        write_packed_meis(&samples, train_idx, seq_len, train_out)?;
    let (val_seqs, val_toks, val_asst) = write_packed_meis(&samples, val_idx, seq_len, val_out)?;

    Ok(PublicChatStats {
        num_conversations: samples.len(),
        train_seqs,
        val_seqs,
        total_tokens: train_toks + val_toks,
        assistant_tokens: train_asst + val_asst,
    })
}
