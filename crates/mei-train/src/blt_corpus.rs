//! BLT dynamic entropy-patched multi-turn chat corpus & async ring-buffer prefetcher.
//!
//! Zero external crates: parses `target/bonsai_chat_distill.jsonl` + programmatic multi-turn
//! chat dialogs, partitions UTF-8 + `<|...|>` control streams via `mei_blt::patcher::EntropyPatcher`,
//! tracks exact `avg_bytes_per_patch`, and feeds either:
//! - Single-buffer streaming batches (`ram_budget_mb <= 100`)
//! - Double-buffered `std::thread` async prefetcher ring buffer (`ram_budget_mb > 100`)

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::sync::mpsc::{self, Receiver};
use std::thread::{self, JoinHandle};

use mei_blt::patcher::{encode_stream, BytePatch, ControlSymbol, EntropyPatcher, VOCAB_SIZE as BLT_BASE_VOCAB};

/// A pre-prepared GPU-ready batch in BLT latent patch space.
pub struct PreparedBatch {
    pub tokens: Vec<i32>,
    pub targets: Vec<i32>,
    pub scatter_rows: Vec<i32>,
    pub scatter_ofs: Vec<i32>,
    pub active_tokens: usize,
    pub raw_bytes: usize,
    pub patch_count: usize,
}

/// Statistics measured dynamically over the BLT-patched chat corpus.
#[derive(Debug, Clone, Copy)]
pub struct BltCorpusStats {
    pub num_conversations: usize,
    pub total_bytes: usize,
    pub total_patches: usize,
    pub avg_bytes_per_patch: f64,
    pub num_seqs: usize,
}

/// Packed BLT patch-space dataset with assistant-only loss masks.
#[derive(Clone)]
pub struct BltChatCorpus {
    pub seq_len: usize,
    pub vocab_size: usize,
    pub num_seqs: usize,
    pub tokens: Vec<u16>,
    pub masks: Vec<u8>,
    pub stats: BltCorpusStats,
}

impl BltChatCorpus {
    /// Builds a BLT-patched multi-turn chat corpus from an optional JSONL distillation file
    /// (e.g. `target/bonsai_chat_distill.jsonl`) plus programmatic multi-turn chat dialogs.
    pub fn build(
        jsonl_path: Option<&Path>,
        seq_len: usize,
        vocab_size: usize,
        extra_synthetic: usize,
    ) -> Result<Self, String> {
        let mut conversations: Vec<Vec<(String, String)>> = Vec::new();
        if let Some(p) = jsonl_path {
            if p.exists() {
                conversations.extend(load_jsonl_conversations(p)?);
            }
        }
        conversations.extend(generate_programmatic_chat(extra_synthetic));
        if conversations.is_empty() {
            return Err("BLT chat corpus is empty".into());
        }

        let patcher = EntropyPatcher::default();
        let mut all_patched: Vec<Vec<(BytePatch, bool)>> = Vec::with_capacity(conversations.len());
        let mut patch_freq: HashMap<Vec<u16>, usize> = HashMap::new();
        let mut total_bytes = 0usize;
        let mut total_patches = 0usize;

        for conv in &conversations {
            let mut conv_patches: Vec<(BytePatch, bool)> = Vec::new();
            for (role, content) in conv {
                let role_tag = match role.as_str() {
                    "system" => "<|system|>",
                    "user" => "<|user|>",
                    "assistant" => "<|assistant|>",
                    _ => "<|user|>",
                };
                let is_assistant = role == "assistant";
                let header_syms = encode_stream(role_tag);
                let body_syms = encode_stream(content);
                let end_syms = encode_stream("<|end|>");

                total_bytes += role_tag.len() + content.len() + "<|end|>".len();
                for p in patcher.patch(&header_syms) {
                    total_patches += 1;
                    conv_patches.push((p, false));
                }
                for p in patcher.patch(&body_syms) {
                    total_patches += 1;
                    if p.symbols.len() >= 2 {
                        *patch_freq.entry(p.symbols.clone()).or_insert(0) += 1;
                    }
                    conv_patches.push((p, is_assistant));
                }
                for p in patcher.patch(&end_syms) {
                    total_patches += 1;
                    conv_patches.push((p, is_assistant));
                }
            }
            all_patched.push(conv_patches);
        }

        // Build deterministic codebook: 0..272 = raw bytes + control symbols;
        // 272..vocab_size = top frequent multi-byte BLT patches.
        let mut ranked: Vec<(Vec<u16>, usize)> = patch_freq.into_iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let max_extra = vocab_size.saturating_sub(BLT_BASE_VOCAB);
        let mut codebook: HashMap<Vec<u16>, u16> = HashMap::with_capacity(max_extra);
        for (idx, (syms, _)) in ranked.into_iter().take(max_extra).enumerate() {
            codebook.insert(syms, (BLT_BASE_VOCAB + idx) as u16);
        }

        // Pack into fixed `seq_len` sequences
        let mut tokens: Vec<u16> = Vec::new();
        let mut masks: Vec<u8> = Vec::new();
        let mut cur_toks: Vec<u16> = Vec::with_capacity(seq_len);
        let mut cur_masks: Vec<u8> = Vec::with_capacity(seq_len);

        for conv in &all_patched {
            for (patch, is_asst) in conv {
                let id = patch_to_id(patch, &codebook, vocab_size);
                cur_toks.push(id);
                cur_masks.push(if *is_asst { 1 } else { 0 });
                if cur_toks.len() == seq_len {
                    tokens.extend_from_slice(&cur_toks);
                    masks.extend_from_slice(&cur_masks);
                    cur_toks.clear();
                    cur_masks.clear();
                }
            }
        }
        if !cur_toks.is_empty() {
            while cur_toks.len() < seq_len {
                cur_toks.push(ControlSymbol::Pad.id());
                cur_masks.push(0);
            }
            tokens.extend_from_slice(&cur_toks);
            masks.extend_from_slice(&cur_masks);
        }

        let num_seqs = tokens.len() / seq_len;
        let avg_bytes_per_patch = if total_patches > 0 {
            total_bytes as f64 / total_patches as f64
        } else {
            1.0
        };

        Ok(Self {
            seq_len,
            vocab_size,
            num_seqs,
            tokens,
            masks,
            stats: BltCorpusStats {
                num_conversations: conversations.len(),
                total_bytes,
                total_patches,
                avg_bytes_per_patch,
                num_seqs,
            },
        })
    }

    /// Prepares a single GPU-ready batch at `seq_start` (wrapping modulo `num_seqs`).
    pub fn prepare_batch(&self, seq_start: usize, batch_size: usize) -> PreparedBatch {
        let t = self.seq_len;
        let m = batch_size * t;
        let v = self.vocab_size;

        let mut tokens = vec![0i32; m];
        let mut targets = vec![-1i32; m];
        let mut counts = vec![0i32; v + 1];
        let mut active_tokens = 0usize;

        for bi in 0..batch_size {
            let s_idx = (seq_start + bi) % self.num_seqs;
            let src = s_idx * t;
            let dst = bi * t;
            for ti in 0..t {
                let tok = (self.tokens[src + ti] as usize) % v;
                tokens[dst + ti] = tok as i32;
                counts[tok + 1] += 1;
                if ti + 1 < t && self.masks[src + ti + 1] != 0 {
                    targets[dst + ti] = ((self.tokens[src + ti + 1] as usize) % v) as i32;
                    active_tokens += 1;
                }
            }
        }

        // Prefix sum for embed_scatter CSR offsets
        for i in 1..=v {
            counts[i] += counts[i - 1];
        }
        let mut cursor = counts.clone();
        let mut scatter_rows = vec![0i32; m];
        for (row, &tok) in tokens.iter().enumerate() {
            let slot = cursor[tok as usize] as usize;
            scatter_rows[slot] = row as i32;
            cursor[tok as usize] += 1;
        }

        PreparedBatch {
            tokens,
            targets,
            scatter_rows,
            scatter_ofs: counts,
            active_tokens,
            raw_bytes: (m as f64 * self.stats.avg_bytes_per_patch).round() as usize,
            patch_count: m,
        }
    }
}

/// Double-buffered async shard prefetcher using a `std::thread` producer and bounded ring buffer.
pub struct AsyncBatchPrefetcher {
    rx: Receiver<PreparedBatch>,
    handle: Option<JoinHandle<()>>,
}

impl AsyncBatchPrefetcher {
    pub fn spawn(
        corpus: BltChatCorpus,
        batch_size: usize,
        total_steps: usize,
        ring_depth: usize,
    ) -> Self {
        let (tx, rx) = mpsc::sync_channel::<PreparedBatch>(ring_depth.max(2));
        let handle = thread::spawn(move || {
            let n_batches = (corpus.num_seqs / batch_size).max(1);
            for step in 0..total_steps {
                let bi = step % n_batches;
                let batch = corpus.prepare_batch(bi * batch_size, batch_size);
                if tx.send(batch).is_err() {
                    break;
                }
            }
        });
        Self {
            rx,
            handle: Some(handle),
        }
    }

    pub fn next_batch(&self) -> Result<PreparedBatch, String> {
        self.rx
            .recv()
            .map_err(|_| "async prefetcher channel closed early".to_string())
    }
}

impl Drop for AsyncBatchPrefetcher {
    fn drop(&mut self) {
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Helper to build CSR scatter indices from raw `(tokens, masks)` slices (for legacy MEIS shards).
pub fn prepare_batch_from_u16(
    raw_tokens: &[u16],
    raw_masks: &[u8],
    batch_size: usize,
    seq_len: usize,
    vocab_size: usize,
) -> PreparedBatch {
    let m = batch_size * seq_len;
    let mut tokens = vec![0i32; m];
    let mut targets = vec![-1i32; m];
    let mut counts = vec![0i32; vocab_size + 1];
    let mut active_tokens = 0usize;

    for bi in 0..batch_size {
        let base = bi * seq_len;
        for ti in 0..seq_len {
            let tok = (raw_tokens[base + ti] as usize) % vocab_size;
            tokens[base + ti] = tok as i32;
            counts[tok + 1] += 1;
            if ti + 1 < seq_len && raw_masks[base + ti + 1] != 0 {
                targets[base + ti] = ((raw_tokens[base + ti + 1] as usize) % vocab_size) as i32;
                active_tokens += 1;
            }
        }
    }

    for i in 1..=vocab_size {
        counts[i] += counts[i - 1];
    }
    let mut cursor = counts.clone();
    let mut scatter_rows = vec![0i32; m];
    for (row, &tok) in tokens.iter().enumerate() {
        let slot = cursor[tok as usize] as usize;
        scatter_rows[slot] = row as i32;
        cursor[tok as usize] += 1;
    }

    PreparedBatch {
        tokens,
        targets,
        scatter_rows,
        scatter_ofs: counts,
        active_tokens,
        raw_bytes: m,
        patch_count: m,
    }
}

fn patch_to_id(patch: &BytePatch, codebook: &HashMap<Vec<u16>, u16>, vocab_size: usize) -> u16 {
    if patch.symbols.len() == 1 {
        return patch.symbols[0] % (vocab_size as u16);
    }
    if let Some(&id) = codebook.get(&patch.symbols) {
        return id;
    }
    // Deterministic FNV-1a bucket in [BLT_BASE_VOCAB, vocab_size)
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &s in &patch.symbols {
        h ^= s as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    let span = vocab_size.saturating_sub(BLT_BASE_VOCAB).max(1);
    (BLT_BASE_VOCAB + (h as usize % span)) as u16
}

/// Zero-dependency parser for `target/bonsai_chat_distill.jsonl` extracting `(role, content)` pairs.
fn load_jsonl_conversations(path: &Path) -> Result<Vec<Vec<(String, String)>>, String> {
    let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msgs = extract_messages_from_json_line(trimmed);
        if !msgs.is_empty() {
            out.push(msgs);
        }
    }
    Ok(out)
}

fn extract_messages_from_json_line(line: &str) -> Vec<(String, String)> {
    let bytes = line.as_bytes();
    let mut msgs = Vec::new();
    let mut i = 0;
    let mut cur_role: Option<String> = None;

    while i < bytes.len() {
        if bytes[i] == b'"' {
            if let Some((key, next_i)) = parse_json_string(bytes, i) {
                i = next_i;
                if key == "role" || key == "content" {
                    // Skip whitespace and ':'
                    while i < bytes.len() && (bytes[i] == b' ' || bytes[i] == b'\t' || bytes[i] == b':') {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b'"' {
                        if let Some((val, val_next)) = parse_json_string(bytes, i) {
                            i = val_next;
                            if key == "role" {
                                cur_role = Some(val);
                            } else if let Some(role) = cur_role.take() {
                                msgs.push((role, val));
                            }
                            continue;
                        }
                    }
                }
                continue;
            }
        }
        i += 1;
    }
    msgs
}

fn parse_json_string(bytes: &[u8], start: usize) -> Option<(String, usize)> {
    if start >= bytes.len() || bytes[start] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if i + 4 < bytes.len() => {
                    if let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 5]) {
                        if let Ok(code) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                    }
                    i += 4;
                }
                other => out.push(other as char),
            }
            i += 1;
            continue;
        }
        // UTF-8 sequence
        let rest = &bytes[i..];
        let s = std::str::from_utf8(rest).ok()?;
        let ch = s.chars().next()?;
        out.push(ch);
        i += ch.len_utf8();
    }
    None
}

fn generate_programmatic_chat(count: usize) -> Vec<Vec<(String, String)>> {
    let names = ["Stella", "Kenji", "Elena", "Marcus", "Nora", "David", "Priya", "Leo", "Hannah", "Sam"];
    let topics = [
        ("Rust", "systems programming", "zero-cost abstractions and memory safety"),
        ("Vulkan", "GPU compute", "explicit command buffers and SPIR-V compute shaders"),
        ("ternary quantization", "edge AI", "2-bit weights (-1, 0, +1) that slash memory bandwidth"),
        ("BLT byte patching", "tokenization", "entropy-driven dynamic patches without a fixed BPE table"),
        ("SQLite WAL mode", "local storage", "concurrent readers alongside a single writer"),
        ("looped transformers", "compact models", "weight-shared core blocks that deepen reasoning per parameter"),
    ];
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let name = names[i % names.len()];
        let (tech, domain, detail) = topics[i % topics.len()];
        let a = (i * 7 + 13) % 90 + 10;
        let b = (i * 5 + 11) % 80 + 10;
        out.push(vec![
            (
                "system".into(),
                "You are a helpful, concise assistant. Answer clearly in 1-2 short sentences.".into(),
            ),
            (
                "user".into(),
                format!("Hi! I'm {name} and I'm exploring {tech} for {domain}."),
            ),
            (
                "assistant".into(),
                format!("Hello, {name}! {tech} is a great choice for {domain} because of {detail}."),
            ),
            (
                "user".into(),
                format!("Quick check: what is {a} + {b}, and what topic did I mention?"),
            ),
            (
                "assistant".into(),
                format!("{a} + {b} = {}, and you mentioned {tech} for {domain}.", a + b),
            ),
        ]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blt_corpus_patches_and_tracks_compression() {
        let corpus = BltChatCorpus::build(None, 64, 2048, 24).unwrap();
        assert!(corpus.num_seqs >= 4);
        assert!(
            corpus.stats.avg_bytes_per_patch >= 3.0 && corpus.stats.avg_bytes_per_patch <= 7.5,
            "unexpected avg_bytes_per_patch: {}",
            corpus.stats.avg_bytes_per_patch
        );
        let batch = corpus.prepare_batch(0, 2);
        assert_eq!(batch.tokens.len(), 128);
        assert!(batch.active_tokens > 0);
        assert_eq!(batch.scatter_ofs[2048], 128);
    }
}
