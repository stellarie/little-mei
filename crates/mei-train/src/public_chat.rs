//! Public chat/dialogue dataset loader & `CompactTrie` (`V=2,048`) streaming `MEIS` shard builder.
//!
//! Zero external dependencies and O(1) Host RAM: streams directly from disk into
//! `public_chat_train.meis` and `public_chat_val.meis` (95/5 split) for:
//! - `databricks-dolly-15k.jsonl` (`instruction`, `context`, `response`)
//! - `alpaca_data_cleaned.json` (`instruction`, `input`, `output`)
//! - `WizardLM_evol_instruct_V2_143k.json` (ShareGPT `conversations` array)
//! - `openassistant_best_replies_train.jsonl` (`### Human: ... ### Assistant: ...`)
//! - `TinyStoriesV2-GPT4-valid.txt` (`<|endoftext|>`-delimited stories)
//! - `bonsai_chat_distill.jsonl` (multi-turn `messages` array)
//! - Programmatic multi-turn recall/routing samples from `mei_core::DatasetGenerator`

use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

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

/// Streaming `MEIS` shard writer with O(1) Host RAM.
/// Writes tokens directly to `out_path` and masks to `<out_path>.masks.tmp`, then
/// concatenates masks onto `out_path` and patches the `num_seqs` header on `finish()`.
struct StreamingMeisWriter {
    out_path: PathBuf,
    masks_tmp_path: PathBuf,
    tok_w: BufWriter<File>,
    mask_w: BufWriter<File>,
    seq_len: usize,
    total_tokens: usize,
    assistant_tokens: usize,
}

impl StreamingMeisWriter {
    fn create(out_path: &Path, seq_len: usize) -> Result<Self, String> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("create dir {}: {e}", parent.display()))?;
            }
        }
        let masks_tmp_path = out_path.with_extension("meis.masks.tmp");
        let tok_f = File::create(out_path)
            .map_err(|e| format!("create {}: {e}", out_path.display()))?;
        let mask_f = File::create(&masks_tmp_path)
            .map_err(|e| format!("create {}: {e}", masks_tmp_path.display()))?;

        let mut tok_w = BufWriter::with_capacity(64 * 1024, tok_f);
        // 16-byte MEIS header (num_seqs patched at finish)
        tok_w.write_all(&SHARD_MAGIC).map_err(|e| e.to_string())?;
        tok_w
            .write_all(&(seq_len as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        tok_w
            .write_all(&0u32.to_le_bytes())
            .map_err(|e| e.to_string())?;
        tok_w
            .write_all(&0u32.to_le_bytes())
            .map_err(|e| e.to_string())?;

        Ok(Self {
            out_path: out_path.to_path_buf(),
            masks_tmp_path,
            tok_w,
            mask_w: BufWriter::with_capacity(64 * 1024, mask_f),
            seq_len,
            total_tokens: 0,
            assistant_tokens: 0,
        })
    }

    fn push(&mut self, toks: &[u16], masks: &[u8]) -> Result<(), String> {
        if toks.is_empty() {
            return Ok(());
        }
        self.total_tokens += toks.len();
        self.assistant_tokens += masks.iter().filter(|&&m| m != 0).count();
        for &t in toks {
            self.tok_w
                .write_all(&t.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        self.mask_w.write_all(masks).map_err(|e| e.to_string())?;
        Ok(())
    }

    fn finish(mut self) -> Result<(usize, usize, usize), String> {
        if self.total_tokens == 0 {
            let _ = fs::remove_file(&self.masks_tmp_path);
            return Err(format!("no tokens to write for {}", self.out_path.display()));
        }
        let mut padded_tokens = self.total_tokens;
        let rem = padded_tokens % self.seq_len;
        if rem != 0 {
            let pad = self.seq_len - rem;
            for _ in 0..pad {
                self.tok_w
                    .write_all(&TOK_PAD.to_le_bytes())
                    .map_err(|e| e.to_string())?;
            }
            let zeros = vec![0u8; pad];
            self.mask_w.write_all(&zeros).map_err(|e| e.to_string())?;
            padded_tokens += pad;
        }
        let num_seqs = padded_tokens / self.seq_len;

        self.mask_w.flush().map_err(|e| e.to_string())?;
        drop(self.mask_w);

        // Append masks file to tokens file in 64 KiB chunks
        let mut mf = File::open(&self.masks_tmp_path)
            .map_err(|e| format!("open {}: {e}", self.masks_tmp_path.display()))?;
        let mut buf = [0u8; 64 * 1024];
        loop {
            let n = mf.read(&mut buf).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            self.tok_w
                .write_all(&buf[..n])
                .map_err(|e| e.to_string())?;
        }
        drop(mf);
        let _ = fs::remove_file(&self.masks_tmp_path);

        self.tok_w.flush().map_err(|e| e.to_string())?;
        let mut f = self
            .tok_w
            .into_inner()
            .map_err(|e| format!("flush inner: {e}"))?;
        f.seek(SeekFrom::Start(8)).map_err(|e| e.to_string())?;
        f.write_all(&(num_seqs as u32).to_le_bytes())
            .map_err(|e| e.to_string())?;
        f.flush().map_err(|e| e.to_string())?;

        Ok((num_seqs, self.total_tokens, self.assistant_tokens))
    }
}

struct SplitPacker {
    train: StreamingMeisWriter,
    val: StreamingMeisWriter,
    rng: XorShift64,
    num_conversations: usize,
}

impl SplitPacker {
    fn new(train_out: &Path, val_out: &Path, seq_len: usize) -> Result<Self, String> {
        Ok(Self {
            train: StreamingMeisWriter::create(train_out, seq_len)?,
            val: StreamingMeisWriter::create(val_out, seq_len)?,
            rng: XorShift64::new(2026_1221),
            num_conversations: 0,
        })
    }

    fn push(&mut self, toks: &[u16], masks: &[u8]) -> Result<(), String> {
        if toks.is_empty() {
            return Ok(());
        }
        self.num_conversations += 1;
        // Deterministic 95/5 split
        if (self.rng.next_u64() % 20) == 0 {
            self.val.push(toks, masks)
        } else {
            self.train.push(toks, masks)
        }
    }

    fn finish(self) -> Result<PublicChatStats, String> {
        let num_conversations = self.num_conversations;
        let (train_seqs, train_toks, train_asst) = self.train.finish()?;
        let (val_seqs, val_toks, val_asst) = self.val.finish()?;
        Ok(PublicChatStats {
            num_conversations,
            train_seqs,
            val_seqs,
            total_tokens: train_toks + val_toks,
            assistant_tokens: train_asst + val_asst,
        })
    }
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

/// Parses `databricks-dolly-15k.jsonl` into the streaming packer.
fn stream_dolly_jsonl(
    path: &Path,
    trie: &CompactTrie,
    packer: &mut SplitPacker,
) -> Result<usize, String> {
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
            let (toks, masks) = encode_turns(trie, &[(user, response)]);
            if !toks.is_empty() {
                packer.push(&toks, &masks)?;
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Parses `alpaca_data_cleaned.json` (JSON array of `{instruction, input, output}`)
/// into the streaming packer.
fn stream_alpaca_json(
    path: &Path,
    trie: &CompactTrie,
    packer: &mut SplitPacker,
) -> Result<usize, String> {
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
            let (toks, masks) = encode_turns(trie, &[(user, output)]);
            if !toks.is_empty() {
                packer.push(&toks, &masks)?;
                count += 1;
            }
        } else {
            break;
        }
    }
    Ok(count)
}

/// Streams a pretty-printed ShareGPT JSON array (e.g. `WizardLM_evol_instruct_V2_143k.json`)
/// line-by-line with O(1) Host RAM, extracting `conversations` turns (`from` / `value`).
fn stream_sharegpt_json(
    path: &Path,
    trie: &CompactTrie,
    packer: &mut SplitPacker,
) -> Result<usize, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::with_capacity(64 * 1024, f);
    let mut count = 0usize;
    let mut in_convs = false;
    let mut cur_role = String::new();
    let mut pending_user: Option<String> = None;
    let mut turns: Vec<(String, String)> = Vec::new();

    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let trimmed = line.trim();
        if !in_convs {
            if trimmed.starts_with("\"conversations\"") {
                in_convs = true;
                turns.clear();
                pending_user = None;
                cur_role.clear();
            }
            continue;
        }
        if trimmed == "]" || trimmed == "]," {
            if !turns.is_empty() {
                let (toks, masks) = encode_turns(trie, &turns);
                if !toks.is_empty() {
                    packer.push(&toks, &masks)?;
                    count += 1;
                }
            }
            in_convs = false;
            turns.clear();
            pending_user = None;
            cur_role.clear();
            continue;
        }
        if trimmed.starts_with("\"from\"") {
            if let Some(colon) = trimmed.find(':') {
                let bytes = trimmed.as_bytes();
                let mut pos = colon + 1;
                skip_ws(bytes, &mut pos);
                if let Some(role) = parse_json_string(bytes, &mut pos) {
                    cur_role = role;
                }
            }
        } else if trimmed.starts_with("\"value\"") {
            if let Some(colon) = trimmed.find(':') {
                let bytes = trimmed.as_bytes();
                let mut pos = colon + 1;
                skip_ws(bytes, &mut pos);
                if let Some(val) = parse_json_string(bytes, &mut pos) {
                    match cur_role.as_str() {
                        "human" | "user" => pending_user = Some(val),
                        "gpt" | "assistant" => {
                            if let Some(u) = pending_user.take() {
                                turns.push((u, val));
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(count)
}

/// Streams `openassistant_best_replies_train.jsonl` (`{"text": "### Human: ... ### Assistant: ..."}`).
fn stream_guanaco_jsonl(
    path: &Path,
    trie: &CompactTrie,
    packer: &mut SplitPacker,
) -> Result<usize, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::with_capacity(64 * 1024, f);
    let mut count = 0usize;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut pos = 0usize;
        let Some(fields) = parse_flat_json_object(trimmed.as_bytes(), &mut pos) else {
            continue;
        };
        let Some((_, text)) = fields.into_iter().find(|(k, _)| k == "text") else {
            continue;
        };

        let mut turns: Vec<(String, String)> = Vec::new();
        for seg in text.split("### Human:") {
            let seg = seg.trim();
            if seg.is_empty() {
                continue;
            }
            if let Some((u, a)) = seg.split_once("### Assistant:") {
                let u = u.trim();
                let a = a.trim();
                if !u.is_empty() && !a.is_empty() {
                    turns.push((u.to_string(), a.to_string()));
                }
            }
        }
        if !turns.is_empty() {
            let (toks, masks) = encode_turns(trie, &turns);
            if !toks.is_empty() {
                packer.push(&toks, &masks)?;
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Streams `TinyStoriesV2-GPT4-valid.txt` (`<|endoftext|>`-separated short stories)
/// as `(user="Write a short story.", assistant=story)` pairs.
fn stream_tinystories_txt(
    path: &Path,
    trie: &CompactTrie,
    packer: &mut SplitPacker,
) -> Result<usize, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::with_capacity(64 * 1024, f);
    let mut count = 0usize;
    let mut story = String::new();
    let mut first = true;

    let mut flush_story = |s: &mut String, first_flag: &mut bool| -> Result<(), String> {
        let trimmed = s.trim();
        let is_first = *first_flag;
        *first_flag = false;
        // Skip partial leading fragment if file starts mid-sentence
        if trimmed.len() >= 40 && (!is_first || trimmed.starts_with(|c: char| c.is_uppercase())) {
            let (toks, masks) =
                encode_turns(trie, &[("Write a short story.".to_string(), trimmed.to_string())]);
            if !toks.is_empty() {
                packer.push(&toks, &masks)?;
                count += 1;
            }
        }
        s.clear();
        Ok(())
    };

    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        if line.contains("<|endoftext|>") {
            for part in line.split("<|endoftext|>") {
                if !part.is_empty() {
                    if !story.is_empty() {
                        story.push('\n');
                    }
                    story.push_str(part);
                }
                flush_story(&mut story, &mut first)?;
            }
        } else {
            if !story.is_empty() {
                story.push('\n');
            }
            story.push_str(&line);
        }
    }
    if !story.trim().is_empty() {
        flush_story(&mut story, &mut first)?;
    }
    Ok(count)
}

/// Parses `bonsai_chat_distill.jsonl` (multi-turn `messages` array) into the streaming packer.
fn stream_bonsai_jsonl(
    path: &Path,
    trie: &CompactTrie,
    oversample: usize,
    packer: &mut SplitPacker,
) -> Result<usize, String> {
    let f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let reader = BufReader::new(f);
    let mut count = 0usize;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("read {}: {e}", path.display()))?;
        let bytes = line.as_bytes();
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
            let (toks, masks) = encode_turns(trie, &turns);
            if !toks.is_empty() {
                for _ in 0..oversample.max(1) {
                    packer.push(&toks, &masks)?;
                }
                count += 1;
            }
        }
    }
    Ok(count)
}

/// Builds `public_chat_train.meis` and `public_chat_val.meis` (95/5 split) by streaming
/// all recognized datasets in `datasets_dir` + optional `bonsai_jsonl` + programmatic turns.
pub fn build_public_chat_shards(
    datasets_dir: &Path,
    bonsai_jsonl: Option<&Path>,
    train_out: &Path,
    val_out: &Path,
    seq_len: usize,
) -> Result<PublicChatStats, String> {
    let trie = CompactTrie::p0_default();
    let mut packer = SplitPacker::new(train_out, val_out, seq_len)?;

    let dolly_path = datasets_dir.join("databricks-dolly-15k.jsonl");
    if dolly_path.exists() {
        let n = stream_dolly_jsonl(&dolly_path, &trie, &mut packer)?;
        println!("[public-chat] loaded {} conversations from {}", n, dolly_path.display());
    }

    let alpaca_path = datasets_dir.join("alpaca_data_cleaned.json");
    if alpaca_path.exists() {
        let n = stream_alpaca_json(&alpaca_path, &trie, &mut packer)?;
        println!("[public-chat] loaded {} conversations from {}", n, alpaca_path.display());
    }

    let wizard_path = datasets_dir.join("WizardLM_evol_instruct_V2_143k.json");
    if wizard_path.exists() {
        let n = stream_sharegpt_json(&wizard_path, &trie, &mut packer)?;
        println!("[public-chat] loaded {} conversations from {}", n, wizard_path.display());
    }

    let guanaco_path = datasets_dir.join("openassistant_best_replies_train.jsonl");
    if guanaco_path.exists() {
        let n = stream_guanaco_jsonl(&guanaco_path, &trie, &mut packer)?;
        println!("[public-chat] loaded {} conversations from {}", n, guanaco_path.display());
    }

    let stories_path = datasets_dir.join("TinyStoriesV2-GPT4-valid.txt");
    if stories_path.exists() {
        let n = stream_tinystories_txt(&stories_path, &trie, &mut packer)?;
        println!("[public-chat] loaded {} stories from {}", n, stories_path.display());
    }

    if let Some(bp) = bonsai_jsonl {
        if bp.exists() {
            let n = stream_bonsai_jsonl(bp, &trie, 5, &mut packer)?;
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
            packer.push(&s.tokens[start..end], &s.mask[start..end])?;
        }
    }

    if packer.num_conversations == 0 {
        return Err(format!(
            "no public chat datasets found in {}",
            datasets_dir.display()
        ));
    }

    packer.finish()
}
