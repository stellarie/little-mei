//! Interactive & scripted `--chat` mode with Live `<|call:name|>` Cartridge Swapper.
//!
//! Loads `chat.mei` via zero-copy `mmap` (`< 100 MB` RSS), runs multi-turn autoregressive
//! decode with circular KV cache, and intercepts `<|call:math|>expr<|end|>` (or `<|call:code|>`)
//! to pause `chat.mei`, `mmap`-swap in `math.mei` (or run the deterministic Rust math handler),
//! inject `<|result:math|>ans<|end|>`, and resume `chat.mei`.

use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use mei_core::format::{MeiCartridgeRef, SectionId};
use mei_core::trie::{
    CompactTrie, TOK_ASSISTANT, TOK_BOS, TOK_CALL_CODE, TOK_CALL_LOGIC, TOK_CALL_MATH, TOK_END,
    TOK_EOS, TOK_ERROR_LOGIC, TOK_ERROR_MATH, TOK_RESULT_CODE, TOK_RESULT_LOGIC, TOK_RESULT_MATH,
    TOK_USER,
};

use crate::context::ContextManager;
use crate::cpu::{CpuRuntime, CpuScratch, KvCache};
use crate::logic::evaluate_logic_prog;
use crate::mem::{open_mmap, self_rss, MmapFile};
use crate::model::MeiModel;

/// Evaluates a deterministic arithmetic expression or linear equation (`solve: ax + b = c`).
pub fn evaluate_math_expr(raw: &str) -> Result<String, String> {
    let mut s = raw.trim();
    loop {
        let lower = s.to_ascii_lowercase();
        let mut stripped = false;
        for prefix in [
            "solve:",
            "solve ",
            "compute:",
            "compute ",
            "evaluate:",
            "evaluate ",
            "calculate:",
            "calculate ",
            "what is ",
        ] {
            if lower.starts_with(prefix) {
                s = s[prefix.len()..].trim();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    let mut s = s.trim_end_matches(['.', '?', '!']).trim();

    if s.contains('=') && s.contains('x') {
        if s.starts_with('(') && !s.contains(')') {
            s = s.trim_start_matches('(').trim();
        }
        return solve_linear_x(s);
    }

    let val = eval_arith(s)?;
    Ok(format_number(val))
}

/// Evaluates a math expression after resolving `$ans`, `$ans1`, `$ans2` via `ContextManager`.
pub fn evaluate_math_expr_with_context(raw: &str, ctx: &ContextManager) -> Result<String, String> {
    let resolved = ctx.resolve_ans_vars(raw);
    evaluate_math_expr(&resolved)
}

fn parse_numeric_result(ans: &str) -> Option<f64> {
    let s = ans.trim();
    let num_str = s.strip_prefix("x = ").unwrap_or(s).trim();
    num_str.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Cleans a specialist cartridge's emitted text into a candidate symbolic math expression.
pub fn clean_specialist_math_output(raw: &str) -> String {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("")
        .trim_matches(|c| c == '`' || c == '"' || c == '\'')
        .trim();
    let lower = first_line.to_ascii_lowercase();
    for prefix in [
        "expression:",
        "expr:",
        "formula:",
        "equation:",
        "answer:",
        "result:",
    ] {
        if lower.starts_with(prefix) {
            return first_line[prefix.len()..].trim().to_string();
        }
    }
    first_line.to_string()
}

fn format_number(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 && v.abs() < 1e15 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.6}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Solves `a*x + b = c` (e.g. `3x + 7 = 22`, `-2x - 4 = 10`, `5x = 25`).
fn solve_linear_x(eq: &str) -> Result<String, String> {
    let parts: Vec<&str> = eq.split('=').collect();
    if parts.len() != 2 {
        return Err(format!("invalid equation: {eq}"));
    }
    let lhs: String = parts[0].chars().filter(|c| !c.is_whitespace()).collect();
    let rhs = eval_arith(parts[1].trim())?;

    let x_pos = lhs.find('x').ok_or_else(|| format!("no x in lhs: {eq}"))?;
    let a_str = lhs[..x_pos].trim_end_matches('*');
    let a: f64 = match a_str {
        "" | "+" => 1.0,
        "-" => -1.0,
        other => other
            .parse::<f64>()
            .map_err(|e| format!("invalid x coeff '{other}': {e}"))?,
    };
    if a.abs() < 1e-12 {
        return Err("zero coefficient for x".into());
    }
    let rest = &lhs[x_pos + 1..];
    let b: f64 = if rest.is_empty() {
        0.0
    } else {
        eval_arith(rest)?
    };
    let x = (rhs - b) / a;
    Ok(format!("x = {}", format_number(x)))
}

/// Simple recursive-descent arithmetic evaluator (`+`, `-`, `*`, `/`, `%`, parentheses, unary).
fn eval_arith(input: &str) -> Result<f64, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let val = parse_expr(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err(format!(
            "unexpected trailing input in math expr: '{}'",
            &input[pos..]
        ));
    }
    Ok(val)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_expr(b: &[u8], pos: &mut usize) -> Result<f64, String> {
    let mut left = parse_term(b, pos)?;
    loop {
        skip_ws(b, pos);
        if *pos >= b.len() {
            break;
        }
        match b[*pos] {
            b'+' => {
                *pos += 1;
                left += parse_term(b, pos)?;
            }
            b'-' => {
                *pos += 1;
                left -= parse_term(b, pos)?;
            }
            _ => break,
        }
    }
    Ok(left)
}

fn parse_term(b: &[u8], pos: &mut usize) -> Result<f64, String> {
    let mut left = parse_unary(b, pos)?;
    loop {
        skip_ws(b, pos);
        if *pos >= b.len() {
            break;
        }
        match b[*pos] {
            b'*' => {
                *pos += 1;
                left *= parse_unary(b, pos)?;
            }
            b'/' => {
                *pos += 1;
                let right = parse_unary(b, pos)?;
                if right.abs() < 1e-12 {
                    return Err("division by zero".into());
                }
                left /= right;
            }
            b'%' => {
                *pos += 1;
                let right = parse_unary(b, pos)?;
                if right.abs() < 1e-12 {
                    return Err("modulo by zero".into());
                }
                left %= right;
            }
            _ => break,
        }
    }
    Ok(left)
}

fn parse_unary(b: &[u8], pos: &mut usize) -> Result<f64, String> {
    skip_ws(b, pos);
    if *pos < b.len() {
        if b[*pos] == b'-' {
            *pos += 1;
            return Ok(-parse_unary(b, pos)?);
        }
        if b[*pos] == b'+' {
            *pos += 1;
            return parse_unary(b, pos);
        }
    }
    parse_primary(b, pos)
}

fn parse_primary(b: &[u8], pos: &mut usize) -> Result<f64, String> {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("unexpected end of math expression".into());
    }
    if b[*pos] == b'(' {
        *pos += 1;
        let v = parse_expr(b, pos)?;
        skip_ws(b, pos);
        if *pos >= b.len() || b[*pos] != b')' {
            return Err("unclosed '(' in math expression".into());
        }
        *pos += 1;
        return Ok(v);
    }
    let start = *pos;
    while *pos < b.len() && (b[*pos].is_ascii_digit() || b[*pos] == b'.') {
        *pos += 1;
    }
    if *pos == start {
        return Err(format!("expected number at byte {start}"));
    }
    let num_str = std::str::from_utf8(&b[start..*pos]).map_err(|e| e.to_string())?;
    num_str
        .parse::<f64>()
        .map_err(|e| format!("invalid number '{num_str}': {e}"))
}

/// Metrics and output from one multi-turn chat generation step.
#[derive(Debug, Clone)]
pub struct ChatTurnResult {
    pub text: String,
    pub tokens_generated: usize,
    pub swaps: usize,
    pub prefill_ms: f64,
    pub decode_tok_per_sec: f64,
    pub elapsed_secs: f64,
    pub tok_per_sec: f64,
    pub peak_rss_bytes: u64,
}

/// Sampling configuration for autoregressive chat decode.
#[derive(Debug, Clone, Copy)]
pub struct SamplingConfig {
    pub greedy: bool,
    pub top_k: usize,
    pub temperature: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            greedy: false,
            top_k: 20,
            temperature: 0.7,
            repetition_penalty: 1.15,
            seed: 2026_0512,
        }
    }
}

/// Deterministic XorShift64 PRNG for sampling.
struct SamplerRng {
    state: u64,
}

impl SamplerRng {
    fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        ((x >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// Samples a token ID from `logits` using optional repetition penalty, top-k, and temperature.
pub fn sample_token(
    logits: &[f32],
    recent_tokens: &[u16],
    cfg: &SamplingConfig,
    rng_state: &mut u64,
) -> u16 {
    if cfg.greedy || cfg.temperature <= 0.0 {
        let mut best_id = 0u16;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_id = i as u16;
            }
        }
        return best_id;
    }

    let mut adjusted = logits.to_vec();
    if cfg.repetition_penalty > 1.0 {
        let window_start = recent_tokens.len().saturating_sub(64);
        for &tok in &recent_tokens[window_start..] {
            let idx = tok as usize;
            if idx < adjusted.len() {
                if adjusted[idx] > 0.0 {
                    adjusted[idx] /= cfg.repetition_penalty;
                } else {
                    adjusted[idx] *= cfg.repetition_penalty;
                }
            }
        }
    }

    let k = cfg.top_k.max(1).min(adjusted.len());
    let mut top: Vec<(u16, f32)> = adjusted
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u16, v))
        .collect();
    top.select_nth_unstable_by(k - 1, |a, b| b.1.total_cmp(&a.1));
    top.truncate(k);

    let max_l = top.iter().map(|&(_, v)| v).fold(f32::NEG_INFINITY, f32::max);
    let inv_t = 1.0 / cfg.temperature.max(1e-4);
    let mut probs = Vec::with_capacity(k);
    let mut sum = 0.0f32;
    for &(id, v) in &top {
        let p = ((v - max_l) * inv_t).exp();
        sum += p;
        probs.push((id, p));
    }

    let mut rng = SamplerRng::new(*rng_state);
    let r = rng.next_f32() * sum;
    *rng_state = rng.state;
    let mut acc = 0.0f32;
    for &(id, p) in &probs {
        acc += p;
        if acc >= r {
            return id;
        }
    }
    probs[0].0
}

/// Stateful multi-turn chat session with zero-overlap `<|call:name|>` cartridge swapping.
///
/// Owns `chat_mmap` so it can be unmapped BEFORE mapping a specialist cartridge (`math.mei`
/// or `code.mei`) and re-mapped AFTER the specialist is dropped, keeping PeakWorkingSetSize
/// under 90 MiB while preserving the conversation's `KvCache` across swaps.
pub struct ChatSession {
    pub chat_path: PathBuf,
    chat_mmap: Option<MmapFile>,
    kv: Option<KvCache>,
    scratch: Option<CpuScratch>,
    loops: usize,
    max_threads: i32,
    pub trie: CompactTrie,
    pub context: ContextManager,
    pub math_path: Option<PathBuf>,
    pub code_path: Option<PathBuf>,
    pub logic_path: Option<PathBuf>,
    pub sampling: SamplingConfig,
    pub rng_state: u64,
}

impl ChatSession {
    pub fn new(
        chat_path: PathBuf,
        math_path: Option<PathBuf>,
    ) -> Result<Self, String> {
        Self::with_sampling(chat_path, math_path, None, None, SamplingConfig::default())
    }

    pub fn with_sampling(
        chat_path: PathBuf,
        math_path: Option<PathBuf>,
        code_path: Option<PathBuf>,
        logic_path: Option<PathBuf>,
        sampling: SamplingConfig,
    ) -> Result<Self, String> {
        let mmap = open_mmap(&chat_path)
            .map_err(|e| format!("mmap {}: {e}", chat_path.display()))?;
        let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;
        let trie = MeiCartridgeRef::parse(mmap.as_slice())
            .ok()
            .and_then(|c| c.section(SectionId::Trie))
            .and_then(|b| CompactTrie::from_bytes(b).ok())
            .unwrap_or_else(CompactTrie::p0_default);
        let context = ContextManager::new(trie.clone());
        let loops = model.config.default_loops.max(1) as usize;
        let rt = CpuRuntime::new(&model, 1, loops);
        let (kv, scratch, loops, max_threads) = rt.into_parts();
        let rng_state = sampling.seed;
        Ok(Self {
            chat_path,
            chat_mmap: Some(mmap),
            kv: Some(kv),
            scratch: Some(scratch),
            loops,
            max_threads,
            trie,
            context,
            math_path,
            code_path,
            logic_path,
            sampling,
            rng_state,
        })
    }

    /// Zero-overlap swap: unmaps `chat.mei`, runs the specialist cartridge, drops it,
    /// and re-maps `chat.mei` before returning.
    fn run_specialist_zero_overlap(
        &mut self,
        specialist_path: &Path,
        payload: &str,
        max_tokens: usize,
    ) -> Result<String, String> {
        // 1. Drop/unmap chat.mei BEFORE mapping the specialist cartridge.
        self.chat_mmap = None;

        // 2. Run specialist cartridge (maps, decodes, and unmaps before returning).
        let res = run_specialist_cartridge(specialist_path, payload, max_tokens);

        // 3. Re-map chat.mei BEFORE resuming synthesis.
        self.chat_mmap = Some(
            open_mmap(&self.chat_path)
                .map_err(|e| format!("re-mmap {}: {e}", self.chat_path.display()))?,
        );

        res
    }

    /// Dispatches a `<|call:math|>` or `<|call:code|>` specialist call.
    ///
    /// For `math` (two-tier symbolic pipeline):
    /// 1. Try `evaluate_math_expr(payload)` directly (instant, 0 swap overhead, 100% exact).
    /// 2. If that fails (e.g. a natural-language word problem) and `math_path` is set,
    ///    zero-overlap swap to `math.mei` to translate the word problem into a symbolic
    ///    expression, then pass the cleaned expression through `evaluate_math_expr`.
    pub fn handle_specialist_call(
        &mut self,
        call_tok: u16,
        payload: &str,
    ) -> Result<(u16, String), String> {
        match call_tok {
            TOK_CALL_MATH => {
                if let Ok(exact) = evaluate_math_expr_with_context(payload, &self.context) {
                    if let Some(v) = parse_numeric_result(&exact) {
                        self.context.record_math_result(v);
                    }
                    return Ok((TOK_RESULT_MATH, exact));
                }
                if let Some(mpath) = self.math_path.clone() {
                    let raw = self.run_specialist_zero_overlap(&mpath, payload, 64)?;
                    let cleaned = clean_specialist_math_output(&raw);
                    if let Ok(exact) = evaluate_math_expr_with_context(&cleaned, &self.context) {
                        if let Some(v) = parse_numeric_result(&exact) {
                            self.context.record_math_result(v);
                        }
                        Ok((TOK_RESULT_MATH, exact))
                    } else if !cleaned.is_empty() {
                        Ok((TOK_RESULT_MATH, cleaned))
                    } else {
                        Ok((TOK_RESULT_MATH, raw))
                    }
                } else {
                    match evaluate_math_expr_with_context(payload, &self.context) {
                        Ok(ans) => {
                            if let Some(v) = parse_numeric_result(&ans) {
                                self.context.record_math_result(v);
                            }
                            Ok((TOK_RESULT_MATH, ans))
                        }
                        Err(e) => Ok((TOK_ERROR_MATH, e)),
                    }
                }
            }
            TOK_CALL_CODE => {
                if let Some(cpath) = self.code_path.clone() {
                    let ans = self.run_specialist_zero_overlap(&cpath, payload, 160)?;
                    Ok((TOK_RESULT_CODE, ans))
                } else {
                    Ok((TOK_RESULT_CODE, "ok".to_string()))
                }
            }
            TOK_CALL_LOGIC => {
                if let Ok(verdict) = evaluate_logic_prog(payload) {
                    return Ok((TOK_RESULT_LOGIC, verdict));
                }
                if let Some(lpath) = self.logic_path.clone() {
                    let raw = self.run_specialist_zero_overlap(&lpath, payload, 128)?;
                    match evaluate_logic_prog(&raw) {
                        Ok(verdict) => Ok((TOK_RESULT_LOGIC, verdict)),
                        Err(e) => {
                            let trimmed = raw.trim();
                            if !trimmed.is_empty() {
                                Ok((TOK_RESULT_LOGIC, trimmed.to_string()))
                            } else {
                                Ok((TOK_ERROR_LOGIC, e))
                            }
                        }
                    }
                } else {
                    match evaluate_logic_prog(payload) {
                        Ok(verdict) => Ok((TOK_RESULT_LOGIC, verdict)),
                        Err(e) => Ok((TOK_ERROR_LOGIC, e)),
                    }
                }
            }
            _ => Ok((TOK_ERROR_MATH, "unsupported specialist".to_string())),
        }
    }

    /// Runs one user turn: prefills `<|user|>{user_input}<|end|><|assistant|>`,
    /// decodes until `<|end|>` or `<|eos|>` or `max_tokens`, and transparently intercepts
    /// `<|call:math|>` / `<|call:code|>` to swap in the specialist and resume `chat.mei`.
    pub fn run_turn(&mut self, user_input: &str, max_tokens: usize) -> Result<ChatTurnResult, String> {
        let t0 = Instant::now();
        self.context.auto_pin_from_user_turn(user_input);

        let is_first = self.kv.as_ref().map(|k| k.pos[0] == 0).unwrap_or(true);
        let mut prompt_u16 = Vec::with_capacity(user_input.len() + 5);
        if is_first {
            prompt_u16.push(TOK_BOS);
        }
        prompt_u16.push(TOK_USER);
        prompt_u16.extend_from_slice(&self.trie.encode_str(user_input));
        prompt_u16.push(TOK_END);
        prompt_u16.push(TOK_ASSISTANT);

        let mut pending_prefill: Vec<u32> = prompt_u16.iter().map(|&t| t as u32).collect();
        let mut out_tokens: Vec<u16> = Vec::new();
        let mut generated = 0usize;
        let mut swaps = 0usize;
        let mut prefill_ms = 0.0f64;
        let mut decode_secs = 0.0f64;
        let mut first_prefill = true;

        loop {
            if self.chat_mmap.is_none() {
                self.chat_mmap = Some(
                    open_mmap(&self.chat_path)
                        .map_err(|e| format!("mmap {}: {e}", self.chat_path.display()))?,
                );
            }

            let pending_call: Option<(u16, String)> = {
                let mmap = self.chat_mmap.as_ref().unwrap();
                let model = MeiModel::from_cartridge_bytes_unchecked(mmap.as_slice())?;
                let mut rt = CpuRuntime::from_parts(
                    &model,
                    self.kv.take().expect("kv missing"),
                    self.scratch.take().expect("scratch missing"),
                    self.loops,
                    self.max_threads,
                );

                let t_p = Instant::now();
                let _ = rt.prefill(&pending_prefill);
                if first_prefill {
                    prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;
                    first_prefill = false;
                }

                let t_dec = Instant::now();
                let mut cur_tok = sample_token(
                    rt.last_logits(),
                    &out_tokens,
                    &self.sampling,
                    &mut self.rng_state,
                );
                let mut next = [0u32; 1];
                let mut call_req = None;

                while generated < max_tokens {
                    if cur_tok == TOK_END || cur_tok == TOK_EOS {
                        break;
                    }

                    if cur_tok == TOK_CALL_MATH
                        || cur_tok == TOK_CALL_CODE
                        || cur_tok == TOK_CALL_LOGIC
                    {
                        let call_tok = cur_tok;
                        out_tokens.push(call_tok);
                        generated += 1;

                        // Collect call payload until TOK_END (capped at 128 tokens or remaining max_tokens).
                        // Disable repetition penalty inside call payloads so repeated digits (e.g. 66, 18, 44) are never penalized.
                        let payload_sampling = SamplingConfig {
                            repetition_penalty: 1.0,
                            ..self.sampling
                        };
                        let mut payload_toks = Vec::new();
                        for _ in 0..128 {
                            if generated >= max_tokens {
                                break;
                            }
                            rt.decode_step(&[cur_tok as u32], &mut next);
                            cur_tok = sample_token(
                                rt.last_logits(),
                                &out_tokens,
                                &payload_sampling,
                                &mut self.rng_state,
                            );
                            generated += 1;
                            if cur_tok == TOK_END || cur_tok == TOK_EOS {
                                out_tokens.push(cur_tok);
                                break;
                            }
                            payload_toks.push(cur_tok);
                            out_tokens.push(cur_tok);
                        }
                        // Feed the call-closing TOK_END into KV cache before injecting `<|result:*|>`
                        // so KV sees exact `<|call:*|>payload<|end|><|result:*|>ans<|end|>` alignment.
                        rt.decode_step(&[TOK_END as u32], &mut next);

                        let payload_str = self.trie.decode_to_string(&payload_toks);
                        call_req = Some((call_tok, payload_str));
                        break;
                    }

                    out_tokens.push(cur_tok);
                    generated += 1;
                    rt.decode_step(&[cur_tok as u32], &mut next);
                    cur_tok = sample_token(
                        rt.last_logits(),
                        &out_tokens,
                        &self.sampling,
                        &mut self.rng_state,
                    );
                }

                decode_secs += t_dec.elapsed().as_secs_f64();

                if call_req.is_none() {
                    // Feed TOK_END into KV cache so the next turn sees exact `<|assistant|>...<|end|><|user|>` alignment
                    rt.decode_step(&[TOK_END as u32], &mut next);
                }

                let (kv, scratch, loops, max_threads) = rt.into_parts();
                self.kv = Some(kv);
                self.scratch = Some(scratch);
                self.loops = loops;
                self.max_threads = max_threads;
                call_req
            };

            if let Some((call_tok, payload_str)) = pending_call {
                let (res_tok, ans) = self.handle_specialist_call(call_tok, &payload_str)?;
                swaps += 1;

                let mut inject_u16 = Vec::new();
                inject_u16.push(res_tok);
                inject_u16.extend_from_slice(&self.trie.encode_str(&ans));
                inject_u16.push(TOK_END);
                out_tokens.extend_from_slice(&inject_u16);

                // For a real code specialist result, stop the turn right after emitting
                // `<|result:code|>...<|end|>` so chat doesn't waste tokens re-copying the code.
                if res_tok == TOK_RESULT_CODE && ans != "ok" {
                    break;
                }

                pending_prefill = inject_u16.iter().map(|&t| t as u32).collect();
                continue;
            }
            break;
        }

        let decode_tok_per_sec = if generated > 0 {
            generated as f64 / decode_secs.max(1e-6)
        } else {
            0.0
        };

        let elapsed = t0.elapsed().as_secs_f64();
        let tps = generated as f64 / elapsed.max(1e-6);
        let rss = self_rss();

        Ok(ChatTurnResult {
            text: self.trie.decode_to_string(&out_tokens),
            tokens_generated: generated,
            swaps,
            prefill_ms,
            decode_tok_per_sec,
            elapsed_secs: elapsed,
            tok_per_sec: tps,
            peak_rss_bytes: rss.peak_working_set_bytes,
        })
    }
}

/// Zero-copy `mmap`-swaps a specialist cartridge (e.g. `math.mei`), runs one decode pass,
/// and drops the `MmapFile` & `CpuRuntime` before returning.
pub fn run_specialist_cartridge(
    path: &Path,
    prompt: &str,
    max_tokens: usize,
) -> Result<String, String> {
    let mmap = open_mmap(path).map_err(|e| format!("mmap specialist {}: {e}", path.display()))?;
    let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;
    let trie = MeiCartridgeRef::parse(mmap.as_slice())
        .ok()
        .and_then(|c| c.section(SectionId::Trie))
        .and_then(|b| CompactTrie::from_bytes(b).ok())
        .unwrap_or_else(CompactTrie::p0_default);

    let loops = model.config.default_loops.max(1) as usize;
    let mut rt = CpuRuntime::new(&model, 1, loops);

    let mut prompt_u16 = Vec::with_capacity(prompt.len() + 5);
    prompt_u16.push(TOK_BOS);
    prompt_u16.push(TOK_USER);
    prompt_u16.extend_from_slice(&trie.encode_str(prompt));
    prompt_u16.push(TOK_END);
    prompt_u16.push(TOK_ASSISTANT);
    let prompt_u32: Vec<u32> = prompt_u16.iter().map(|&t| t as u32).collect();

    let mut cur = rt.prefill(&prompt_u32) as u16;
    let mut out = Vec::new();
    let mut next = [0u32; 1];
    for _ in 0..max_tokens {
        if cur == TOK_END || cur == TOK_EOS {
            break;
        }
        out.push(cur);
        rt.decode_step(&[cur as u32], &mut next);
        cur = next[0] as u16;
    }
    Ok(trie.decode_to_string(&out))
}

/// Runs one turn on Vulkan GPU (`--vk`) via 1-submit-per-token `VkRuntime`.
/// Runs a specialist cartridge on Vulkan (`VkRuntime`), then drops the `VkRuntime` and `MmapFile`
/// before returning `(decoded_text, specialist_peak_vram_bytes)`.
fn run_specialist_vk(
    ctx: &little_vk::host::VkCtx,
    vk_root: &Path,
    path: &Path,
    prompt: &str,
    max_tokens: usize,
) -> Result<(String, u64), String> {
    let mmap = open_mmap(path).map_err(|e| format!("mmap specialist {}: {e}", path.display()))?;
    let model = MeiModel::from_cartridge_bytes_unchecked(mmap.as_slice())?;
    let trie = MeiCartridgeRef::parse_unchecked(mmap.as_slice())
        .ok()
        .and_then(|c| c.section(SectionId::Trie))
        .and_then(|b| CompactTrie::from_bytes(b).ok())
        .unwrap_or_else(CompactTrie::p0_default);
    let loops = model.config.default_loops.max(1) as usize;
    let mut rt = crate::vk::VkRuntime::new(ctx, vk_root, &model, 1, loops)?;
    let spec_vram = rt.peak_vram_bytes();
    drop(model);
    drop(mmap);

    let mut prompt_u16 = Vec::with_capacity(prompt.len() + 5);
    prompt_u16.push(TOK_BOS);
    prompt_u16.push(TOK_USER);
    prompt_u16.extend_from_slice(&trie.encode_str(prompt));
    prompt_u16.push(TOK_END);
    prompt_u16.push(TOK_ASSISTANT);
    let prompt_u32: Vec<u32> = prompt_u16.iter().map(|&t| t as u32).collect();

    let mut cur = rt.prefill(&prompt_u32)? as u16;
    let mut out = Vec::new();
    let mut next = [0u32; 1];
    for _ in 0..max_tokens {
        if cur == TOK_END || cur == TOK_EOS {
            break;
        }
        out.push(cur);
        rt.decode_step(&[cur as u32], &mut next)?;
        cur = next[0] as u16;
    }
    Ok((trie.decode_to_string(&out), spec_vram))
}

fn run_chat_vk_cli(
    chat_path: &Path,
    math_path: Option<&Path>,
    code_path: Option<&Path>,
    logic_path: Option<&Path>,
    scripted_prompt: Option<&str>,
    max_tokens: usize,
    sampling: SamplingConfig,
) -> Result<(), String> {
    let vk_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("little-infer")
        .join("vulkan");
    let mmap = open_mmap(chat_path)
        .map_err(|e| format!("mmap {}: {e}", chat_path.display()))?;
    let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;
    let trie = MeiCartridgeRef::parse_unchecked(mmap.as_slice())
        .ok()
        .and_then(|c| c.section(SectionId::Trie))
        .and_then(|b| CompactTrie::from_bytes(b).ok())
        .unwrap_or_else(CompactTrie::p0_default);
    let loops = model.config.default_loops.max(1) as usize;
    let ctx = little_vk::host::VkCtx::new(0, 0, true)?;
    let info = ctx.info()?;
    let mut rt = crate::vk::VkRuntime::new(&ctx, &vk_root, &model, 1, loops)?;
    // Unmap cartridge after GPU upload so host RSS drops immediately.
    let cfg = model.config;
    drop(model);
    drop(mmap);

    let init_rss = self_rss();
    let mut peak_vram_total = rt.peak_vram_bytes();
    println!(
        "[chat-vk] loaded {} on \"{}\" (D={}, F={}, layers={}+{}+{}, loops={}, flags=0x{:x}, theta={}) | PeakVRAM={:.2} MiB | PeakRSS={:.2} MiB",
        chat_path.display(),
        info.name,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_prelude,
        cfg.n_core,
        cfg.n_coda,
        loops,
        cfg.flags,
        cfg.rope_theta(),
        peak_vram_total as f64 / (1024.0 * 1024.0),
        init_rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
    );

    let mut context = ContextManager::new(trie.clone());
    let mut rng_state = sampling.seed;
    let mut run_one = |user_input: &str| -> Result<(), String> {
        context.auto_pin_from_user_turn(user_input);

        let is_first = rt.pos() == 0;
        let mut prompt_u16 = Vec::with_capacity(user_input.len() + 5);
        if is_first {
            prompt_u16.push(TOK_BOS);
        }
        prompt_u16.push(TOK_USER);
        prompt_u16.extend_from_slice(&trie.encode_str(user_input));
        prompt_u16.push(TOK_END);
        prompt_u16.push(TOK_ASSISTANT);
        let mut pending_prefill: Vec<u32> = prompt_u16.iter().map(|&t| t as u32).collect();

        let mut out_tokens: Vec<u16> = Vec::new();
        let mut generated = 0usize;
        let mut swaps = 0usize;
        let mut prefill_ms = 0.0f64;
        let mut decode_secs = 0.0f64;
        let mut gpu_us_sum = 0.0f64;
        let mut gpu_steps = 0usize;
        let mut first_prefill = true;
        let mut next = [0u32; 1];

        loop {
            let t_p = Instant::now();
            let _ = rt.prefill(&pending_prefill)?;
            if first_prefill {
                prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;
                first_prefill = false;
            }

            let t_dec = Instant::now();
            let mut cur_tok = sample_token(rt.last_logits(), &out_tokens, &sampling, &mut rng_state);
            let mut call_req: Option<(u16, String)> = None;

            while generated < max_tokens {
                if cur_tok == TOK_END || cur_tok == TOK_EOS {
                    break;
                }
                if cur_tok == TOK_CALL_MATH
                    || cur_tok == TOK_CALL_CODE
                    || cur_tok == TOK_CALL_LOGIC
                {
                    let call_tok = cur_tok;
                    out_tokens.push(call_tok);
                    generated += 1;

                    let payload_sampling = SamplingConfig {
                        repetition_penalty: 1.0,
                        ..sampling
                    };
                    let mut payload_toks = Vec::new();
                    for _ in 0..128 {
                        if generated >= max_tokens {
                            break;
                        }
                        rt.decode_step(&[cur_tok as u32], &mut next)?;
                        gpu_us_sum += rt.last_gpu_us();
                        gpu_steps += 1;
                        cur_tok = sample_token(
                            rt.last_logits(),
                            &out_tokens,
                            &payload_sampling,
                            &mut rng_state,
                        );
                        generated += 1;
                        if cur_tok == TOK_END || cur_tok == TOK_EOS {
                            out_tokens.push(cur_tok);
                            break;
                        }
                        payload_toks.push(cur_tok);
                        out_tokens.push(cur_tok);
                    }
                    rt.decode_step(&[TOK_END as u32], &mut next)?;
                    let payload_str = trie.decode_to_string(&payload_toks);
                    call_req = Some((call_tok, payload_str));
                    break;
                }

                out_tokens.push(cur_tok);
                generated += 1;
                rt.decode_step(&[cur_tok as u32], &mut next)?;
                gpu_us_sum += rt.last_gpu_us();
                gpu_steps += 1;
                cur_tok = sample_token(rt.last_logits(), &out_tokens, &sampling, &mut rng_state);
            }
            decode_secs += t_dec.elapsed().as_secs_f64();

            if let Some((call_tok, payload_str)) = call_req {
                let (res_tok, ans, spec_vram) = match call_tok {
                    TOK_CALL_MATH => {
                        if let Ok(exact) = evaluate_math_expr_with_context(&payload_str, &context) {
                            if let Some(v) = parse_numeric_result(&exact) {
                                context.record_math_result(v);
                            }
                            (TOK_RESULT_MATH, exact, 0u64)
                        } else if let Some(mpath) = math_path {
                            let (raw, sv) = run_specialist_vk(&ctx, &vk_root, mpath, &payload_str, 64)?;
                            let cleaned = clean_specialist_math_output(&raw);
                            if let Ok(exact) = evaluate_math_expr_with_context(&cleaned, &context) {
                                if let Some(v) = parse_numeric_result(&exact) {
                                    context.record_math_result(v);
                                }
                                (TOK_RESULT_MATH, exact, sv)
                            } else if !cleaned.is_empty() {
                                (TOK_RESULT_MATH, cleaned, sv)
                            } else {
                                (TOK_RESULT_MATH, raw, sv)
                            }
                        } else {
                            match evaluate_math_expr_with_context(&payload_str, &context) {
                                Ok(ans) => {
                                    if let Some(v) = parse_numeric_result(&ans) {
                                        context.record_math_result(v);
                                    }
                                    (TOK_RESULT_MATH, ans, 0u64)
                                }
                                Err(e) => (TOK_ERROR_MATH, e, 0u64),
                            }
                        }
                    }
                    TOK_CALL_CODE => {
                        if let Some(cpath) = code_path {
                            let (ans, sv) = run_specialist_vk(&ctx, &vk_root, cpath, &payload_str, 160)?;
                            (TOK_RESULT_CODE, ans, sv)
                        } else {
                            (TOK_RESULT_CODE, "ok".to_string(), 0u64)
                        }
                    }
                    TOK_CALL_LOGIC => {
                        if let Ok(verdict) = evaluate_logic_prog(&payload_str) {
                            (TOK_RESULT_LOGIC, verdict, 0u64)
                        } else if let Some(lpath) = logic_path {
                            let (raw, sv) = run_specialist_vk(&ctx, &vk_root, lpath, &payload_str, 128)?;
                            match evaluate_logic_prog(&raw) {
                                Ok(verdict) => (TOK_RESULT_LOGIC, verdict, sv),
                                Err(e) => {
                                    let trimmed = raw.trim();
                                    if !trimmed.is_empty() {
                                        (TOK_RESULT_LOGIC, trimmed.to_string(), sv)
                                    } else {
                                        (TOK_ERROR_LOGIC, e, sv)
                                    }
                                }
                            }
                        } else {
                            match evaluate_logic_prog(&payload_str) {
                                Ok(verdict) => (TOK_RESULT_LOGIC, verdict, 0u64),
                                Err(e) => (TOK_ERROR_LOGIC, e, 0u64),
                            }
                        }
                    }
                    _ => (TOK_ERROR_MATH, "unsupported specialist".to_string(), 0u64),
                };

                peak_vram_total = peak_vram_total.max(rt.peak_vram_bytes().max(spec_vram));
                swaps += 1;

                let mut inject_u16 = Vec::new();
                inject_u16.push(res_tok);
                inject_u16.extend_from_slice(&trie.encode_str(&ans));
                inject_u16.push(TOK_END);
                out_tokens.extend_from_slice(&inject_u16);

                if res_tok == TOK_RESULT_CODE && ans != "ok" {
                    let _ = rt.prefill(&inject_u16.iter().map(|&t| t as u32).collect::<Vec<_>>())?;
                    break;
                }

                pending_prefill = inject_u16.iter().map(|&t| t as u32).collect();
                continue;
            }

            rt.decode_step(&[TOK_END as u32], &mut next)?;
            break;
        }

        let decode_tps = if generated > 0 {
            generated as f64 / decode_secs.max(1e-6)
        } else {
            0.0
        };
        let avg_gpu_ms = if gpu_steps > 0 {
            (gpu_us_sum / gpu_steps as f64) / 1000.0
        } else {
            0.0
        };
        let rss = self_rss();
        println!("assistant> {}", trie.decode_to_string(&out_tokens));
        println!(
            "[chat-vk] tokens={} | prefill={:.1}ms | decode={:.1} tok/s ({:.2} ms/tok, gpu={:.2} ms/tok) | swaps={} | PeakVRAM={:.2} MiB | PeakRSS={:.2} MiB",
            generated,
            prefill_ms,
            decode_tps,
            if decode_tps > 0.0 { 1000.0 / decode_tps } else { 0.0 },
            avg_gpu_ms,
            swaps,
            peak_vram_total as f64 / (1024.0 * 1024.0),
            rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
        );
        Ok(())
    };

    if let Some(prompt) = scripted_prompt {
        return run_one(prompt);
    }

    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();
    let mut stdout = io::stdout();
    let mut line = String::new();
    loop {
        write!(stdout, "user> ").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        line.clear();
        let n = stdin_lock.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit" | "quit" | "exit") {
            break;
        }
        run_one(trimmed)?;
    }
    Ok(())
}

/// Runs the `--chat <chat.mei> [--vk] [--math <math.mei>] [--code <code.mei>] [--logic <logic.mei>] [--prompt <text>] [--max-tokens N]` CLI.
pub fn run_chat_cli(args: &[String]) -> Result<(), String> {
    let mut chat_path: Option<PathBuf> = None;
    let mut math_path: Option<PathBuf> = None;
    let mut code_path: Option<PathBuf> = None;
    let mut logic_path: Option<PathBuf> = None;
    let mut scripted_prompt: Option<String> = None;
    let mut max_tokens: usize = 64;
    let mut use_vk = false;
    let mut sampling = SamplingConfig::default();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--chat" => {
                i += 1;
                chat_path = Some(PathBuf::from(
                    args.get(i).ok_or("--chat requires a <chat.mei> path")?,
                ));
            }
            "--math" => {
                i += 1;
                math_path = Some(PathBuf::from(
                    args.get(i).ok_or("--math requires a <math.mei> path")?,
                ));
            }
            "--code" => {
                i += 1;
                code_path = Some(PathBuf::from(
                    args.get(i).ok_or("--code requires a <code.mei> path")?,
                ));
            }
            "--logic" => {
                i += 1;
                logic_path = Some(PathBuf::from(
                    args.get(i).ok_or("--logic requires a <logic.mei> path")?,
                ));
            }
            "--prompt" => {
                i += 1;
                scripted_prompt = Some(
                    args.get(i)
                        .ok_or("--prompt requires a text string")?
                        .clone(),
                );
            }
            "--max-tokens" => {
                i += 1;
                let s = args.get(i).ok_or("--max-tokens requires a number")?;
                max_tokens = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --max-tokens: {e}"))?;
            }
            "--greedy" => {
                sampling.greedy = true;
            }
            "--vk" => {
                use_vk = true;
            }
            "--temp" => {
                i += 1;
                let s = args.get(i).ok_or("--temp requires a float")?;
                sampling.temperature = s
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --temp: {e}"))?;
            }
            "--top-k" => {
                i += 1;
                let s = args.get(i).ok_or("--top-k requires a number")?;
                sampling.top_k = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --top-k: {e}"))?;
            }
            "--rep-penalty" => {
                i += 1;
                let s = args.get(i).ok_or("--rep-penalty requires a float")?;
                sampling.repetition_penalty = s
                    .parse::<f32>()
                    .map_err(|e| format!("invalid --rep-penalty: {e}"))?;
            }
            other => return Err(format!("unknown --chat argument: {other}")),
        }
        i += 1;
    }

    let chat_path = chat_path.ok_or("missing --chat <chat.mei>")?;
    if use_vk {
        return run_chat_vk_cli(
            &chat_path,
            math_path.as_deref(),
            code_path.as_deref(),
            logic_path.as_deref(),
            scripted_prompt.as_deref(),
            max_tokens,
            sampling,
        );
    }
    let mut session =
        ChatSession::with_sampling(chat_path.clone(), math_path, code_path, logic_path, sampling)?;

    let (d_model, d_ff, n_prelude, n_core, n_coda, default_loops) = {
        let mmap = session.chat_mmap.as_ref().unwrap();
        let model = MeiModel::from_cartridge_bytes_unchecked(mmap.as_slice())?;
        (
            model.config.d_model,
            model.config.d_ff,
            model.config.n_prelude,
            model.config.n_core,
            model.config.n_coda,
            model.config.default_loops,
        )
    };

    let init_rss = self_rss();
    println!(
        "[chat] loaded {} (D={}, F={}, layers={}+{}+{}, loops={}) | PeakWorkingSetSize={:.2} MiB",
        chat_path.display(),
        d_model,
        d_ff,
        n_prelude,
        n_core,
        n_coda,
        default_loops,
        init_rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
    );

    if let Some(prompt) = scripted_prompt {
        let res = session.run_turn(&prompt, max_tokens)?;
        println!("assistant> {}", res.text);
        println!(
            "[chat] tokens={} | prefill={:.1}ms | decode={:.1} tok/s | swaps={} | PeakWorkingSetSize={:.2} MiB",
            res.tokens_generated,
            res.prefill_ms,
            res.decode_tok_per_sec,
            res.swaps,
            res.peak_rss_bytes as f64 / (1024.0 * 1024.0)
        );
        return Ok(());
    }

    // Interactive stdin REPL
    let stdin = io::stdin();
    let mut stdin_lock = stdin.lock();
    let mut stdout = io::stdout();
    let mut line = String::new();
    loop {
        write!(stdout, "user> ").map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
        line.clear();
        let n = stdin_lock.read_line(&mut line).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/quit" | "/exit" | "quit" | "exit") {
            break;
        }
        let res = session.run_turn(trimmed, max_tokens)?;
        writeln!(stdout, "assistant> {}", res.text).map_err(|e| e.to_string())?;
        writeln!(
            stdout,
            "[chat] tokens={} | prefill={:.1}ms | decode={:.1} tok/s | swaps={} | PeakWorkingSetSize={:.2} MiB",
            res.tokens_generated,
            res.prefill_ms,
            res.decode_tok_per_sec,
            res.swaps,
            res.peak_rss_bytes as f64 / (1024.0 * 1024.0)
        )
        .map_err(|e| e.to_string())?;
        stdout.flush().map_err(|e| e.to_string())?;
    }
    Ok(())
}
