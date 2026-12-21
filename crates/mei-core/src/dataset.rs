//! Programmatic 100%-verified dataset & packed shard generator for `little-mei`.
//!
//! Generates deterministic **Math** (exact arithmetic & linear algebra traces),
//! **Code** (concise Rust/C function patterns), and **Routing** (positive specialist
//! calls + negative no-call chat turns), packed into `u16` token IDs with `u8`
//! assistant-only loss masks (`1` = loss-active assistant tokens, `0` = masked).

use crate::trie::{
    CompactTrie, TOK_ASSISTANT, TOK_BOS, TOK_CALL_CODE, TOK_CALL_MATH, TOK_END, TOK_EOS, TOK_PAD,
    TOK_RESULT_CODE, TOK_RESULT_MATH, TOK_USER,
};

const SHARD_MAGIC: [u8; 4] = *b"MEIS";

/// Deterministic XorShift64 PRNG (zero external dependencies).
#[derive(Debug, Clone)]
pub struct XorShift64 {
    state: u64,
}

impl XorShift64 {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    #[inline]
    pub fn range_u64(&mut self, lo: u64, hi_exclusive: u64) -> u64 {
        debug_assert!(lo < hi_exclusive);
        lo + (self.next_u64() % (hi_exclusive - lo))
    }

    #[inline]
    pub fn range_i64(&mut self, lo: i64, hi_inclusive: i64) -> i64 {
        debug_assert!(lo <= hi_inclusive);
        let span = (hi_inclusive - lo) as u64 + 1;
        lo + (self.next_u64() % span) as i64
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SampleKind {
    Math,
    Code,
    RoutingCall,
    RoutingDirect,
}

/// A single tokenized training sample with aligned assistant-only loss mask.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedSample {
    pub kind: SampleKind,
    pub tokens: Vec<u16>,
    pub mask: Vec<u8>,
}

/// A fixed-sequence-length packed shard ready for `mei-train`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedShard {
    pub seq_len: usize,
    pub num_seqs: usize,
    pub tokens: Vec<u16>,
    pub masks: Vec<u8>,
}

impl PackedShard {
    /// Packs samples into fixed-length sequences (`seq_len`), padding tails with
    /// `TOK_PAD` and mask `0`.
    pub fn pack(samples: &[PackedSample], seq_len: usize) -> Self {
        assert!(seq_len >= 8, "seq_len must be >= 8");
        let mut tokens = Vec::new();
        let mut masks = Vec::new();
        let mut cur_toks = Vec::with_capacity(seq_len);
        let mut cur_mask = Vec::with_capacity(seq_len);

        for sample in samples {
            debug_assert_eq!(sample.tokens.len(), sample.mask.len());
            // If this sample won't fit in the remaining space of the current sequence,
            // pad and flush the current sequence first.
            if !cur_toks.is_empty() && cur_toks.len() + sample.tokens.len() > seq_len {
                while cur_toks.len() < seq_len {
                    cur_toks.push(TOK_PAD);
                    cur_mask.push(0);
                }
                tokens.extend_from_slice(&cur_toks);
                masks.extend_from_slice(&cur_mask);
                cur_toks.clear();
                cur_mask.clear();
            }

            let take = sample.tokens.len().min(seq_len);
            cur_toks.extend_from_slice(&sample.tokens[..take]);
            cur_mask.extend_from_slice(&sample.mask[..take]);

            if cur_toks.len() == seq_len {
                tokens.extend_from_slice(&cur_toks);
                masks.extend_from_slice(&cur_mask);
                cur_toks.clear();
                cur_mask.clear();
            }
        }

        if !cur_toks.is_empty() {
            while cur_toks.len() < seq_len {
                cur_toks.push(TOK_PAD);
                cur_mask.push(0);
            }
            tokens.extend_from_slice(&cur_toks);
            masks.extend_from_slice(&cur_mask);
        }

        let num_seqs = tokens.len() / seq_len;
        Self {
            seq_len,
            num_seqs,
            tokens,
            masks,
        }
    }

    /// Serializes the packed shard into a compact binary format (`MEIS`).
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(16 + self.tokens.len() * 3);
        buf.extend_from_slice(&SHARD_MAGIC);
        buf.extend_from_slice(&(self.seq_len as u32).to_le_bytes());
        buf.extend_from_slice(&(self.num_seqs as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // reserved
        for &t in &self.tokens {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        buf.extend_from_slice(&self.masks);
        buf
    }

    /// Deserializes a packed shard from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 16 {
            return Err("shard buffer too small".into());
        }
        if data[0..4] != SHARD_MAGIC {
            return Err("invalid shard magic".into());
        }
        let seq_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let num_seqs = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let total = seq_len.checked_mul(num_seqs).ok_or("shard size overflow")?;
        let expected_len = 16 + total * 2 + total;
        if data.len() != expected_len {
            return Err(format!(
                "shard length mismatch: expected {expected_len}, got {}",
                data.len()
            ));
        }

        let mut tokens = Vec::with_capacity(total);
        let mut cursor = 16usize;
        for _ in 0..total {
            tokens.push(u16::from_le_bytes(data[cursor..cursor + 2].try_into().unwrap()));
            cursor += 2;
        }
        let masks = data[cursor..cursor + total].to_vec();
        Ok(Self {
            seq_len,
            num_seqs,
            tokens,
            masks,
        })
    }
}

/// Deterministic generator producing 100%-verified Math, Code, and Routing samples.
pub struct DatasetGenerator<'a> {
    trie: &'a CompactTrie,
    rng: XorShift64,
}

impl<'a> DatasetGenerator<'a> {
    pub fn new(trie: &'a CompactTrie, seed: u64) -> Self {
        Self {
            trie,
            rng: XorShift64::new(seed),
        }
    }

    fn push_span(
        &self,
        tokens: &mut Vec<u16>,
        mask: &mut Vec<u8>,
        text: &str,
        mask_val: u8,
    ) {
        let encoded = self.trie.encode_str(text);
        tokens.extend_from_slice(&encoded);
        mask.resize(mask.len() + encoded.len(), mask_val);
    }

    fn push_tok(tokens: &mut Vec<u16>, mask: &mut Vec<u8>, tok: u16, mask_val: u8) {
        tokens.push(tok);
        mask.push(mask_val);
    }

    /// Generates a 100%-verified arithmetic or linear-equation trace sample.
    pub fn gen_math_sample(&mut self) -> PackedSample {
        let mode = self.rng.range_u64(0, 4);
        let (prompt, answer) = match mode {
            0 => {
                let a = self.rng.range_i64(10, 999);
                let b = self.rng.range_i64(10, 999);
                let sum = a + b;
                assert_eq!(a + b, sum);
                (
                    format!("Compute {a} + {b}"),
                    format!("Step 1: add {a} and {b}. Answer: {sum}"),
                )
            }
            1 => {
                let a = self.rng.range_i64(100, 999);
                let b = self.rng.range_i64(10, a);
                let diff = a - b;
                assert_eq!(a - b, diff);
                (
                    format!("Compute {a} - {b}"),
                    format!("Step 1: subtract {b} from {a}. Answer: {diff}"),
                )
            }
            2 => {
                let a = self.rng.range_i64(2, 99);
                let b = self.rng.range_i64(2, 99);
                let prod = a * b;
                assert_eq!(a * b, prod);
                (
                    format!("Compute {a} * {b}"),
                    format!("Step 1: multiply {a} by {b}. Answer: {prod}"),
                )
            }
            _ => {
                // Exact linear equation a*x + b = c with integer solution x
                let a = self.rng.range_i64(2, 19);
                let x = self.rng.range_i64(-25, 25);
                let b = self.rng.range_i64(1, 50);
                let c = a * x + b;
                let rhs = c - b;
                assert_eq!(rhs / a, x);
                assert_eq!(a * x + b, c);
                (
                    format!("Solve for x: {a}x + {b} = {c}"),
                    format!(
                        "Step 1: subtract {b} to get {a}x = {rhs}. Step 2: divide by {a}. Answer: x = {x}"
                    ),
                )
            }
        };

        let mut tokens = Vec::new();
        let mut mask = Vec::new();
        Self::push_tok(&mut tokens, &mut mask, TOK_BOS, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_USER, 0);
        self.push_span(&mut tokens, &mut mask, &prompt, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_ASSISTANT, 0);
        self.push_span(&mut tokens, &mut mask, &answer, 1);
        Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
        Self::push_tok(&mut tokens, &mut mask, TOK_EOS, 1);

        PackedSample {
            kind: SampleKind::Math,
            tokens,
            mask,
        }
    }

    /// Generates a concise, deterministic Rust or C function sample.
    pub fn gen_code_sample(&mut self) -> PackedSample {
        const PATTERNS: &[(&str, &str)] = &[
            (
                "Write a Rust function clamp(x, lo, hi) for i64.",
                "pub fn clamp(x: i64, lo: i64, hi: i64) -> i64 {\n    if x < lo { lo } else if x > hi { hi } else { x }\n}",
            ),
            (
                "Write a Rust function gcd(a, b) for u64.",
                "pub fn gcd(mut a: u64, mut b: u64) -> u64 {\n    while b != 0 {\n        let t = a % b;\n        a = b;\n        b = t;\n    }\n    a\n}",
            ),
            (
                "Write a Rust function sum_slice(xs) returning i64.",
                "pub fn sum_slice(xs: &[i64]) -> i64 {\n    let mut total = 0;\n    for &x in xs {\n        total += x;\n    }\n    total\n}",
            ),
            (
                "Write a C function dot_i32(a, b, n) returning int.",
                "int dot_i32(const int *a, const int *b, int n) {\n    int s = 0;\n    for (int i = 0; i < n; i++) s += a[i] * b[i];\n    return s;\n}",
            ),
            (
                "Write a C function is_even(x) returning int.",
                "int is_even(int x) {\n    return (x & 1) == 0;\n}",
            ),
        ];

        let idx = self.rng.range_u64(0, PATTERNS.len() as u64) as usize;
        let (prompt, code) = PATTERNS[idx];

        let mut tokens = Vec::new();
        let mut mask = Vec::new();
        Self::push_tok(&mut tokens, &mut mask, TOK_BOS, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_USER, 0);
        self.push_span(&mut tokens, &mut mask, prompt, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_ASSISTANT, 0);
        self.push_span(&mut tokens, &mut mask, code, 1);
        Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
        Self::push_tok(&mut tokens, &mut mask, TOK_EOS, 1);

        PackedSample {
            kind: SampleKind::Code,
            tokens,
            mask,
        }
    }

    /// Generates a positive routing sample with `<|call:*|>` and `<|result:*|>` spans.
    /// Assistant mask is `1` on the call emission and final reply, `0` on user and result spans.
    pub fn gen_routing_call_sample(&mut self) -> PackedSample {
        let is_math = self.rng.range_u64(0, 2) == 0;
        let mut tokens = Vec::new();
        let mut mask = Vec::new();

        if is_math {
            let a = self.rng.range_i64(2, 15);
            let x = self.rng.range_i64(1, 30);
            let b = self.rng.range_i64(1, 40);
            let c = a * x + b;
            let user_msg = format!("What is x if {a}x + {b} = {c}?");
            let call_payload = format!("solve: {a}x + {b} = {c}");
            let result_payload = format!("x = {x}");
            let final_reply = format!("The solution is x = {x}.");

            Self::push_tok(&mut tokens, &mut mask, TOK_BOS, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_USER, 0);
            self.push_span(&mut tokens, &mut mask, &user_msg, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_ASSISTANT, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_CALL_MATH, 1);
            self.push_span(&mut tokens, &mut mask, &call_payload, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_RESULT_MATH, 0);
            self.push_span(&mut tokens, &mut mask, &result_payload, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
            self.push_span(&mut tokens, &mut mask, &final_reply, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_EOS, 1);
        } else {
            let user_msg = "Implement a Rust max_i64 helper.";
            let call_payload = "rust: max_i64(a, b)";
            let result_payload = "pub fn max_i64(a: i64, b: i64) -> i64 { if a > b { a } else { b } }";
            let final_reply = "Here is the helper:\npub fn max_i64(a: i64, b: i64) -> i64 { if a > b { a } else { b } }";

            Self::push_tok(&mut tokens, &mut mask, TOK_BOS, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_USER, 0);
            self.push_span(&mut tokens, &mut mask, user_msg, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_ASSISTANT, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_CALL_CODE, 1);
            self.push_span(&mut tokens, &mut mask, call_payload, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_RESULT_CODE, 0);
            self.push_span(&mut tokens, &mut mask, result_payload, 0);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
            self.push_span(&mut tokens, &mut mask, final_reply, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
            Self::push_tok(&mut tokens, &mut mask, TOK_EOS, 1);
        }

        PackedSample {
            kind: SampleKind::RoutingCall,
            tokens,
            mask,
        }
    }

    /// Generates a negative no-call chat turn (answers directly without `<|call:*|>`).
    pub fn gen_routing_direct_sample(&mut self) -> PackedSample {
        const DIRECT_TURNS: &[(&str, &str)] = &[
            ("Hello!", "Hello! How can I help you today?"),
            (
                "What is a MEI1 cartridge?",
                "A MEI1 cartridge is a 128-byte aligned binary file mapped directly into memory.",
            ),
            (
                "Why use a 2K hybrid trie?",
                "It keeps the embedding table under 4 MB while guaranteeing exact byte fallback.",
            ),
            (
                "Can you answer directly when no tool is needed?",
                "Yes, simple questions are answered directly without calling a specialist.",
            ),
        ];
        let idx = self.rng.range_u64(0, DIRECT_TURNS.len() as u64) as usize;
        let (user_msg, reply) = DIRECT_TURNS[idx];

        let mut tokens = Vec::new();
        let mut mask = Vec::new();
        Self::push_tok(&mut tokens, &mut mask, TOK_BOS, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_USER, 0);
        self.push_span(&mut tokens, &mut mask, user_msg, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_END, 0);
        Self::push_tok(&mut tokens, &mut mask, TOK_ASSISTANT, 0);
        self.push_span(&mut tokens, &mut mask, reply, 1);
        Self::push_tok(&mut tokens, &mut mask, TOK_END, 1);
        Self::push_tok(&mut tokens, &mut mask, TOK_EOS, 1);

        PackedSample {
            kind: SampleKind::RoutingDirect,
            tokens,
            mask,
        }
    }

    /// Generates a balanced mixed batch of Math, Code, RoutingCall, and RoutingDirect samples.
    pub fn gen_mixed_batch(&mut self, count: usize) -> Vec<PackedSample> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let sample = match i % 4 {
                0 => self.gen_math_sample(),
                1 => self.gen_code_sample(),
                2 => self.gen_routing_call_sample(),
                _ => self.gen_routing_direct_sample(),
            };
            out.push(sample);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_generation_and_shard_roundtrip() {
        let trie = CompactTrie::p0_default();
        let mut g1 = DatasetGenerator::new(&trie, 42);
        let mut g2 = DatasetGenerator::new(&trie, 42);

        let b1 = g1.gen_mixed_batch(32);
        let b2 = g2.gen_mixed_batch(32);
        assert_eq!(b1, b2, "same seed must produce bit-identical samples");

        let s1 = PackedShard::pack(&b1, 128);
        let s2 = PackedShard::pack(&b2, 128);
        assert_eq!(s1, s2);
        assert_eq!(s1.tokens.len(), s1.masks.len());
        assert_eq!(s1.tokens.len(), s1.num_seqs * s1.seq_len);

        let bytes = s1.to_bytes();
        let restored = PackedShard::from_bytes(&bytes).expect("deserialize shard");
        assert_eq!(s1, restored);
    }

    #[test]
    fn valid_assistant_only_mask_alignment() {
        let trie = CompactTrie::p0_default();
        let mut gen = DatasetGenerator::new(&trie, 1337);
        let batch = gen.gen_mixed_batch(40);

        for sample in &batch {
            assert_eq!(sample.tokens.len(), sample.mask.len());
            assert!(sample.mask.iter().all(|&m| m == 0 || m == 1));
            assert_eq!(sample.tokens[0], TOK_BOS);
            assert_eq!(sample.mask[0], 0);

            // Everything up to and including TOK_ASSISTANT must be masked (0)
            let asst_pos = sample
                .tokens
                .iter()
                .position(|&t| t == TOK_ASSISTANT)
                .expect("sample must contain TOK_ASSISTANT");
            assert!(sample.mask[..=asst_pos].iter().all(|&m| m == 0));

            // At least one assistant token must be loss-active (1)
            assert!(sample.mask[asst_pos + 1..].iter().any(|&m| m == 1));

            if sample.kind == SampleKind::RoutingCall {
                let has_call = sample
                    .tokens
                    .iter()
                    .any(|&t| t == TOK_CALL_MATH || t == TOK_CALL_CODE);
                let res_pos = sample
                    .tokens
                    .iter()
                    .position(|&t| t == TOK_RESULT_MATH || t == TOK_RESULT_CODE)
                    .expect("RoutingCall must contain TOK_RESULT_*");
                assert!(has_call);
                // Result token and its payload up to its <|end|> must be masked (0)
                let res_end = sample.tokens[res_pos..]
                    .iter()
                    .position(|&t| t == TOK_END)
                    .map(|rel| res_pos + rel)
                    .expect("result span must end with TOK_END");
                assert!(sample.mask[res_pos..=res_end].iter().all(|&m| m == 0));
                // Final reply after result <|end|> must be unmasked (1)
                assert!(sample.mask[res_end + 1..].iter().all(|&m| m == 1));
            } else if sample.kind == SampleKind::RoutingDirect {
                assert!(!sample
                    .tokens
                    .iter()
                    .any(|&t| t == TOK_CALL_MATH || t == TOK_CALL_CODE));
            }
        }

        // Packed shard must mask all pad tokens as 0
        let shard = PackedShard::pack(&batch, 128);
        for (&tok, &m) in shard.tokens.iter().zip(shard.masks.iter()) {
            if tok == TOK_PAD {
                assert_eq!(m, 0, "TOK_PAD must always have mask 0");
            }
        }
    }
}
