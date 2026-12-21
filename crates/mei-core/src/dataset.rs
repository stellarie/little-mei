//! Programmatic 100%-verified dataset & packed shard generator for `little-mei`.
//!
//! Generates deterministic **Math** (exact arithmetic & linear algebra traces),
//! **Code** (concise Rust/C function patterns), and **Routing** (positive specialist
//! calls + negative no-call chat turns), packed into `u16` token IDs with `u8`
//! assistant-only loss masks (`1` = loss-active assistant tokens, `0` = masked).

use crate::trie::{
    CompactTrie, TOK_ASSISTANT, TOK_BOS, TOK_CALL_ARCH, TOK_CALL_CODE, TOK_CALL_MATH, TOK_END,
    TOK_EOS, TOK_PAD, TOK_RESULT_ARCH, TOK_RESULT_CODE, TOK_RESULT_MATH, TOK_USER,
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
    ChatMultiTurn,
}

/// Specialist target for `<|call:*|>` / `<|result:*|>` spans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CallTarget {
    Math,
    Code,
    Arch,
}

impl CallTarget {
    #[inline]
    pub fn call_token(self) -> u16 {
        match self {
            CallTarget::Math => TOK_CALL_MATH,
            CallTarget::Code => TOK_CALL_CODE,
            CallTarget::Arch => TOK_CALL_ARCH,
        }
    }

    #[inline]
    pub fn result_token(self) -> u16 {
        match self {
            CallTarget::Math => TOK_RESULT_MATH,
            CallTarget::Code => TOK_RESULT_CODE,
            CallTarget::Arch => TOK_RESULT_ARCH,
        }
    }
}

/// A single turn in a multi-turn chat dialogue, with optional specialist call/result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatTurn {
    pub user: String,
    pub assistant: String,
    pub call: Option<(CallTarget, String, String)>,
}

/// Encodes a multi-turn chat dialogue into a `PackedSample` with strict assistant-only loss masking.
///
/// Mask rules:
/// - `TOK_BOS`, `TOK_USER`, user text, `TOK_END` (user), `TOK_ASSISTANT`: mask `0`
/// - Optional `TOK_CALL_*`, call payload, `TOK_END` (call): mask `1`
/// - Optional `TOK_RESULT_*`, result payload, `TOK_END` (result): mask `0`
/// - Assistant text, `TOK_END` (assistant), final `TOK_EOS`: mask `1`
pub fn encode_dialogue(trie: &CompactTrie, turns: &[ChatTurn], kind: SampleKind) -> PackedSample {
    let mut tokens = Vec::new();
    let mut mask = Vec::new();

    tokens.push(TOK_BOS);
    mask.push(0);

    for turn in turns {
        tokens.push(TOK_USER);
        mask.push(0);
        let u_enc = trie.encode_str(&turn.user);
        tokens.extend_from_slice(&u_enc);
        mask.resize(mask.len() + u_enc.len(), 0);
        tokens.push(TOK_END);
        mask.push(0);

        tokens.push(TOK_ASSISTANT);
        mask.push(0);

        if let Some((target, call_payload, result_payload)) = &turn.call {
            tokens.push(target.call_token());
            mask.push(1);
            let c_enc = trie.encode_str(call_payload);
            tokens.extend_from_slice(&c_enc);
            mask.resize(mask.len() + c_enc.len(), 1);
            tokens.push(TOK_END);
            mask.push(1);

            tokens.push(target.result_token());
            mask.push(0);
            let r_enc = trie.encode_str(result_payload);
            tokens.extend_from_slice(&r_enc);
            mask.resize(mask.len() + r_enc.len(), 0);
            tokens.push(TOK_END);
            mask.push(0);
        }

        let a_enc = trie.encode_str(&turn.assistant);
        tokens.extend_from_slice(&a_enc);
        mask.resize(mask.len() + a_enc.len(), 1);
        tokens.push(TOK_END);
        mask.push(1);
    }

    tokens.push(TOK_EOS);
    mask.push(1);

    PackedSample { kind, tokens, mask }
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

    /// Generates a diverse multi-turn chat, reasoning, concept-explanation, or routing dialogue.
    pub fn gen_multiturn_chat_sample(&mut self) -> PackedSample {
        let cat = self.rng.range_u64(0, 5);
        let turns = match cat {
            0 => self.build_memory_recall_dialogue(),
            1 => self.build_reasoning_dialogue(),
            2 => self.build_concept_dialogue(),
            3 => self.build_multiturn_routing_call_dialogue(),
            _ => self.build_multiturn_direct_dialogue(),
        };
        encode_dialogue(self.trie, &turns, SampleKind::ChatMultiTurn)
    }

    /// Generates a balanced corpus for `100M` `chat.mei` training (multi-turn chat,
    /// step-by-step reasoning, concept explanations, and positive/negative routing).
    pub fn gen_chat_100m_corpus(&mut self, count: usize) -> Vec<PackedSample> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let sample = if i % 6 == 5 {
                self.gen_routing_call_sample()
            } else {
                self.gen_multiturn_chat_sample()
            };
            out.push(sample);
        }
        out
    }

    fn pick<'b, T>(&mut self, items: &'b [T]) -> &'b T {
        let idx = self.rng.range_u64(0, items.len() as u64) as usize;
        &items[idx]
    }

    fn build_memory_recall_dialogue(&mut self) -> Vec<ChatTurn> {
        const NAMES: &[&str] = &["Stella", "Mari", "Chloe", "Sherry", "Yuu", "Momo", "Kenji", "Aoi", "Rin", "Sora"];
        const LANGS: &[&str] = &["Rust", "C", "GLSL", "Python", "Zig", "C++"];
        const PROJECTS: &[&str] = &[
            "a 100 MB AI engine",
            "a Vulkan compute kernel",
            "a chess engine",
            "a compact OCR pipeline",
            "a ternary neural network",
            "a zero-copy tensor loader",
        ];
        const GPUS: &[&str] = &["RX 6600", "RTX 3060", "Arc A750", "M2 Mac", "integrated GPU"];

        let name = *self.pick(NAMES);
        let lang = *self.pick(LANGS);
        let proj = *self.pick(PROJECTS);
        let gpu = *self.pick(GPUS);
        let budget_mb = self.rng.range_i64(64, 512);

        vec![
            ChatTurn {
                user: format!("Hi! I'm {name}, and I'm building {proj} in {lang} targeting an {gpu}."),
                assistant: format!(
                    "Hi {name}! Building {proj} in {lang} for an {gpu} sounds awesome. How can I help?"
                ),
                call: None,
            },
            ChatTurn {
                user: format!("My strict RAM budget is {budget_mb} MB. Can you remember that?"),
                assistant: format!(
                    "Got it, {name}—I will keep your {budget_mb} MB RAM budget in mind."
                ),
                call: None,
            },
            ChatTurn {
                user: "Quick check: what is my name, language, and RAM budget?".into(),
                assistant: format!(
                    "Your name is {name}, you are using {lang}, and your RAM budget is {budget_mb} MB."
                ),
                call: None,
            },
        ]
    }

    fn build_reasoning_dialogue(&mut self) -> Vec<ChatTurn> {
        let mode = self.rng.range_u64(0, 3);
        match mode {
            0 => {
                // Transitive ordering + follow-up
                const TRIPLES: &[(&str, &str, &str)] = &[
                    ("Alice", "Bob", "Cara"),
                    ("Nova", "Pixel", "Spark"),
                    ("Alpha", "Beta", "Gamma"),
                    ("Red", "Blue", "Green"),
                ];
                let &(a, b, c) = self.pick(TRIPLES);
                vec![
                    ChatTurn {
                        user: format!("{a} is faster than {b}, and {b} is faster than {c}. Who is the fastest?"),
                        assistant: format!(
                            "Step 1: {a} > {b}. Step 2: {b} > {c}. By transitivity, {a} > {b} > {c}, so {a} is the fastest."
                        ),
                        call: None,
                    },
                    ChatTurn {
                        user: format!("And who is the slowest among {a}, {b}, and {c}?"),
                        assistant: format!(
                            "Since {a} > {b} > {c}, {c} is the slowest."
                        ),
                        call: None,
                    },
                ]
            }
            1 => {
                // Memory / bandwidth reasoning + follow-up
                let params_m = self.rng.range_i64(20, 200);
                let bits = if self.rng.range_u64(0, 2) == 0 { 2 } else { 4 };
                let bytes_mb = (params_m * bits) / 8;
                let doubled_mb = bytes_mb * 2;
                vec![
                    ChatTurn {
                        user: format!(
                            "Roughly how many MB do {params_m}M weights take at {bits} bits per weight?"
                        ),
                        assistant: format!(
                            "Step 1: {bits} bits is {bits}/8 bytes per weight. Step 2: {params_m}M * {bits} / 8 = {bytes_mb} MB."
                        ),
                        call: None,
                    },
                    ChatTurn {
                        user: "What if we double the parameter count at the same bit-width?".into(),
                        assistant: format!(
                            "Doubling the parameters doubles the weight footprint to {doubled_mb} MB."
                        ),
                        call: None,
                    },
                ]
            }
            _ => {
                // Schedule / elapsed time reasoning + follow-up
                let start_h = self.rng.range_i64(8, 16);
                let dur_h = self.rng.range_i64(2, 5);
                let end_h = start_h + dur_h;
                let extra_h = self.rng.range_i64(1, 3);
                let final_h = end_h + extra_h;
                vec![
                    ChatTurn {
                        user: format!(
                            "A training run starts at {start_h}:00 and takes {dur_h} hours. When does it finish?"
                        ),
                        assistant: format!(
                            "Step 1: add {dur_h} hours to {start_h}:00. It finishes at {end_h}:00."
                        ),
                        call: None,
                    },
                    ChatTurn {
                        user: format!("If evaluation adds {extra_h} more hours, when is everything done?"),
                        assistant: format!(
                            "Adding {extra_h} hours to {end_h}:00 gives {final_h}:00."
                        ),
                        call: None,
                    },
                ]
            }
        }
    }

    fn build_concept_dialogue(&mut self) -> Vec<ChatTurn> {
        const CONCEPTS: &[(&str, &str, &str, &str)] = &[
            (
                "Explain KV caching in one short paragraph.",
                "A KV cache stores past key and value tensors during autoregressive decoding so the model only computes attention for the new token instead of reprocessing the whole prompt.",
                "What is the main trade-off of a KV cache?",
                "It trades extra memory (VRAM or RAM) for much faster token generation.",
            ),
            (
                "What is ternary weight quantization?",
                "Ternary quantization restricts weights to three values (-1, 0, +1) with a block scale, replacing expensive floating-point multiplies with lightweight additions and bit operations.",
                "Why is it good for small local GPUs?",
                "It shrinks weight size by ~16x compared to FP32 and cuts memory bandwidth traffic dramatically.",
            ),
            (
                "What does RoPE do in a Transformer?",
                "Rotary Position Embeddings (RoPE) rotate query and key vectors by position-dependent angles so attention dot products naturally encode relative token distances.",
                "Does RoPE add learnable parameters?",
                "No, RoPE uses deterministic sine and cosine rotations with zero extra learnable weights.",
            ),
            (
                "Why use memory-mapped files (mmap) for model weights?",
                "Memory mapping lets the OS map a weight file directly into virtual address space, enabling fast startup and zero-copy reads without duplicating the file in RAM.",
                "What alignment helps mmap SIMD loads?",
                "Aligning tensors to 64 or 128 bytes ensures clean cache-line and vector loads.",
            ),
            (
                "Explain the difference between latency and throughput.",
                "Latency is the time to finish one request (like milliseconds per token), while throughput is the total work completed per second across one or many requests.",
                "How does batching affect them?",
                "Larger batches usually increase throughput while slightly increasing per-request latency.",
            ),
            (
                "What is assistant-only loss masking in chat fine-tuning?",
                "Assistant-only loss masking sets the loss weight to 0 on user prompts and tool results, and to 1 only on assistant output tokens.",
                "Why not compute loss on user prompts?",
                "Masking user turns prevents the model from wasting capacity memorizing prompts instead of learning good replies.",
            ),
        ];

        let &(q1, a1, q2, a2) = self.pick(CONCEPTS);
        vec![
            ChatTurn {
                user: q1.into(),
                assistant: a1.into(),
                call: None,
            },
            ChatTurn {
                user: q2.into(),
                assistant: a2.into(),
                call: None,
            },
        ]
    }

    fn build_multiturn_routing_call_dialogue(&mut self) -> Vec<ChatTurn> {
        let target_idx = self.rng.range_u64(0, 3);
        match target_idx {
            0 => {
                // Math specialist routing in turn 2
                let a = self.rng.range_i64(3, 19);
                let x = self.rng.range_i64(2, 35);
                let b = self.rng.range_i64(1, 50);
                let c = a * x + b;
                vec![
                    ChatTurn {
                        user: "Hi! I have a quick algebra problem for you.".into(),
                        assistant: "Sure! Send the equation over and I will solve it.".into(),
                        call: None,
                    },
                    ChatTurn {
                        user: format!("Solve {a}x + {b} = {c} for x."),
                        assistant: format!("The exact solution is x = {x}."),
                        call: Some((
                            CallTarget::Math,
                            format!("solve: {a}x + {b} = {c}"),
                            format!("x = {x}"),
                        )),
                    },
                ]
            }
            1 => {
                // Code specialist routing in turn 2
                const CODE_TASKS: &[(&str, &str, &str, &str)] = &[
                    (
                        "Write a Rust function min_i64(a, b).",
                        "rust: min_i64(a, b)",
                        "pub fn min_i64(a: i64, b: i64) -> i64 { if a < b { a } else { b } }",
                        "Here is `min_i64` in Rust:\npub fn min_i64(a: i64, b: i64) -> i64 { if a < b { a } else { b } }",
                    ),
                    (
                        "Write a C function square_i32(x).",
                        "c: square_i32(x)",
                        "int square_i32(int x) { return x * x; }",
                        "Here is `square_i32` in C:\nint square_i32(int x) { return x * x; }",
                    ),
                    (
                        "Write a Rust function abs_i64(x).",
                        "rust: abs_i64(x)",
                        "pub fn abs_i64(x: i64) -> i64 { if x < 0 { -x } else { x } }",
                        "Here is `abs_i64` in Rust:\npub fn abs_i64(x: i64) -> i64 { if x < 0 { -x } else { x } }",
                    ),
                ];
                let &(u2, payload, res, reply) = self.pick(CODE_TASKS);
                vec![
                    ChatTurn {
                        user: "Hey, can you help me write a small helper function?".into(),
                        assistant: "Of course! Tell me the language and function signature.".into(),
                        call: None,
                    },
                    ChatTurn {
                        user: u2.into(),
                        assistant: reply.into(),
                        call: Some((CallTarget::Code, payload.into(), res.into())),
                    },
                ]
            }
            _ => {
                // Arch specialist routing in turn 2
                const ARCH_TASKS: &[(&str, &str, &str, &str)] = &[
                    (
                        "Design the memory layout for a 100M ternary model cartridge.",
                        "arch: 100M ternary cartridge layout",
                        "128B-aligned MEI1 header + 2K trie + packed 2-bit block weights (~25 MB)",
                        "Use a 128-byte aligned MEI1 header, a 2K compact trie table, and packed 2-bit ternary weight blocks (~25 MB total).",
                    ),
                    (
                        "How should we split chat, math, and code specialists in little-mei?",
                        "arch: little-mei specialist routing topology",
                        "Always-resident chat.mei router + on-demand mmap math.mei / code.mei / arch.mei cartridges",
                        "Keep `chat.mei` resident as the conversational router and mmap `math.mei`, `code.mei`, or `arch.mei` on demand when a call token fires.",
                    ),
                    (
                        "Plan a zero-copy Vulkan compute pipeline for batched PQ2_0 GEMM.",
                        "arch: Vulkan batched PQ2_0 GEMM pipeline",
                        "Pre-uploaded device-local PQ2_0 weights + shared-memory tile unpack + single command buffer submission",
                        "Keep PQ2_0 weights device-local, unpack 2-bit tiles in shared memory, and submit the full forward pass in one command buffer.",
                    ),
                ];
                let &(u2, payload, res, reply) = self.pick(ARCH_TASKS);
                vec![
                    ChatTurn {
                        user: "I need help planning a systems architecture.".into(),
                        assistant: "Sure—tell me the system and constraints, and I will route it to the architecture specialist.".into(),
                        call: None,
                    },
                    ChatTurn {
                        user: u2.into(),
                        assistant: reply.into(),
                        call: Some((CallTarget::Arch, payload.into(), res.into())),
                    },
                ]
            }
        }
    }

    fn build_multiturn_direct_dialogue(&mut self) -> Vec<ChatTurn> {
        const DIRECT_DIALOGUES: &[(&str, &str, &str, &str)] = &[
            (
                "Hello! Who are you?",
                "Hello! I am a compact local assistant designed for clear chat, reasoning, and smart specialist routing.",
                "Do you call a specialist for every message?",
                "No—I answer greetings, explanations, and everyday questions directly, and only call a specialist when needed.",
            ),
            (
                "What does 'architecture' mean in software engineering?",
                "Software architecture is the high-level structure of a system: its major components, boundaries, data flow, and key trade-offs.",
                "Thanks, that makes sense!",
                "Glad it helped! Let me know if you want to design a specific system.",
            ),
            (
                "Why is Rust popular for systems programming?",
                "Rust gives C-like speed and direct memory control while preventing data races and use-after-free bugs at compile time.",
                "Is it good for small AI runtimes?",
                "Yes—Rust pairs well with Vulkan and SIMD for tiny, dependency-light inference engines.",
            ),
            (
                "Can you greet me in one short sentence?",
                "Hello! Ready to build something fast and clean today.",
                "Awesome, let's get started.",
                "Sounds good—what are we working on first?",
            ),
        ];
        let &(u1, a1, u2, a2) = self.pick(DIRECT_DIALOGUES);
        vec![
            ChatTurn {
                user: u1.into(),
                assistant: a1.into(),
                call: None,
            },
            ChatTurn {
                user: u2.into(),
                assistant: a2.into(),
                call: None,
            },
        ]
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

    #[test]
    fn multiturn_chat_corpus_masking_and_arch_routing() {
        let trie = CompactTrie::p0_default();
        let mut gen = DatasetGenerator::new(&trie, 2026);
        let corpus = gen.gen_chat_100m_corpus(60);

        let mut saw_arch_call = false;
        let mut saw_multiturn = false;
        for sample in &corpus {
            assert_eq!(sample.tokens.len(), sample.mask.len());
            assert_eq!(sample.tokens[0], TOK_BOS);
            assert_eq!(sample.mask[0], 0);
            assert_eq!(*sample.tokens.last().unwrap(), TOK_EOS);
            assert_eq!(*sample.mask.last().unwrap(), 1);

            let user_turns = sample.tokens.iter().filter(|&&t| t == TOK_USER).count();
            if user_turns >= 2 {
                saw_multiturn = true;
            }
            if sample.tokens.contains(&TOK_CALL_ARCH) && sample.tokens.contains(&TOK_RESULT_ARCH) {
                saw_arch_call = true;
            }
            // Every TOK_USER and TOK_ASSISTANT control token must be masked (0)
            for (&tok, &m) in sample.tokens.iter().zip(sample.mask.iter()) {
                if tok == TOK_USER || tok == TOK_ASSISTANT || tok == TOK_RESULT_MATH || tok == TOK_RESULT_CODE || tok == TOK_RESULT_ARCH {
                    assert_eq!(m, 0);
                }
                if tok == TOK_CALL_MATH || tok == TOK_CALL_CODE || tok == TOK_CALL_ARCH {
                    assert_eq!(m, 1);
                }
            }
        }
        assert!(saw_multiturn, "corpus must contain multi-turn dialogues");
        assert!(saw_arch_call, "corpus must contain <|call:arch|> routing samples");

        let shard = PackedShard::pack(&corpus, 256);
        let bytes = shard.to_bytes();
        let restored = PackedShard::from_bytes(&bytes).expect("roundtrip");
        assert_eq!(shard, restored);
    }
}
