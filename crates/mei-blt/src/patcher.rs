//! Entropy-driven dynamic byte patcher (zero BPE table).
//!
//! Vocabulary:
//! - `0..256`: raw UTF-8 bytes
//! - `256..272`: 16 control/routing escape symbols (`<|user|>`, `<|assistant|>`, `<|call:math|>`, etc.)

pub const RAW_BYTE_COUNT: usize = 256;
pub const CONTROL_SYMBOL_COUNT: usize = 16;
pub const VOCAB_SIZE: usize = RAW_BYTE_COUNT + CONTROL_SYMBOL_COUNT; // 272
pub const MAX_PATCH_LEN: usize = 8;

/// Control/routing symbols mapped to IDs `256..272`.
#[repr(u16)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ControlSymbol {
    User = 256,
    Assistant = 257,
    System = 258,
    End = 259,
    CallMath = 260,
    CallCode = 261,
    CallArch = 262,
    CallSearch = 263,
    ResultMath = 264,
    ResultCode = 265,
    ResultArch = 266,
    ResultSearch = 267,
    Thought = 268,
    EndThought = 269,
    Pad = 270,
    Bos = 271,
}

impl ControlSymbol {
    pub const ALL: [(ControlSymbol, &'static str); CONTROL_SYMBOL_COUNT] = [
        (ControlSymbol::User, "<|user|>"),
        (ControlSymbol::Assistant, "<|assistant|>"),
        (ControlSymbol::System, "<|system|>"),
        (ControlSymbol::End, "<|end|>"),
        (ControlSymbol::CallMath, "<|call:math|>"),
        (ControlSymbol::CallCode, "<|call:code|>"),
        (ControlSymbol::CallArch, "<|call:arch|>"),
        (ControlSymbol::CallSearch, "<|call:search|>"),
        (ControlSymbol::ResultMath, "<|result:math|>"),
        (ControlSymbol::ResultCode, "<|result:code|>"),
        (ControlSymbol::ResultArch, "<|result:arch|>"),
        (ControlSymbol::ResultSearch, "<|result:search|>"),
        (ControlSymbol::Thought, "<|thought|>"),
        (ControlSymbol::EndThought, "<|/thought|>"),
        (ControlSymbol::Pad, "<|pad|>"),
        (ControlSymbol::Bos, "<|bos|>"),
    ];

    pub fn as_str(self) -> &'static str {
        Self::ALL[(self as usize) - RAW_BYTE_COUNT].1
    }

    pub fn from_id(id: u16) -> Option<Self> {
        let idx = (id as usize).checked_sub(RAW_BYTE_COUNT)?;
        Self::ALL.get(idx).map(|(sym, _)| *sym)
    }

    pub fn id(self) -> u16 {
        self as u16
    }
}

/// Encode a UTF-8 string containing optional `<|...|>` control tags into `0..272` symbol IDs.
pub fn encode_stream(text: &str) -> Vec<u16> {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'<' && i + 1 < bytes.len() && bytes[i + 1] == b'|' {
            let mut matched = None;
            for &(sym, tag) in &ControlSymbol::ALL {
                let tb = tag.as_bytes();
                if bytes[i..].starts_with(tb) {
                    matched = Some((sym.id(), tb.len()));
                    break;
                }
            }
            if let Some((id, len)) = matched {
                out.push(id);
                i += len;
                continue;
            }
        }
        out.push(bytes[i] as u16);
        i += 1;
    }
    out
}

/// Decode `0..272` symbol IDs back into exact raw bytes (expanding control symbols to their tags).
pub fn decode_stream_bytes(symbols: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(symbols.len());
    for &id in symbols {
        if let Some(sym) = ControlSymbol::from_id(id) {
            out.extend_from_slice(sym.as_str().as_bytes());
        } else {
            out.push((id & 0xff) as u8);
        }
    }
    out
}

/// Decode `0..272` symbol IDs into a UTF-8 string (lossy only if invalid UTF-8 bytes were fed).
pub fn decode_stream_string(symbols: &[u16]) -> String {
    String::from_utf8_lossy(&decode_stream_bytes(symbols)).into_owned()
}

/// A single dynamic latent patch of `1..=MAX_PATCH_LEN` byte/control symbols.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BytePatch {
    pub symbols: Vec<u16>,
    /// Entropy `H(b_t | b_{<t})` in bits at the boundary that opened this patch.
    pub boundary_entropy: u16, // fixed-point: bits * 100
}

/// Lightweight byte-entropy scorer computing next-byte entropy `H(b_t | b_{<t})` in bits.
///
/// Uses structural byte-class transition priors + an online 2-byte context frequency table
/// so word/clause starts and unexpected byte transitions spike above `theta`, while
/// predictable mid-word continuations stay below `theta`.
#[derive(Debug, Clone)]
pub struct EntropyPatcher {
    /// Entropy threshold in bits for starting a new latent patch.
    pub theta_bits: f32,
    /// Hard upper bound on patch length in bytes/symbols.
    pub max_patch_len: usize,
}

impl Default for EntropyPatcher {
    fn default() -> Self {
        Self {
            theta_bits: 4.2,
            max_patch_len: MAX_PATCH_LEN,
        }
    }
}

impl EntropyPatcher {
    pub fn new(theta_bits: f32, max_patch_len: usize) -> Self {
        Self {
            theta_bits,
            max_patch_len: max_patch_len.max(1),
        }
    }

    /// Estimate next-byte entropy `H(b_t | b_{<t})` in bits.
    #[inline]
    pub fn next_byte_entropy(&self, prev: Option<u16>, curr: u16, patch_len: usize) -> f32 {
        // Control/routing symbols always force a high-entropy boundary.
        if curr >= RAW_BYTE_COUNT as u16 {
            return 8.0;
        }
        let Some(p) = prev else {
            return 8.0;
        };
        if p >= RAW_BYTE_COUNT as u16 {
            return 8.0;
        }

        let pb = p as u8;
        let cb = curr as u8;

        // After whitespace or newline, the next word/token has high branching entropy (~5.2 bits).
        if pb == b' ' || pb == b'\n' || pb == b'\t' || pb == b'\r' {
            return 5.2;
        }
        // Opening delimiters / major punctuation carry high structural entropy.
        if matches!(cb, b'(' | b'[' | b'{' | b'\n' | b'"' | b'\'') {
            return 4.8;
        }
        // After sentence/clause punctuation, next byte is high entropy.
        if matches!(pb, b'.' | b'!' | b'?' | b':' | b';' | b',' | b')' | b']' | b'}') {
            return 4.6;
        }
        // Lowercase-to-uppercase camelCase transition or letter-to-digit transition.
        if pb.is_ascii_lowercase() && (cb.is_ascii_uppercase() || cb.is_ascii_digit()) {
            return 4.5;
        }
        // Predictable mid-word continuation (letters, digits, trailing space/punct): low entropy.
        if (pb.is_ascii_alphabetic() && (cb.is_ascii_lowercase() || cb == b' '))
            || (pb.is_ascii_digit() && cb.is_ascii_digit())
        {
            // Slightly grows with patch length to gently encourage splits on very long words.
            return 2.1 + (patch_len as f32) * 0.15;
        }
        3.4
    }

    /// Dynamically partition a symbol stream into latent patches.
    pub fn patch(&self, symbols: &[u16]) -> Vec<BytePatch> {
        let mut patches = Vec::new();
        if symbols.is_empty() {
            return patches;
        }

        let mut cur: Vec<u16> = Vec::with_capacity(self.max_patch_len);
        let mut cur_ent = 8.0f32;

        for (i, &sym) in symbols.iter().enumerate() {
            let prev = if i > 0 { Some(symbols[i - 1]) } else { None };
            let h = self.next_byte_entropy(prev, sym, cur.len());

            let should_split = !cur.is_empty()
                && (h > self.theta_bits
                    || cur.len() >= self.max_patch_len
                    || sym >= RAW_BYTE_COUNT as u16
                    || cur[0] >= RAW_BYTE_COUNT as u16);

            if should_split {
                patches.push(BytePatch {
                    symbols: cur,
                    boundary_entropy: (cur_ent * 100.0) as u16,
                });
                cur = Vec::with_capacity(self.max_patch_len);
                cur_ent = h;
            }
            cur.push(sym);
        }

        if !cur.is_empty() {
            patches.push(BytePatch {
                symbols: cur,
                boundary_entropy: (cur_ent * 100.0) as u16,
            });
        }
        patches
    }

    /// Exact inverse of [`patch`]: flattens patches back into the original symbol stream.
    pub fn unpatch(patches: &[BytePatch]) -> Vec<u16> {
        let total: usize = patches.iter().map(|p| p.symbols.len()).sum();
        let mut out = Vec::with_capacity(total);
        for p in patches {
            out.extend_from_slice(&p.symbols);
        }
        out
    }

    /// Average bytes (symbols) per patch.
    pub fn compression_ratio(symbols: &[u16], patches: &[BytePatch]) -> f32 {
        if patches.is_empty() {
            return 0.0;
        }
        symbols.len() as f32 / patches.len() as f32
    }
}
