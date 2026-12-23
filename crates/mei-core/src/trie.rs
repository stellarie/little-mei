//! P0 Compact 2,048-token deterministic longest-match hybrid trie tokenizer.
//!
//! Slot layout:
//! - `0..256`: raw single bytes (`0x00`..=`0xFF`) — 100% lossless byte fallback, zero `<unk>`.
//! - `256..288`: control & routing tokens (`<|pad|>`, `<|bos|>`, `<|eos|>`, `<|user|>`,
//!   `<|assistant|>`, `<|end|>`, `<|call:*|>`, `<|result:*|>`, `<|error:*|>`, `<|mem|>`, etc.).
//! - `288..2048`: curated code, math, indentation, operator, and chat fragments with
//!   strict **numeric boundary isolation** (ASCII digits `0`–`9` never appear in any
//!   multi-byte token).

use std::collections::HashSet;

pub const VOCAB_SIZE: usize = 2048;
pub const MAX_SERIALIZED_BYTES: usize = 512 * 1024; // 512 KiB

pub const TOK_PAD: u16 = 256;
pub const TOK_BOS: u16 = 257;
pub const TOK_EOS: u16 = 258;
pub const TOK_USER: u16 = 259;
pub const TOK_ASSISTANT: u16 = 260;
pub const TOK_END: u16 = 261;
pub const TOK_CALL_MATH: u16 = 262;
pub const TOK_CALL_CODE: u16 = 263;
pub const TOK_CALL_ARCH: u16 = 264;
pub const TOK_RESULT_MATH: u16 = 265;
pub const TOK_RESULT_CODE: u16 = 266;
pub const TOK_RESULT_ARCH: u16 = 267;
pub const TOK_ERROR_MATH: u16 = 268;
pub const TOK_ERROR_CODE: u16 = 269;
pub const TOK_ERROR_ARCH: u16 = 270;
pub const TOK_MEM: u16 = 271;
pub const TOK_SYS: u16 = 272;
pub const TOK_THINK: u16 = 273;
pub const TOK_SEP: u16 = 274;
pub const TOK_CALL_LOGIC: u16 = 275;
pub const TOK_RESULT_LOGIC: u16 = 276;
pub const TOK_ERROR_LOGIC: u16 = 277;

const TRIE_MAGIC: [u8; 4] = *b"MTR1";
const NO_TOKEN: u16 = u16::MAX;

/// Control & routing token strings for slots `256..288`.
pub const CONTROL_TOKENS: [&str; 32] = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "<|call:math|>",
    "<|call:code|>",
    "<|call:arch|>",
    "<|result:math|>",
    "<|result:code|>",
    "<|result:arch|>",
    "<|error:math|>",
    "<|error:code|>",
    "<|error:arch|>",
    "<|mem|>",
    "<|sys|>",
    "<|think|>",
    "<|sep|>",
    "<|call:logic|>",
    "<|result:logic|>",
    "<|error:logic|>",
    "<|rsv3|>",
    "<|rsv4|>",
    "<|rsv5|>",
    "<|rsv6|>",
    "<|rsv7|>",
    "<|rsv8|>",
    "<|rsv9|>",
    "<|rsv10|>",
    "<|rsv11|>",
    "<|rsv12|>",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrieNode {
    token_id: u16,
    child_offset: u32,
    child_count: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct TrieEdge {
    byte: u8,
    child_node: u32,
}

/// Compact flat trie for `O(N)` deterministic longest-match tokenization.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactTrie {
    vocab: Vec<Vec<u8>>,
    nodes: Vec<TrieNode>,
    edges: Vec<TrieEdge>,
}

impl CompactTrie {
    /// Builds the default P0 2,048-token hybrid trie.
    pub fn p0_default() -> Self {
        let mut vocab: Vec<Vec<u8>> = Vec::with_capacity(VOCAB_SIZE);
        let mut seen: HashSet<Vec<u8>> = HashSet::with_capacity(VOCAB_SIZE * 2);

        // 0..256: raw single bytes
        for b in 0u8..=255u8 {
            let v = vec![b];
            seen.insert(v.clone());
            vocab.push(v);
        }

        // 256..288: control & routing tokens
        for &tok in &CONTROL_TOKENS {
            let v = tok.as_bytes().to_vec();
            seen.insert(v.clone());
            vocab.push(v);
        }

        // 288..2048: curated operators, whitespace, keywords, and common fragments.
        // Strictly reject any candidate containing ASCII digits '0'..='9' to guarantee
        // numeric boundary isolation.
        for &cand in CURATED_FRAGMENTS {
            if vocab.len() >= VOCAB_SIZE {
                break;
            }
            let bytes = cand.as_bytes();
            if bytes.len() < 2 {
                continue;
            }
            if bytes.iter().any(|b| b.is_ascii_digit()) {
                continue;
            }
            if seen.insert(bytes.to_vec()) {
                vocab.push(bytes.to_vec());
            }
        }

        // Fill any remaining slots up to VOCAB_SIZE with deterministic common 2-char
        // digit-free bigrams so vocab.len() == VOCAB_SIZE always holds.
        const ALPHA: &[u8] = b"etaoinshrdlcumwfgypbvkjxqz_ \n\t.,:;()[]{}";
        'outer: for &a in ALPHA {
            for &b in ALPHA {
                if vocab.len() >= VOCAB_SIZE {
                    break 'outer;
                }
                let pair = vec![a, b];
                if seen.insert(pair.clone()) {
                    vocab.push(pair);
                }
            }
        }

        debug_assert_eq!(vocab.len(), VOCAB_SIZE);
        Self::from_vocab(vocab)
    }

    /// Constructs a flat compact trie from a vocabulary list.
    pub fn from_vocab(vocab: Vec<Vec<u8>>) -> Self {
        assert_eq!(
            vocab.len(),
            VOCAB_SIZE,
            "CompactTrie requires exactly {} tokens",
            VOCAB_SIZE
        );

        // Build temporary pointer-based trie, then flatten into contiguous arrays.
        #[derive(Default)]
        struct BuildNode {
            token_id: Option<u16>,
            children: Vec<(u8, usize)>,
        }

        let mut build_nodes = vec![BuildNode::default()];

        // Insert control tokens (256..288) and multi-byte fragments (288..2048).
        // Single bytes (0..256) are handled as root fallback so they don't bloat the trie
        // unless they are also prefixes of multi-byte tokens.
        for (id, bytes) in vocab.iter().enumerate().skip(256) {
            if bytes.is_empty() {
                continue;
            }
            let mut cur = 0usize;
            for &b in bytes {
                if let Some(&(_, next)) = build_nodes[cur].children.iter().find(|&&(ch, _)| ch == b)
                {
                    cur = next;
                } else {
                    let next = build_nodes.len();
                    build_nodes.push(BuildNode::default());
                    build_nodes[cur].children.push((b, next));
                    cur = next;
                }
            }
            build_nodes[cur].token_id = Some(id as u16);
        }

        let mut nodes = Vec::with_capacity(build_nodes.len());
        let mut edges = Vec::new();
        for bn in &mut build_nodes {
            bn.children.sort_unstable_by_key(|&(b, _)| b);
            let child_offset = edges.len() as u32;
            let child_count = bn.children.len() as u16;
            for &(b, child) in &bn.children {
                edges.push(TrieEdge {
                    byte: b,
                    child_node: child as u32,
                });
            }
            nodes.push(TrieNode {
                token_id: bn.token_id.unwrap_or(NO_TOKEN),
                child_offset,
                child_count,
            });
        }

        Self {
            vocab,
            nodes,
            edges,
        }
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    #[inline]
    pub fn is_control_token(id: u16) -> bool {
        (256..288).contains(&id)
    }

    #[inline]
    pub fn token_bytes(&self, id: u16) -> Option<&[u8]> {
        self.vocab.get(id as usize).map(|v| v.as_slice())
    }

    /// Encodes arbitrary bytes using deterministic greedy longest-match with
    /// exact single-byte fallback (`0..256`).
    pub fn encode(&self, input: &[u8]) -> Vec<u16> {
        let mut out = Vec::with_capacity(input.len() / 2 + 4);
        let mut i = 0usize;
        while i < input.len() {
            let mut node_idx = 0usize;
            let mut best_tok = input[i] as u16;
            let mut best_len = 1usize;

            let mut j = i;
            while j < input.len() {
                let node = self.nodes[node_idx];
                let start = node.child_offset as usize;
                let end = start + node.child_count as usize;
                let slice = &self.edges[start..end];
                match slice.binary_search_by_key(&input[j], |e| e.byte) {
                    Ok(pos) => {
                        node_idx = slice[pos].child_node as usize;
                        j += 1;
                        let tok = self.nodes[node_idx].token_id;
                        if tok != NO_TOKEN {
                            best_tok = tok;
                            best_len = j - i;
                        }
                    }
                    Err(_) => break,
                }
            }

            out.push(best_tok);
            i += best_len;
        }
        out
    }

    #[inline]
    pub fn encode_str(&self, input: &str) -> Vec<u16> {
        self.encode(input.as_bytes())
    }

    /// Decodes token IDs back into exact raw bytes.
    pub fn decode(&self, tokens: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(tokens.len() * 3);
        for &tok in tokens {
            if let Some(bytes) = self.vocab.get(tok as usize) {
                out.extend_from_slice(bytes);
            }
        }
        out
    }

    /// Decodes token IDs into a UTF-8 string (lossy only if raw non-UTF-8 bytes were encoded).
    pub fn decode_to_string(&self, tokens: &[u16]) -> String {
        String::from_utf8_lossy(&self.decode(tokens)).into_owned()
    }

    /// Serializes the compact trie into a self-contained little-endian byte buffer.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&TRIE_MAGIC);
        buf.extend_from_slice(&(self.vocab.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.nodes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.edges.len() as u32).to_le_bytes());

        // Vocab table: for each token, u16 len + raw bytes
        for tok in &self.vocab {
            buf.extend_from_slice(&(tok.len() as u16).to_le_bytes());
            buf.extend_from_slice(tok);
        }

        // Nodes: (token_id: u16, child_count: u16, child_offset: u32) = 8 bytes each
        for n in &self.nodes {
            buf.extend_from_slice(&n.token_id.to_le_bytes());
            buf.extend_from_slice(&n.child_count.to_le_bytes());
            buf.extend_from_slice(&n.child_offset.to_le_bytes());
        }

        // Edges: (byte: u8, pad: [u8; 3], child_node: u32) = 8 bytes each
        for e in &self.edges {
            buf.push(e.byte);
            buf.extend_from_slice(&[0u8; 3]);
            buf.extend_from_slice(&e.child_node.to_le_bytes());
        }

        buf
    }

    /// Deserializes a compact trie from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 16 {
            return Err("trie buffer too small".into());
        }
        if data[0..4] != TRIE_MAGIC {
            return Err("invalid trie magic".into());
        }
        let vocab_len = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let nodes_len = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let edges_len = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        if vocab_len != VOCAB_SIZE {
            return Err(format!("expected vocab_size {VOCAB_SIZE}, got {vocab_len}"));
        }

        let mut cursor = 16usize;
        let mut vocab = Vec::with_capacity(vocab_len);
        for _ in 0..vocab_len {
            if cursor + 2 > data.len() {
                return Err("truncated vocab length".into());
            }
            let len = u16::from_le_bytes(data[cursor..cursor + 2].try_into().unwrap()) as usize;
            cursor += 2;
            if cursor + len > data.len() {
                return Err("truncated vocab entry".into());
            }
            vocab.push(data[cursor..cursor + len].to_vec());
            cursor += len;
        }

        let nodes_bytes = nodes_len.checked_mul(8).ok_or("nodes_len overflow")?;
        let edges_bytes = edges_len.checked_mul(8).ok_or("edges_len overflow")?;
        if cursor + nodes_bytes + edges_bytes > data.len() {
            return Err("truncated trie node/edge arrays".into());
        }

        let mut nodes = Vec::with_capacity(nodes_len);
        for _ in 0..nodes_len {
            let token_id = u16::from_le_bytes(data[cursor..cursor + 2].try_into().unwrap());
            let child_count = u16::from_le_bytes(data[cursor + 2..cursor + 4].try_into().unwrap());
            let child_offset = u32::from_le_bytes(data[cursor + 4..cursor + 8].try_into().unwrap());
            cursor += 8;
            nodes.push(TrieNode {
                token_id,
                child_offset,
                child_count,
            });
        }

        let mut edges = Vec::with_capacity(edges_len);
        for _ in 0..edges_len {
            let byte = data[cursor];
            let child_node = u32::from_le_bytes(data[cursor + 4..cursor + 8].try_into().unwrap());
            cursor += 8;
            edges.push(TrieEdge { byte, child_node });
        }

        Ok(Self {
            vocab,
            nodes,
            edges,
        })
    }
}

/// Curated digit-free tokens for slots `288..2048`:
/// operators, indentation, Rust/C/math/chat keywords, and common subwords.
const CURATED_FRAGMENTS: &[&str] = &[
    // Whitespace & indentation runs
    "        ", "    ", "  ", "\r\n", "\n\n", "\n    ", "\n        ", "\n  ", "\t\t",
    // Multi-char operators & delimiters
    "->", "=>", "::", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=",
    "%=", "&=", "|=", "^=", "..=", "..", "//", "/*", "*/", "///", "/** ", "#[", "#![", "()",
    "[]", "{}", "();", "{}", " {", "} ", ", ", ": ", "; ", " = ", " + ", " - ", " * ", " / ",
    " == ", " != ", " <= ", " >= ", " && ", " || ", " -> ", " => ", " += ", " -= ", " *= ",
    " /= ", " % ", " & ", " | ", " ^ ", " << ", " >> ", " < ", " > ", " : ", " ? ",
    // Rust & C keywords
    "pub fn ", "fn ", "let mut ", "let ", "const ", "static ", "struct ", "enum ", "impl ",
    "trait ", "type ", "mod ", "use ", "pub ", "crate::", "super::", "self.", "Self", "match ",
    "if ", "else if ", "else ", "for ", "while ", "loop ", "break", "continue", "return ",
    "return;", "where ", "async ", "await", "move ", "ref ", "mut ", "unsafe ", "extern ",
    "as ", "in ", "true", "false", "Some(", "None", "Ok(", "Err(", "Result<", "Option<",
    "Vec<", "String", "&str", "&mut ", "&[", "usize", "isize", "bool", "char", "void ",
    "int ", "long ", "short ", "float ", "double ", "unsigned ", "signed ", "size_t ",
    "uint", "int_", "typedef ", "sizeof(", "include ", "#include", "#define ", "NULL",
    "nullptr", "switch ", "case ", "default:", "inline ", "volatile ", "restrict ", "assert",
    "assert_eq!", "debug_assert!", "println!", "format!", "vec!", "panic!", "unwrap()",
    "expect(", "clone()", "iter()", "into_iter()", "collect()", "len()", "is_empty()",
    "push(", "pop()", "extend(", "from(", "into()", "default()", "new()", "with_capacity(",
    // Math & symbolic reasoning keywords
    "solve:", "solve ", "simplify:", "evaluate:", "compute ", "calculate ", "factor ",
    "expand ", "derivative", "integral", "equation", "formula", "proof", "theorem",
    "lemma", "therefore", "equals ", "equal ", "plus ", "minus ", "times ", "divided ",
    "modulo ", "mod ", "remainder", "quotient", "product", "sum ", "difference", "square",
    "cube", "root", "sqrt(", "abs(", "min(", "max(", "clamp(", "gcd(", "lcm(", "pow(",
    "log(", "exp(", "sin(", "cos(", "tan(", "pi", "theta", "alpha", "beta", "gamma",
    "delta", "sigma", "lambda", "matrix", "vector", "scalar", "linear", "quadratic",
    "polynomial", "integer", "fraction", "decimal", "ratio", "percent", "prime", "even",
    "odd", "positive", "negative", "zero", "step ", "Step ", "Answer:", "Result:", "Check:",
    "Verify:", "Given ", "Let ", "Then ", "Thus ", "Hence ", "Substitute ", "Simplify ",
    "x = ", "y = ", "z = ", "n = ", "a = ", "b = ", "c = ", "f(x)", "g(x)", "x^", "y^",
    // Routing & architecture terms
    "cartridge", "router", "specialist", "memory", "cache", "mmap", "buffer", "arena",
    "header", "section", "offset", "length", "align", "checksum", "crc", "token", "vocab",
    "trie", "embed", "weight", "layer", "block", "prelude", "core", "coda", "loop", "norm",
    "attention", "query", "key", "value", "score", "logit", "softmax", "mask", "shard",
    "batch", "epoch", "loss", "grad", "step", "train", "eval", "infer", "decode", "encode",
    "prompt", "response", "context", "window", "stream", "slice", "chunk", "index", "table",
    "array", "pointer", "reference", "bytes", "byte", "bits", "bit", "flag", "flags",
    "config", "version", "magic", "format", "binary", "packed", "quant", "scale", "ternary",
    // High-frequency English & chat words (with leading space for prose compression)
    " the ", " and ", " to ", " of ", " in ", " is ", " for ", " that ", " with ", " on ",
    " as ", " are ", " be ", " this ", " by ", " from ", " or ", " an ", " at ", " not ",
    " have ", " has ", " had ", " can ", " will ", " would ", " should ", " could ", " may ",
    " it ", " its ", " we ", " you ", " your ", " they ", " their ", " them ", " our ",
    " what ", " which ", " who ", " how ", " when ", " where ", " why ", " if ", " then ",
    " else ", " but ", " so ", " because ", " while ", " into ", " out ", " up ", " down ",
    " over ", " under ", " between ", " through ", " using ", " used ", " use ", " make ",
    " makes ", " made ", " get ", " set ", " add ", " sub ", " mul ", " div ", " find ",
    " check ", " verify ", " return ", " returns ", " value ", " values ", " number ",
    " numbers ", " function ", " code ", " write ", " rust ", " Rust ", " C ", " math ",
    " answer ", " result ", " output ", " input ", " data ", " file ", " path ", " line ",
    " error ", " valid ", " invalid ", " exact ", " fast ", " small ", " large ", " total ",
    " count ", " size ", " first ", " last ", " next ", " prev ", " start ", " end ",
    " each ", " every ", " all ", " any ", " some ", " none ", " only ", " also ", " just ",
    " more ", " most ", " less ", " least ", " same ", " other ", " another ", " such ",
    " than ", " very ", " well ", " here ", " there ", " now ", " still ", " already ",
    " always ", " never ", " often ", " usually ", " directly ", " simply ", " clearly ",
    " Hello", " hello", " Hi", " hi", " Sure", " Yes", " No", " Please", " please",
    " Thank", " thank", " What ", " How ", " Why ", " Write ", " Compute ", " Solve ",
    " Calculate ", " Explain ", " Implement ", " Check ", " Find ", " Convert ", " Define ",
    "The ", "This ", "That ", "It ", "We ", "You ", "Here ", "To ", "In ", "For ", "With ",
    "If ", "When ", "Since ", "Because ", "Note:", "Example:",
    // Common English/code suffixes and prefixes
    "tion", "sion", "ment", "ness", "able", "ible", "ing ", "ed ", "er ", "est ", "ly ",
    "al ", "ic ", "ive ", "ous ", "ful ", "less", "pre", "pro", "re", "un", "in", "im",
    "de", "dis", "en", "em", "ex", "sub", "inter", "trans", "over", "under", "auto", "multi",
    "ing", "ed", "er", "es", "or", "ar", "en", "on", "an", "in", "at", "it", "is", "as",
    "to", "of", "th", "he", "nd", "ha", "et", "se", "ou", "st", "nt", "ng", "te", "re",
    "ti", "ri", "ro", "le", "ve", "me", "de", "hi", "li", "ra", "co", "ne", "ea", "io",
    "el", "ch", "ta", "ce", "ma", "si", "om", "ur", "ca", "la", "il", "di", "pe", "pa",
    "pr", "tr", "str", "int", "val", "idx", "len", "cap", "ptr", "buf", "src", "dst",
    "out", "tmp", "res", "ret", "err", "msg", "cfg", "ctx", "acc", "sum", "min", "max",
    "num", "cnt", "pos", "cur", "end", "beg", "low", "mid", "high", "left", "right",
    "top", "bot", "row", "col", "dim", "vec", "mat", "arr", "map", "set", "key", "node",
    "edge", "tree", "list", "head", "tail", "root", "leaf", "item", "elem", "entry",
    "field", "state", "mode", "kind", "name", "tag", "id", "fn", "op", "arg", "args",
    "param", "body", "expr", "stmt", "decl", "var", "const", "mut", "ref", "pub", "mod",
    "impl", "trait", "enum", "struct", "union", "macro", "test", "bench", "doc", "spec",
    "plan", "task", "work", "run", "exec", "call", "send", "recv", "read", "write",
    "open", "close", "load", "save", "init", "free", "alloc", "drop", "copy", "move",
    "swap", "sort", "find", "scan", "parse", "emit", "pack", "unpack", "hash", "sign",
    "verify", "check", "match", "split", "join", "trim", "push", "pop", "peek", "next",
    "prev", "seek", "tell", "flush", "sync", "lock", "wait", "wake", "poll", "tick",
    // Common code punctuation & patterns
    ".len()", ".iter()", ".push(", ".get(", ".map(", ".filter(", ".sum()", ".min(", ".max(",
    ".unwrap()", ".clone()", ".as_slice()", ".as_bytes()", ".to_vec()", ".to_string()",
    ".into()", ".from(", "std::", "core::", "alloc::", "collections::", "fmt::", "io::",
    "fs::", "path::", "cmp::", "ops::", "mem::", "ptr::", "slice::", "str::", "vec::",
    "#[derive(", "#[test]", "#[cfg(test)]", "#[inline]", "#[allow(", "Debug", "Clone",
    "Copy", "PartialEq", "Eq", "PartialOrd", "Ord", "Hash", "Default", "Display",
    "Iterator", "From", "Into", "TryFrom", "TryInto", "AsRef", "AsMut", "Deref",
    "fn main()", "mod tests", "use super::*;", "-> Result<", "-> Option<", "-> bool",
    "-> usize", "-> Vec<", "-> String", "-> Self", "impl Default for ", "impl Display for ",
    "match self", "if let Some(", "if let Ok(", "while let Some(", "for i in ",
    "for x in ", "for item in ", "let mut ", "let Some(", "else {", "} else {",
    "return Ok(", "return Err(", "return None;", "return true;", "return false;",
    "break;", "continue;", "todo!()", "unreachable!()",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_byte_roundtrip_all_domains() {
        let trie = CompactTrie::p0_default();
        assert_eq!(trie.vocab_size(), VOCAB_SIZE);

        let samples: &[&str] = &[
            "",
            "Hello, world!",
            "fn gcd(mut a: u64, mut b: u64) -> u64 {\n    while b != 0 {\n        let t = a % b;\n        a = b;\n        b = t;\n    }\n    a\n}\n",
            "int dot(const int *a, const int *b, int n) {\n    int s = 0;\n    for (int i = 0; i < n; i++) s += a[i] * b[i];\n    return s;\n}\n",
            "<|user|>Solve 3x + 7 = 22<|end|><|assistant|><|call:math|>solve: 3x + 7 = 22<|end|><|result:math|>x = 5<|end|>The solution is x = 5.<|end|>",
            "UTF-8 test: café, naïve, 日本語, 中文, ελληνικά, ∑(x_i) = 42 🚀",
        ];

        for &s in samples {
            let ids = trie.encode_str(s);
            let decoded = trie.decode(&ids);
            assert_eq!(decoded, s.as_bytes(), "round-trip failed for: {s}");
        }

        // All 256 raw byte values must round-trip losslessly
        let all_bytes: Vec<u8> = (0u8..=255u8).collect();
        let ids = trie.encode(&all_bytes);
        assert_eq!(trie.decode(&ids), all_bytes);
    }

    #[test]
    fn numeric_boundary_isolation() {
        let trie = CompactTrie::p0_default();

        // No non-control multi-byte token may contain an ASCII digit
        for id in 288..VOCAB_SIZE {
            let bytes = trie.token_bytes(id as u16).unwrap();
            assert!(
                !bytes.iter().any(|b| b.is_ascii_digit()),
                "token {id} ({:?}) violates numeric boundary isolation",
                String::from_utf8_lossy(bytes)
            );
        }

        // Pure digits must encode 1-to-1 as raw byte tokens
        let digits = "0123456789";
        let ids = trie.encode_str(digits);
        assert_eq!(ids.len(), 10);
        for (i, &id) in ids.iter().enumerate() {
            assert_eq!(id, b'0' as u16 + i as u16);
        }

        // Mixed expressions must keep every digit isolated as a single-byte token
        let expr = "x12 + 345 * 6789 = 2342217";
        let expr_ids = trie.encode_str(expr);
        for &id in &expr_ids {
            let bytes = trie.token_bytes(id).unwrap();
            if bytes.iter().any(|b| b.is_ascii_digit()) {
                assert_eq!(bytes.len(), 1, "digit merged into multi-byte token: {:?}", bytes);
            }
        }
    }

    #[test]
    fn serialized_size_and_roundtrip() {
        let trie = CompactTrie::p0_default();
        let bytes = trie.to_bytes();
        assert!(
            bytes.len() <= MAX_SERIALIZED_BYTES,
            "serialized trie {} bytes exceeds 512 KiB limit",
            bytes.len()
        );

        let restored = CompactTrie::from_bytes(&bytes).expect("deserialize trie");
        assert_eq!(trie, restored);

        let sample = "<|user|>Write a Rust clamp function<|end|><|assistant|>pub fn clamp(x: i64, lo: i64, hi: i64) -> i64 { x.max(lo).min(hi) }<|end|>";
        assert_eq!(trie.encode_str(sample), restored.encode_str(sample));
    }

    #[test]
    fn compression_ratio_at_least_2_bytes_per_token() {
        let trie = CompactTrie::p0_default();
        let corpus = "\
pub fn clamp(x: i64, lo: i64, hi: i64) -> i64 {\n\
    if x < lo {\n\
        return lo;\n\
    } else if x > hi {\n\
        return hi;\n\
    }\n\
    return x;\n\
}\n\
int sum_array(const int *arr, int len) {\n\
    int total = 0;\n\
    for (int i = 0; i < len; i++) {\n\
        total += arr[i];\n\
    }\n\
    return total;\n\
}\n\
<|user|>Solve the linear equation: 4x + 8 = 20<|end|>\
<|assistant|><|call:math|>solve: 4x + 8 = 20<|end|>\
<|result:math|>x = 3<|end|>\
Step 1: subtract 8 from both sides to get 4x = 12. Step 2: divide by 4 to get x = 3.<|end|>\n";

        let ids = trie.encode_str(corpus);
        let bytes_per_token = corpus.len() as f64 / ids.len() as f64;
        assert!(
            bytes_per_token >= 2.0,
            "expected >= 2.0 B/token, got {:.3} B/token ({} bytes / {} tokens)",
            bytes_per_token,
            corpus.len(),
            ids.len()
        );
    }

    #[test]
    fn logic_control_tokens_reserved_cleanly() {
        let trie = CompactTrie::p0_default();
        assert_eq!(TOK_CALL_LOGIC, 275);
        assert_eq!(TOK_RESULT_LOGIC, 276);
        assert_eq!(TOK_ERROR_LOGIC, 277);
        assert_eq!(trie.encode_str("<|call:logic|>"), vec![TOK_CALL_LOGIC]);
        assert_eq!(trie.encode_str("<|result:logic|>"), vec![TOK_RESULT_LOGIC]);
        assert_eq!(trie.encode_str("<|error:logic|>"), vec![TOK_ERROR_LOGIC]);
        assert_eq!(trie.decode(&[TOK_CALL_LOGIC]), b"<|call:logic|>");
        assert_eq!(trie.decode(&[TOK_RESULT_LOGIC]), b"<|result:logic|>");
        assert_eq!(trie.decode(&[TOK_ERROR_LOGIC]), b"<|error:logic|>");
    }
}
