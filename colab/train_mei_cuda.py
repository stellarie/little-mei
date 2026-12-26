#!/usr/bin/env python3
"""Standalone CUDA trainer & bit-exact MEI1 cartridge exporter for little-mei."""

import argparse
import array
import json
import math
import struct
import time
import urllib.request
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 2048
TOK_PAD = 256
TOK_BOS = 257
TOK_EOS = 258
TOK_USER = 259
TOK_ASSISTANT = 260
TOK_END = 261
TOK_CALL_MATH = 262
TOK_CALL_CODE = 263
TOK_CALL_ARCH = 264
TOK_RESULT_MATH = 265
TOK_RESULT_CODE = 266
TOK_RESULT_ARCH = 267
TOK_ERROR_MATH = 268
TOK_ERROR_CODE = 269
TOK_ERROR_ARCH = 270
TOK_CALL_LOGIC = 275
TOK_RESULT_LOGIC = 276
TOK_ERROR_LOGIC = 277
TOOL_OUTPUT_START_TOKENS = frozenset({
    TOK_RESULT_MATH, TOK_RESULT_CODE, TOK_RESULT_ARCH, TOK_RESULT_LOGIC,
    TOK_ERROR_MATH, TOK_ERROR_CODE, TOK_ERROR_ARCH, TOK_ERROR_LOGIC,
})
NO_TOKEN = 0xFFFF


def fmt_num(v: float) -> str:
    """Matches Rust `format_number` in crates/mei-runtime/src/chat.rs (up to 6 decimals)."""
    if abs(v - round(v)) < 1e-9 and abs(v) < 1e15:
        return str(int(round(v)))
    return f"{v:.6f}".rstrip("0").rstrip(".")

ALIGNMENT = 128
MEI_FLAGS_LOOP_NORM = 1 << 0
MEI_FLAGS_LOOP_INJECT = 1 << 1
MEI_FLAGS_Q8_KV_CACHE = 1 << 3

ARCH_CONFIGS = {
    "100m": dict(
        vocab_size=2048, d_model=1024, d_ff=3072, n_heads=16, n_kv_heads=1,
        head_dim=64, n_prelude=1, n_core=7, n_coda=1, default_loops=2,
        max_loops=4, context_window=2048,
    ),
    "212m": dict(
        vocab_size=2048, d_model=1536, d_ff=4608, n_heads=24, n_kv_heads=1,
        head_dim=64, n_prelude=1, n_core=6, n_coda=1, default_loops=2,
        max_loops=4, context_window=2048,
    ),
    "600m": dict(
        vocab_size=2048, d_model=2048, d_ff=6144, n_heads=32, n_kv_heads=1,
        head_dim=64, n_prelude=1, n_core=10, n_coda=1, default_loops=2,
        max_loops=4, context_window=2048, rope_theta=10000.0,
    ),
    "640m": dict(
        vocab_size=2048, d_model=2048, d_ff=6144, n_heads=32, n_kv_heads=2,
        head_dim=64, n_prelude=1, n_core=12, n_coda=1, default_loops=4,
        max_loops=4, context_window=4096, rope_theta=50000.0,
        qk_norm=True, untied_loop_norms=True, learned_loop_alpha=True,
    ),
    "1b": dict(
        vocab_size=2048, d_model=2048, d_ff=6144, n_heads=32, n_kv_heads=2,
        head_dim=64, n_prelude=1, n_core=20, n_coda=1, default_loops=4,
        max_loops=4, context_window=4096, rope_theta=50000.0,
        qk_norm=True, untied_loop_norms=True, learned_loop_alpha=True,
    ),
    "2b": dict(
        vocab_size=2048, d_model=2048, d_ff=6144, n_heads=32, n_kv_heads=2,
        head_dim=64, n_prelude=1, n_core=40, n_coda=1, default_loops=4,
        max_loops=4, context_window=4096, rope_theta=50000.0,
        qk_norm=True, untied_loop_norms=True, learned_loop_alpha=True,
    ),
}

CONTROL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>", "<|end|>",
    "<|call:math|>", "<|call:code|>", "<|call:arch|>",
    "<|result:math|>", "<|result:code|>", "<|result:arch|>",
    "<|error:math|>", "<|error:code|>", "<|error:arch|>",
    "<|mem|>", "<|sys|>", "<|think|>", "<|sep|>",
    "<|call:logic|>", "<|result:logic|>", "<|error:logic|>", "<|rsv3|>", "<|rsv4|>",
    "<|rsv5|>", "<|rsv6|>", "<|rsv7|>", "<|rsv8|>", "<|rsv9|>",
    "<|rsv10|>", "<|rsv11|>", "<|rsv12|>",
]

CURATED_FRAGMENTS = [
    # Whitespace & indentation runs
    "        ", "    ", "  ", "\r\n", "\n\n", "\n    ", "\n        ", "\n  ", "\t\t",
    # Multi-char operators & delimiters
    "->", "=>", "::", "==", "!=", "<=", ">=", "&&", "||", "<<", ">>", "+=", "-=", "*=", "/=",
    "%=", "&=", "|=", "^=", "..=", "..", "//", "/*", "*/", "///", "/** ", "#[", "#![", "()",
    "[]", "{}", "();", "{}", " {", "} ", ", ", ": ", "; ", " = ", " + ", " - ", " * ", " / ",
    " == ", " != ", " <= ", " >= ", " && ", " || ", " -> ", " => ", " += ", " -= ", " *= ",
    " /= ", " % ", " & ", " | ", " ^ ", " << ", " >> ", " < ", " > ", " : ", " ? ",
    # Rust & C keywords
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
    # Math & symbolic reasoning keywords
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
    # Routing & architecture terms
    "cartridge", "router", "specialist", "memory", "cache", "mmap", "buffer", "arena",
    "header", "section", "offset", "length", "align", "checksum", "crc", "token", "vocab",
    "trie", "embed", "weight", "layer", "block", "prelude", "core", "coda", "loop", "norm",
    "attention", "query", "key", "value", "score", "logit", "softmax", "mask", "shard",
    "batch", "epoch", "loss", "grad", "step", "train", "eval", "infer", "decode", "encode",
    "prompt", "response", "context", "window", "stream", "slice", "chunk", "index", "table",
    "array", "pointer", "reference", "bytes", "byte", "bits", "bit", "flag", "flags",
    "config", "version", "magic", "format", "binary", "packed", "quant", "scale", "ternary",
    # High-frequency English & chat words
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
    # Common English/code suffixes and prefixes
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
    # Common code punctuation & patterns
    ".len()", ".iter()", ".push(", ".get(", ".map(", ".filter(", ".sum()", ".min()", ".max()",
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
]

DATASET_URLS = {
    "databricks-dolly-15k.jsonl": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/main/databricks-dolly-15k.jsonl",
    "alpaca_data_cleaned.json": "https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/main/alpaca_data_cleaned.json",
    "openassistant_best_replies_train.jsonl": "https://huggingface.co/datasets/timdettmers/openassistant-guanaco/resolve/main/openassistant_best_replies_train.jsonl",
    "WizardLM_evol_instruct_V2_143k.json": "https://huggingface.co/datasets/WizardLMTeam/WizardLM_evol_instruct_V2_196k/resolve/main/WizardLM_evol_instruct_V2_143k.json",
}


class CompactTrie:
    """Bit-exact Python mirror of crates/mei-core/src/trie.rs."""

    def __init__(self, vocab):
        assert len(vocab) == VOCAB_SIZE
        self.vocab = vocab
        build_nodes = [{"token_id": None, "children": {}}]
        for tid in range(256, VOCAB_SIZE):
            bseq = vocab[tid]
            if not bseq:
                continue
            cur = 0
            for b in bseq:
                nxt = build_nodes[cur]["children"].get(b)
                if nxt is None:
                    nxt = len(build_nodes)
                    build_nodes.append({"token_id": None, "children": {}})
                    build_nodes[cur]["children"][b] = nxt
                cur = nxt
            build_nodes[cur]["token_id"] = tid

        self.nodes = []
        self.edges = []
        self._fast_children = []
        for bn in build_nodes:
            items = sorted(bn["children"].items(), key=lambda kv: kv[0])
            child_offset = len(self.edges)
            child_count = len(items)
            for b, child in items:
                self.edges.append((b, child))
            tid = bn["token_id"] if bn["token_id"] is not None else NO_TOKEN
            self.nodes.append((tid, child_count, child_offset))
            self._fast_children.append(bn["children"])

    @classmethod
    def p0_default(cls):
        vocab = []
        seen = set()
        for b in range(256):
            v = bytes([b])
            seen.add(v)
            vocab.append(v)
        for tok in CONTROL_TOKENS:
            v = tok.encode("utf-8")
            seen.add(v)
            vocab.append(v)
        for cand in CURATED_FRAGMENTS:
            if len(vocab) >= VOCAB_SIZE:
                break
            b = cand.encode("utf-8")
            if len(b) < 2 or any(48 <= x <= 57 for x in b):
                continue
            if b not in seen:
                seen.add(b)
                vocab.append(b)
        alpha = b"etaoinshrdlcumwfgypbvkjxqz_ \n\t.,:;()[]{}"
        for a in alpha:
            if len(vocab) >= VOCAB_SIZE:
                break
            for b in alpha:
                if len(vocab) >= VOCAB_SIZE:
                    break
                pair = bytes([a, b])
                if pair not in seen:
                    seen.add(pair)
                    vocab.append(pair)
        assert len(vocab) == VOCAB_SIZE
        return cls(vocab)

    def encode(self, data: bytes):
        out = []
        n = len(data)
        i = 0
        nodes = self.nodes
        fast = self._fast_children
        while i < n:
            node_idx = 0
            best_tok = data[i]
            best_len = 1
            j = i
            while j < n:
                nxt = fast[node_idx].get(data[j])
                if nxt is None:
                    break
                node_idx = nxt
                j += 1
                tok = nodes[node_idx][0]
                if tok != NO_TOKEN:
                    best_tok = tok
                    best_len = j - i
            out.append(best_tok)
            i += best_len
        return out

    def encode_str(self, text: str):
        return self.encode(text.encode("utf-8"))

    def decode(self, tokens):
        return b"".join(self.vocab[t] for t in tokens if 0 <= t < len(self.vocab))

    def decode_to_string(self, tokens):
        return self.decode(tokens).decode("utf-8", errors="replace")

    def to_bytes(self) -> bytes:
        parts = [struct.pack("<4sIII", b"MTR1", len(self.vocab), len(self.nodes), len(self.edges))]
        for tok in self.vocab:
            parts.append(struct.pack("<H", len(tok)))
            parts.append(tok)
        for tid, cnt, off in self.nodes:
            parts.append(struct.pack("<HHI", tid, cnt, off))
        for b, child in self.edges:
            parts.append(struct.pack("<B3xI", b, child))
        return b"".join(parts)


def download_if_missing(name: str, url: str, dest: Path) -> bool:
    if dest.exists() and dest.stat().st_size > 1024:
        print(f"  [cached] {name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return True
    print(f"  [downloading] {name} ...", flush=True)
    try:
        urllib.request.urlretrieve(url, dest)
        print(f"  [ok] {name} ({dest.stat().st_size / 1e6:.2f} MB)", flush=True)
        return True
    except Exception as e:
        print(f"  [warn] failed to download {name}: {e}", flush=True)
        return False


def encode_turns(trie: CompactTrie, turns):
    toks, masks = [TOK_BOS], [0]
    has_turn = False
    for u, a in turns:
        u, a = u.strip(), a.strip()
        if not u or not a:
            continue
        has_turn = True
        u_ids = trie.encode_str(u)
        a_ids = trie.encode_str(a)
        toks.append(TOK_USER); masks.append(0)
        toks.extend(u_ids); masks.extend([0] * len(u_ids))
        toks.append(TOK_END); masks.append(0)
        toks.append(TOK_ASSISTANT); masks.append(0)
        in_tool_output = False
        for tid in a_ids:
            toks.append(tid)
            if tid in TOOL_OUTPUT_START_TOKENS:
                in_tool_output = True
                masks.append(0)
            elif in_tool_output:
                masks.append(0)
                if tid == TOK_END:
                    in_tool_output = False
            else:
                masks.append(1)
        toks.append(TOK_END); masks.append(1)
    if not has_turn:
        return [], []
    toks.append(TOK_EOS); masks.append(0)
    return toks, masks


def iter_all_conversations(data_dir: Path):
    p = data_dir / "databricks-dolly-15k.jsonl"
    if p.exists():
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                obj = json.loads(line)
                inst = obj.get("instruction", "").strip()
                ctx = obj.get("context", "").strip()
                resp = obj.get("response", "").strip()
                user = f"{inst}\n\n{ctx}" if ctx else inst
                if user and resp:
                    yield [(user, resp)]

    p = data_dir / "alpaca_data_cleaned.json"
    if p.exists():
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for obj in json.load(f):
                inst = obj.get("instruction", "").strip()
                inp = obj.get("input", "").strip()
                out = obj.get("output", "").strip()
                user = f"{inst}\n\n{inp}" if inp else inst
                if user and out:
                    yield [(user, out)]

    p = data_dir / "openassistant_best_replies_train.jsonl"
    if p.exists():
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if not line.strip():
                    continue
                text = json.loads(line).get("text", "")
                turns = []
                for chunk in text.split("### Human:"):
                    if "### Assistant:" in chunk:
                        u, a = chunk.split("### Assistant:", 1)
                        turns.append((u.strip(), a.strip()))
                if turns:
                    yield turns

    p = data_dir / "WizardLM_evol_instruct_V2_143k.json"
    if p.exists():
        with p.open("r", encoding="utf-8", errors="ignore") as f:
            for obj in json.load(f):
                convs = obj.get("conversations", [])
                turns = []
                pending_u = None
                for m in convs:
                    role = m.get("from", "")
                    val = m.get("value", "")
                    if role == "human":
                        pending_u = val
                    elif role == "gpt" and pending_u is not None:
                        turns.append((pending_u, val))
                        pending_u = None
                if turns:
                    yield turns


def write_meis_shard(path: Path, seq_len: int, tokens: list, masks: list) -> int:
    rem = len(tokens) % seq_len
    if rem != 0:
        pad = seq_len - rem
        tokens.extend([TOK_PAD] * pad)
        masks.extend([0] * pad)
    num_seqs = len(tokens) // seq_len
    with path.open("wb") as f:
        f.write(struct.pack("<4sIII", b"MEIS", seq_len, num_seqs, 0))
        arr = array.array("H", tokens)
        if arr.itemsize != 2:
            raise RuntimeError("Unexpected uint16 itemsize")
        arr.tofile(f)
        f.write(bytes(masks))
    return num_seqs


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        orig = x.dtype
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(orig) * self.weight


class T2Linear(nn.Module):
    """Straight-Through Estimator (STE) ternary linear matching quant_t2 (128-block absmean)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x):
        w = self.weight
        n, k = w.shape
        if k % 128 == 0:
            wb = w.view(n, -1, 128)
            scale = wb.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
            w_q = ((wb / scale).round().clamp(-1.0, 1.0) * scale).view(n, k)
        else:
            pad = 128 - (k % 128)
            wb = F.pad(w, (0, pad)).view(n, -1, 128)
            scale = wb.abs().mean(dim=-1, keepdim=True).clamp(min=1e-6)
            w_q = ((wb / scale).round().clamp(-1.0, 1.0) * scale).view(n, -1)[:, :k]
        w_ste = w + (w_q - w).detach()
        return F.linear(x, w_ste.to(x.dtype))


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Half-split RoPE matching crates/mei-runtime/src/cpu.rs (theta=10000.0)."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class MeiBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        d_ff: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        qk_norm: bool = False,
    ):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = head_dim
        self.qk_norm = qk_norm
        kv_dim = n_kv_heads * head_dim

        self.norm_attn = RMSNorm(d_model)
        self.wq = T2Linear(d_model, d_model)
        self.wk = T2Linear(d_model, kv_dim)
        self.wv = T2Linear(d_model, kv_dim)
        self.wo = T2Linear(d_model, d_model)
        if qk_norm:
            self.q_norm = RMSNorm(head_dim)
            self.k_norm = RMSNorm(head_dim)

        self.norm_ffn = RMSNorm(d_model)
        self.wg = T2Linear(d_model, d_ff)
        self.wu = T2Linear(d_model, d_ff)
        self.wd = T2Linear(d_ff, d_model)

    def forward(self, x, cos: torch.Tensor, sin: torch.Tensor):
        B, T, D = x.shape
        h = self.norm_attn(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.wo(attn)

        h2 = self.norm_ffn(x)
        ffn = self.wd(F.silu(self.wg(h2)) * self.wu(h2))
        return x + ffn


class LittleMeiModel(nn.Module):
    def __init__(self, cfg: dict, enable_jepa: bool = True):
        super().__init__()
        self.cfg = cfg
        d = cfg["d_model"]
        f = cfg["d_ff"]
        nh = cfg["n_heads"]
        nkv = cfg["n_kv_heads"]
        hd = cfg["head_dim"]
        self.embed = nn.Embedding(cfg["vocab_size"], d)
        nn.init.normal_(self.embed.weight, mean=0.0, std=0.02)

        rope_theta = float(cfg.get("rope_theta", 10000.0))
        qk_norm = bool(cfg.get("qk_norm", False))
        self.untied_loop_norms = bool(cfg.get("untied_loop_norms", False))
        self.learned_loop_alpha = bool(cfg.get("learned_loop_alpha", False))

        inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        t = torch.arange(cfg["context_window"], dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("rope_cos", freqs.cos().view(1, 1, cfg["context_window"], hd // 2), persistent=False)
        self.register_buffer("rope_sin", freqs.sin().view(1, 1, cfg["context_window"], hd // 2), persistent=False)

        self.prelude = nn.ModuleList([MeiBlock(d, f, nh, nkv, hd, qk_norm=qk_norm) for _ in range(cfg["n_prelude"])])
        self.core = nn.ModuleList([MeiBlock(d, f, nh, nkv, hd, qk_norm=qk_norm) for _ in range(cfg["n_core"])])
        self.coda = nn.ModuleList([MeiBlock(d, f, nh, nkv, hd, qk_norm=qk_norm) for _ in range(cfg["n_coda"])])
        if self.untied_loop_norms:
            self.norm_loops = nn.ModuleList([RMSNorm(d) for _ in range(cfg["max_loops"])])
            self.norm_loop = self.norm_loops[0]
        else:
            self.norm_loop = RMSNorm(d)
        if self.learned_loop_alpha:
            alpha_init = [1.0 / (2.0 ** i) for i in range(cfg["max_loops"])]
            self.loop_alpha = nn.Parameter(torch.tensor(alpha_init, dtype=torch.float32))
        self.norm_final = RMSNorm(d)

        self.enable_jepa = enable_jepa
        if enable_jepa:
            self.jepa_pred = nn.Sequential(
                nn.Linear(d, d, bias=False),
                nn.SiLU(),
                nn.Linear(d, d, bias=False),
            )

    def forward(self, idx, loops=None, return_hidden=False, q8_embed: bool = False):
        loops = loops or self.cfg["default_loops"]
        T = idx.shape[1]
        if q8_embed:
            ew = self.embed.weight
            v, d = ew.shape
            eb = ew.view(v, -1, 32)
            s = (eb.abs().amax(dim=-1, keepdim=True) / 127.0).clamp(min=1e-6)
            ew_q = ((eb / s).round().clamp(-127.0, 127.0) * s).view(v, d)
            ew_ste = ew + (ew_q - ew).detach()
            x = F.embedding(idx, ew_ste)
        else:
            ew_ste = self.embed.weight
            x = self.embed(idx)
        cos = self.rope_cos[:, :, :T, :].to(x.dtype)
        sin = self.rope_sin[:, :, :T, :].to(x.dtype)
        for blk in self.prelude:
            x = blk(x, cos, sin)
        x_orig = x
        for lp in range(loops):
            if lp > 0:
                ln = self.norm_loops[lp] if self.untied_loop_norms else self.norm_loop
                if self.learned_loop_alpha:
                    x = ln(x) + self.loop_alpha[lp].to(x.dtype) * x_orig
                else:
                    x = ln(x) + x_orig
            for blk in self.core:
                x = blk(x, cos, sin)
        for blk in self.coda:
            x = blk(x, cos, sin)
        h = self.norm_final(x)
        logits = F.linear(h, ew_ste.to(h.dtype))
        if return_hidden:
            return logits, h
        return logits


class MeisDataset:
    def __init__(self, path: Path, seed: int = 20261221):
        with path.open("rb") as f:
            hdr = f.read(16)
        magic, self.seq_len, self.num_seqs, _ = struct.unpack("<4sIII", hdr)
        assert magic == b"MEIS", f"Invalid MEIS magic: {magic}"
        total = self.seq_len * self.num_seqs
        self.tokens = np.memmap(path, dtype=np.uint16, mode="r", offset=16, shape=(self.num_seqs, self.seq_len))
        self.masks = np.memmap(path, dtype=np.uint8, mode="r", offset=16 + total * 2, shape=(self.num_seqs, self.seq_len))
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(self.num_seqs)
        self.cursor = 0

    def next_batch(self, batch_size: int, seq_len: int):
        if self.cursor + batch_size > self.num_seqs:
            self.order = self.rng.permutation(self.num_seqs)
            self.cursor = 0
        idxs = self.order[self.cursor:self.cursor + batch_size]
        self.cursor += batch_size
        toks = self.tokens[idxs, :seq_len].astype(np.int64)
        msks = self.masks[idxs, :seq_len].astype(np.float32)
        return torch.from_numpy(toks), torch.from_numpy(msks)

    def sample_batch(self, batch_size: int, seq_len: int, rng: np.random.Generator):
        idxs = rng.integers(0, self.num_seqs, size=batch_size)
        toks = self.tokens[idxs, :seq_len].astype(np.int64)
        msks = self.masks[idxs, :seq_len].astype(np.float32)
        return torch.from_numpy(toks), torch.from_numpy(msks)


def align_up(n: int, align: int) -> int:
    return (n + (align - 1)) & ~(align - 1)


def quant_pack_q8(w_f32: np.ndarray) -> bytes:
    """Bit-exact mirror of little_vk::pack::quant_q8 + Q8MatrixView layout."""
    n, k = w_f32.shape
    kp = align_up(k, 32)
    nb = kp // 32
    w_pad = np.zeros((n, kp), dtype=np.float32)
    w_pad[:, :k] = w_f32
    wb = w_pad.reshape(n, nb, 32)
    amax = np.max(np.abs(wb), axis=-1)
    scales_f16 = (amax / 127.0).astype(np.float16)
    sf = scales_f16.astype(np.float32)
    safe = np.where(sf > 0.0, sf, 1.0)[..., None]
    scaled = wb / safe
    q = np.clip(np.sign(scaled) * np.floor(np.abs(scaled) + 0.5), -127.0, 127.0).astype(np.int8)
    w_bytes = q.tobytes()
    s_bytes = scales_f16.view(np.uint16).astype("<u2").tobytes()
    w_pad_bytes = b"\x00" * (align_up(len(w_bytes), 16) - len(w_bytes))
    s_pad_bytes = b"\x00" * (align_up(len(s_bytes), 16) - len(s_bytes))
    return w_bytes + w_pad_bytes + s_bytes + s_pad_bytes


def quant_pack_t2(w_f32: np.ndarray) -> bytes:
    """Bit-exact mirror of little_vk::pack::quant_t2 + pack_t2_gemm + T2MatrixView layout."""
    n, k = w_f32.shape
    kp = align_up(k, 128)
    nb = kp // 128
    codes = np.ones((n, kp), dtype=np.uint8)
    scales_f16 = np.zeros((n, nb), dtype=np.float16)

    for b in range(nb):
        start = b * 128
        valid = max(1, min(128, k - start))
        blk = w_f32[:, start:start + valid]
        asum = np.sum(np.abs(blk), axis=-1)
        s16 = (asum / float(valid)).astype(np.float16)
        scales_f16[:, b] = s16
        sf = s16.astype(np.float32)
        safe = np.where(sf > 0.0, sf, 1.0)[:, None]
        t = np.clip(np.rint(blk / safe), -1.0, 1.0).astype(np.int8)
        codes[:, start:start + valid] = (t + 1).astype(np.uint8)

    c_blk = codes.reshape(n, nb, 4, 32)
    packed = (
        (c_blk[:, :, 0, :] & 3)
        | ((c_blk[:, :, 1, :] & 3) << 2)
        | ((c_blk[:, :, 2, :] & 3) << 4)
        | ((c_blk[:, :, 3, :] & 3) << 6)
    ).astype(np.uint8)

    p_bytes = packed.tobytes()
    s_bytes = scales_f16.view(np.uint16).astype("<u2").tobytes()
    p_pad_bytes = b"\x00" * (align_up(len(p_bytes), 16) - len(p_bytes))
    s_pad_bytes = b"\x00" * (align_up(len(s_bytes), 16) - len(s_bytes))
    return p_bytes + p_pad_bytes + s_bytes + s_pad_bytes


def export_mei1_cartridge(model: LittleMeiModel, cfg: dict, trie: CompactTrie, out_path: Path) -> int:
    model.eval()
    trie_bytes = trie.to_bytes()
    embed_w = model.embed.weight.detach().float().cpu().numpy()
    embed_bytes = quant_pack_q8(embed_w)

    def pack_layer_list(layers):
        chunks = []
        for blk in layers:
            for lin in (blk.wq, blk.wk, blk.wv, blk.wo, blk.wg, blk.wu, blk.wd):
                chunks.append(quant_pack_t2(lin.weight.detach().float().cpu().numpy()))
        return b"".join(chunks)

    prelude_bytes = pack_layer_list(model.prelude)
    core_bytes = pack_layer_list(model.core)
    coda_bytes = pack_layer_list(model.coda)

    rms_list = []
    for group in (model.prelude, model.core, model.coda):
        for blk in group:
            rms_list.append(blk.norm_attn.weight.detach().float().cpu().numpy().astype("<f4"))
            rms_list.append(blk.norm_ffn.weight.detach().float().cpu().numpy().astype("<f4"))
    rms_list.append(model.norm_loop.weight.detach().float().cpu().numpy().astype("<f4"))
    rms_list.append(model.norm_final.weight.detach().float().cpu().numpy().astype("<f4"))

    qk_norm = bool(cfg.get("qk_norm", False))
    untied_loop_norms = bool(cfg.get("untied_loop_norms", False))
    learned_loop_alpha = bool(cfg.get("learned_loop_alpha", False))
    if qk_norm:
        for group in (model.prelude, model.core, model.coda):
            for blk in group:
                rms_list.append(blk.q_norm.weight.detach().float().cpu().numpy().astype("<f4"))
                rms_list.append(blk.k_norm.weight.detach().float().cpu().numpy().astype("<f4"))
    if untied_loop_norms:
        for lp in range(1, cfg["max_loops"]):
            rms_list.append(model.norm_loops[lp].weight.detach().float().cpu().numpy().astype("<f4"))
    if learned_loop_alpha:
        rms_list.append(model.loop_alpha.detach().float().cpu().numpy().astype("<f4"))
    rms_bytes = b"".join(arr.tobytes() for arr in rms_list)

    sections = [
        (0, trie_bytes),
        (1, embed_bytes),
        (2, prelude_bytes),
        (3, core_bytes),
        (4, coda_bytes),
        (5, rms_bytes),
    ]

    first_offset = align_up(128 + len(sections) * 32, ALIGNMENT)
    entries = []
    cur = first_offset
    for sid, payload in sections:
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        entries.append((sid, cur, len(payload), crc))
        cur = align_up(cur + len(payload), ALIGNMENT)

    flags = MEI_FLAGS_LOOP_NORM | MEI_FLAGS_LOOP_INJECT | MEI_FLAGS_Q8_KV_CACHE
    if qk_norm:
        flags |= (1 << 4)
    if untied_loop_norms:
        flags |= (1 << 5)
    if learned_loop_alpha:
        flags |= (1 << 6)
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    rope_theta_hdr = rope_theta if abs(rope_theta - 10000.0) > 1e-6 else 0.0
    hdr_body = struct.pack(
        "<4sHHIIIHHHBBBBBBIIf",
        b"MEI1",
        1,
        flags,
        cfg["vocab_size"],
        cfg["d_model"],
        cfg["d_ff"],
        cfg["n_heads"],
        cfg["n_kv_heads"],
        cfg["head_dim"],
        cfg["n_prelude"],
        cfg["n_core"],
        cfg["n_coda"],
        cfg["default_loops"],
        cfg["max_loops"],
        0,
        cfg["context_window"],
        len(sections),
        rope_theta_hdr,
    )
    hdr_body += b"\x00" * (124 - len(hdr_body))
    hdr_crc = zlib.crc32(hdr_body) & 0xFFFFFFFF
    header = hdr_body + struct.pack("<I", hdr_crc)
    assert len(header) == 128

    out = bytearray(cur)
    out[0:128] = header
    for i, (sid, off, blen, crc) in enumerate(entries):
        start = 128 + i * 32
        out[start:start + 32] = struct.pack("<IIQQII", sid, 0, off, blen, crc, 0)
    for (_, off, blen, _), (_, payload) in zip(entries, sections):
        out[off:off + blen] = payload

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(out)
    return len(out)


def unpack_q8(buf: memoryview, offset: int, n: int, k: int) -> tuple[np.ndarray, int]:
    """Bit-exact inverse of quant_pack_q8."""
    kp = align_up(k, 32)
    nb = kp // 32
    w_len = n * kp
    w_pad = align_up(w_len, 16)
    s_len = n * nb * 2
    s_pad = align_up(s_len, 16)
    q = np.frombuffer(buf[offset:offset + w_len], dtype=np.int8).reshape(n, nb, 32)
    s = np.frombuffer(buf[offset + w_pad:offset + w_pad + s_len], dtype="<f2").reshape(n, nb).astype(np.float32)
    w = (q.astype(np.float32) * s[:, :, None]).reshape(n, kp)[:, :k].copy()
    return w, offset + w_pad + s_pad


def unpack_t2(buf: memoryview, offset: int, n: int, k: int) -> tuple[np.ndarray, int]:
    """Bit-exact inverse of quant_pack_t2."""
    kp = align_up(k, 128)
    nb = kp // 128
    p_len = n * nb * 32
    p_pad = align_up(p_len, 16)
    s_len = n * nb * 2
    s_pad = align_up(s_len, 16)
    packed = np.frombuffer(buf[offset:offset + p_len], dtype=np.uint8).reshape(n, nb, 32)
    s = np.frombuffer(buf[offset + p_pad:offset + p_pad + s_len], dtype="<f2").reshape(n, nb).astype(np.float32)
    c0 = (packed & 3).astype(np.int8) - 1
    c1 = ((packed >> 2) & 3).astype(np.int8) - 1
    c2 = ((packed >> 4) & 3).astype(np.int8) - 1
    c3 = ((packed >> 6) & 3).astype(np.int8) - 1
    codes = np.stack([c0, c1, c2, c3], axis=2).reshape(n, nb, 128)
    w = (codes.astype(np.float32) * s[:, :, None]).reshape(n, kp)[:, :k].copy()
    return w, offset + p_pad + s_pad


def load_mei1_state_dict(mei_path: Path) -> tuple[dict, dict]:
    """Unpacks a MEI1 cartridge (.mei) back into an FP32 PyTorch state_dict + parsed config."""
    raw = mei_path.read_bytes()
    mv = memoryview(raw)
    (
        magic, version, flags, vocab_size, d_model, d_ff,
        n_heads, n_kv_heads, head_dim, n_prelude, n_core, n_coda,
        default_loops, max_loops, _rsv, context_window, section_count, rope_theta_hdr,
    ) = struct.unpack_from("<4sHHIIIHHHBBBBBBIIf", mv, 0)
    if magic != b"MEI1" or version != 1:
        raise ValueError(f"Unsupported MEI cartridge: magic={magic!r}, version={version}")
    rope_theta = float(rope_theta_hdr) if (rope_theta_hdr > 0.0 and np.isfinite(rope_theta_hdr)) else 10000.0
    sections = {}
    for i in range(section_count):
        sid, _r0, off, blen, _crc, _r1 = struct.unpack_from("<IIQQII", mv, 128 + i * 32)
        sections[sid] = mv[off:off + blen]

    d, f, v = int(d_model), int(d_ff), int(vocab_size)
    kv_dim = int(n_kv_heads) * int(head_dim)
    hd = int(head_dim)
    sd = {}

    emb_w, _ = unpack_q8(sections[1], 0, v, d)
    sd["embed.weight"] = torch.from_numpy(emb_w)

    def unpack_group(sec_id: int, prefix: str, count: int):
        sec = sections[sec_id]
        off = 0
        for i in range(count):
            for name, n_rows, n_cols in (
                ("wq", d, d), ("wk", kv_dim, d), ("wv", kv_dim, d), ("wo", d, d),
                ("wg", f, d), ("wu", f, d), ("wd", d, f),
            ):
                w, off = unpack_t2(sec, off, n_rows, n_cols)
                sd[f"{prefix}.{i}.{name}.weight"] = torch.from_numpy(w)

    unpack_group(2, "prelude", int(n_prelude))
    unpack_group(3, "core", int(n_core))
    unpack_group(4, "coda", int(n_coda))

    rms = np.frombuffer(sections[5], dtype="<f4")
    c = 0
    for prefix, count in (("prelude", int(n_prelude)), ("core", int(n_core)), ("coda", int(n_coda))):
        for i in range(count):
            sd[f"{prefix}.{i}.norm_attn.weight"] = torch.from_numpy(rms[c:c + d].copy()); c += d
            sd[f"{prefix}.{i}.norm_ffn.weight"] = torch.from_numpy(rms[c:c + d].copy()); c += d
    norm_loop_w = torch.from_numpy(rms[c:c + d].copy()); c += d
    sd["norm_loop.weight"] = norm_loop_w
    sd["norm_final.weight"] = torch.from_numpy(rms[c:c + d].copy()); c += d

    if flags & (1 << 4):
        for prefix, count in (("prelude", int(n_prelude)), ("core", int(n_core)), ("coda", int(n_coda))):
            for i in range(count):
                sd[f"{prefix}.{i}.q_norm.weight"] = torch.from_numpy(rms[c:c + hd].copy()); c += hd
                sd[f"{prefix}.{i}.k_norm.weight"] = torch.from_numpy(rms[c:c + hd].copy()); c += hd
    if flags & (1 << 5):
        sd["norm_loops.0.weight"] = norm_loop_w.clone()
        for lp in range(1, int(max_loops)):
            sd[f"norm_loops.{lp}.weight"] = torch.from_numpy(rms[c:c + d].copy()); c += d
    if flags & (1 << 6):
        sd["loop_alpha"] = torch.from_numpy(rms[c:c + int(max_loops)].copy()); c += int(max_loops)

    parsed_cfg = dict(
        vocab_size=v, d_model=d, d_ff=f, n_heads=int(n_heads), n_kv_heads=int(n_kv_heads),
        head_dim=hd, n_prelude=int(n_prelude), n_core=int(n_core), n_coda=int(n_coda),
        default_loops=int(default_loops), max_loops=int(max_loops), context_window=int(context_window),
        rope_theta=rope_theta, qk_norm=bool(flags & (1 << 4)),
        untied_loop_norms=bool(flags & (1 << 5)), learned_loop_alpha=bool(flags & (1 << 6)),
    )
    return sd, parsed_cfg


def upcycle_state_dict_depth(model: nn.Module, src_sd: dict) -> tuple[int, int, int, int]:
    """Depth-stacks a smaller same-width state_dict into `model`, zero-initializing duplicated wo/wd."""
    dst_sd = model.state_dict()
    for check_key in ("embed.weight", "prelude.0.wq.weight", "prelude.0.wk.weight", "prelude.0.wg.weight"):
        if check_key in src_sd and check_key in dst_sd and src_sd[check_key].shape != dst_sd[check_key].shape:
            raise ValueError(
                f"upcycle width mismatch on {check_key}: "
                f"source {tuple(src_sd[check_key].shape)} != target {tuple(dst_sd[check_key].shape)}"
            )
    src_core_indices = sorted({
        int(k.split(".")[1]) for k in src_sd.keys() if k.startswith("core.") and k.split(".")[1].isdigit()
    })
    src_n_core = len(src_core_indices)
    dst_n_core = len(model.core)
    copied, dup_zeroed = 0, 0
    for k, v in dst_sd.items():
        if not k.startswith("core.") and k in src_sd and src_sd[k].shape == v.shape:
            dst_sd[k] = src_sd[k].to(v.dtype).clone()
            copied += 1
    seen_src = set()
    if src_n_core > 0:
        for dst_i in range(dst_n_core):
            src_i = (dst_i * src_n_core) // dst_n_core
            is_dup = src_i in seen_src
            seen_src.add(src_i)
            src_prefix = f"core.{src_i}."
            dst_prefix = f"core.{dst_i}."
            for k, v in dst_sd.items():
                if k.startswith(dst_prefix):
                    src_k = src_prefix + k[len(dst_prefix):]
                    if src_k in src_sd and src_sd[src_k].shape == v.shape:
                        t = src_sd[src_k].to(v.dtype).clone()
                        if is_dup and (k.endswith(".wo.weight") or k.endswith(".wd.weight")):
                            t.zero_()
                            dup_zeroed += 1
                        dst_sd[k] = t
                        copied += 1
    model.load_state_dict(dst_sd, strict=False)
    return copied, src_n_core, dst_n_core, dup_zeroed


@torch.no_grad()
def eval_val_loss_fixed(model, val_batches: list, cfg: dict, device, amp_dtype, q8_embed: bool = False):
    """Token-weighted CE over a fixed holdout validation set."""
    model.eval()
    total_ce_sum = 0.0
    total_tok_weight = 0.0
    total_jepa_sum = 0.0
    total_jepa_weight = 0.0
    for toks, masks in val_batches:
        toks = toks.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        x_in = toks[:, :-1]
        y_tgt = toks[:, 1:]
        y_msk = masks[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, h = model(x_in, return_hidden=True, q8_embed=q8_embed)
            ce_per_tok = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y_tgt.reshape(-1), reduction="none")
            w_flat = y_msk.reshape(-1)
            total_ce_sum += float((ce_per_tok * w_flat).sum().item())
            total_tok_weight += float(w_flat.sum().item())
            if model.enable_jepa and h.size(1) > 2:
                pred_h = model.jepa_pred(h[:, :-1, :])
                target_h = h[:, 1:, :].detach()
                cos_sim = F.cosine_similarity(pred_h.float(), target_h.float(), dim=-1)
                jepa_msk = y_msk[:, 1:]
                total_jepa_sum += float(((1.0 - cos_sim) * jepa_msk).sum().item())
                total_jepa_weight += float(jepa_msk.sum().item())
    model.train()
    ce = total_ce_sum / max(total_tok_weight, 1.0)
    jepa = total_jepa_sum / max(total_jepa_weight, 1.0) if total_jepa_weight > 0.0 else 0.0
    return ce, jepa


class StreamingPackedDataset:
    """Packs streaming HuggingFace datasets into exact (seq_len,) token & mask tensors."""

    BANNED_PHRASES = (
        "as an ai language model",
        "language model",
        "personal preferences",
        "personal experiences",
        "ai assistant",
        "don't have programming experience",
        "here's a revised version",
        "imagine a complex sentence",
        "<tool_call>",
    )

    def __init__(
        self,
        seq_len: int,
        stage: str,
        trie: CompactTrie,
        data_dir: Path,
        replay_ratio: float = 0.25,
        split: str = "train",
        seed_offset: int = 0,
        stream_skip: int = 0,
    ):
        try:
            from datasets import load_dataset
        except ImportError as exc:
            raise RuntimeError("Please install HuggingFace `datasets`: pip install -q datasets") from exc

        self.seq_len = seq_len
        self.stage = stage
        self.trie = trie
        self.data_dir = data_dir
        self.replay_ratio = replay_ratio
        self.split = split
        self.seed_offset = seed_offset
        self.stream_skip = max(0, int(stream_skip))
        self._load_dataset = load_dataset
        self._fw_iter = None
        self._st_iter = None
        self._local_convs = []
        self._local_idx = 0
        self._fw_tok_buf = []
        self._fw_msk_buf = []
        self._st_tok_buf = []
        self._st_msk_buf = []
        self._seq_counter = 0
        self._sft_mix_counter = 0

        self._math_iters = []
        self._code_iters = []
        self._logic_iters = []
        self._spec_idx = 0

        if stage == "sft":
            for fname in ("databricks-dolly-15k.jsonl", "openassistant_best_replies_train.jsonl"):
                download_if_missing(fname, DATASET_URLS[fname], data_dir / fname)
            self._load_local_sft_convs()
        elif stage == "math":
            self._init_math_streams()
        elif stage == "code":
            self._init_code_streams()
        elif stage == "logic":
            self._init_logic_streams()

    def _is_clean(self, text: str) -> bool:
        low = text.lower()
        return not any(p in low for p in self.BANNED_PHRASES)

    def _load_local_sft_convs(self):
        convs = []
        p = self.data_dir / "databricks-dolly-15k.jsonl"
        if p.exists():
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    inst = obj.get("instruction", "").strip()
                    ctx = obj.get("context", "").strip()
                    resp = obj.get("response", "").strip()
                    user = f"{inst}\n\n{ctx}" if ctx else inst
                    if user and resp and self._is_clean(resp):
                        convs.append([(user, resp)])
        p = self.data_dir / "openassistant_best_replies_train.jsonl"
        if p.exists():
            with p.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if not line.strip():
                        continue
                    text = json.loads(line).get("text", "")
                    turns = []
                    ok = True
                    for chunk in text.split("### Human:"):
                        if "### Assistant:" in chunk:
                            u, a = chunk.split("### Assistant:", 1)
                            u, a = u.strip(), a.strip()
                            if not self._is_clean(a):
                                ok = False
                                break
                            if u and a:
                                turns.append((u, a))
                    if ok and turns:
                        convs.append(turns)
        if self.split == "val":
            convs = [c for i, c in enumerate(convs) if i % 20 == 0]
            syn_n = 250
        else:
            convs = [c for i, c in enumerate(convs) if i % 20 != 0]
            syn_n = 3000
        self._sft_buckets = {
            "general": convs,
            "memory": self._build_synthetic_recall_convs(syn_n),
            "math": self._build_synthetic_tool_convs(syn_n)
            + self._build_synthetic_multiturn_chained_convs(min(syn_n, 2500))
            + self._build_synthetic_cross_turn_inference_convs(min(syn_n, 2500)),
            "logic": self._build_synthetic_logic_routing_convs(min(syn_n, 2000)),
            "code": self._build_synthetic_code_routing_convs(min(syn_n, 1000)),
        }
        rng = np.random.default_rng(20261222 + self.seed_offset)
        for bk, items in self._sft_buckets.items():
            if items:
                order = rng.permutation(len(items))
                self._sft_buckets[bk] = [items[i] for i in order]
        self._sft_bucket_idx = {bk: 0 for bk in self._sft_buckets}
        self._local_convs = [c for items in self._sft_buckets.values() for c in items]
        print(
            f"  [sft-mix:{self.split}] buckets: "
            + ", ".join(f"{k}={len(v)}" for k, v in self._sft_buckets.items()),
            flush=True,
        )

    def _build_synthetic_recall_convs(self, n_convs: int = 2000):
        rng = np.random.default_rng(20261223 + self.seed_offset)
        # Disjoint train/val name & attribute pools — zero fixed project tuples, zero hardcoded leaks!
        if self.split == "val":
            names = ["Aoi", "Bram", "Cora", "Dante", "Esme", "Gemma", "Ines", "Leif", "Maren", "Orla", "Rhea", "Vance"]
            cities = ["Oslo", "Zurich", "Kyoto", "Montreal", "Perth", "Ghent"]
            hobbies = ["ceramics", "archery", "origami", "kayaking", "woodworking", "stargazing"]
            pets = ["a calico cat", "a corgi", "a cockatiel", "a tortoise", "a greyhound"]
            foods = ["ramen", "falafel", "bibimbap", "focaccia", "ceviche"]
            langs = ["Rust", "Python", "C", "Go", "Zig", "TypeScript"]
            proj_nouns = ["ledger", "indexer", "parser", "viewer", "planner", "linter"]
            proj_adjs = ["compact", "local", "offline", "typed", "fast", "minimal"]
        else:
            names = [
                "Alice", "Bruno", "Chloe", "Devon", "Elena", "Felix", "Grace", "Hana",
                "Ivan", "Juno", "Luna", "Marco", "Nadia", "Omar", "Priya", "Quinn",
                "Rina", "Soren", "Tessa", "Uma", "Victor", "Wendy", "Xavier", "Yuki",
                "Zara", "Liam", "Maya", "Noah", "Sora", "Kira", "Theo", "Mina",
                "Hannah", "Daniel", "Sofia", "Mateo", "Owen", "Nora", "Leo", "Aria",
            ]
            cities = ["Seattle", "Denver", "Boston", "Austin", "Portland", "Chicago", "Dublin", "Prague", "Vienna", "Osaka"]
            hobbies = ["cycling", "baking", "chess", "sketching", "hiking", "gardening", "photography", "swimming"]
            pets = ["a tabby cat", "a beagle", "a goldfish", "a rabbit", "a husky", "a parakeet"]
            foods = ["udon", "tacos", "risotto", "dumplings", "pho", "gnocchi", "curries", "pancakes"]
            langs = ["Rust", "Python", "C++", "TypeScript", "C", "Go", "Swift", "Java"]
            proj_nouns = ["tracker", "scheduler", "logger", "compressor", "organizer", "monitor", "calculator", "converter"]
            proj_adjs = ["lightweight", "simple", "portable", "command-line", "desktop", "embedded", "small", "modular"]
        cs_qa = [
            ("What is a hash map?", "A hash map maps keys to values via a hash function for O(1) average lookup."),
            ("What is a ring buffer?", "A ring buffer is a fixed-size circular queue that reuses memory at wraparound."),
            ("What is a mutex?", "A mutex ensures only one thread accesses a shared resource at a time."),
            ("What is the difference between a stack and a queue?", "A stack is LIFO while a queue is FIFO."),
        ]
        convs = []
        for i in range(n_convs):
            name = str(names[int(rng.integers(0, len(names)))])
            r = int(rng.integers(0, 100))
            cs_q, cs_a = cs_qa[int(rng.integers(0, len(cs_qa)))]
            if r < 20:
                # 20% Name only
                turns = [
                    (f"Hi, my name is {name}.", f"Hi {name}! Nice to meet you. How can I help?"),
                    (cs_q, cs_a),
                    ("What is my name?", f"Your name is {name}."),
                ]
            elif r < 40:
                # 20% Name + programming language preference (NO invented project!)
                lang = str(langs[int(rng.integers(0, len(langs)))])
                turns = [
                    (f"Hi, I'm {name} and I prefer coding in {lang}.", f"Hi {name}! {lang} is a solid choice. What can I help with?"),
                    (cs_q, cs_a),
                    ("Do you remember my name and favorite language?", f"Yes, your name is {name} and you prefer {lang}."),
                ]
            elif r < 65:
                # 25% Name + arbitrary personal attributes (city, hobby, pet, food)
                city = str(cities[int(rng.integers(0, len(cities)))])
                hobby = str(hobbies[int(rng.integers(0, len(hobbies)))])
                pet = str(pets[int(rng.integers(0, len(pets)))])
                food = str(foods[int(rng.integers(0, len(foods)))])
                if i % 2 == 0:
                    turns = [
                        (f"I'm {name}, I live in {city}, and I enjoy {hobby}.", f"Nice to meet you, {name}! {city} and {hobby} sound great."),
                        (cs_q, cs_a),
                        ("Where do I live and what is my hobby?", f"You live in {city} and enjoy {hobby}."),
                    ]
                else:
                    turns = [
                        (f"My name is {name}. I have {pet} and my favorite food is {food}.", f"Hi {name}! That's awesome — {pet} and {food} are great."),
                        (cs_q, cs_a),
                        ("What pet do I have and what food do I like?", f"You have {pet} and your favorite food is {food}."),
                    ]
            elif r < 85:
                # 20% Name + independently sampled project (NOT fixed tuples!)
                adj = str(proj_adjs[int(rng.integers(0, len(proj_adjs)))])
                noun = str(proj_nouns[int(rng.integers(0, len(proj_nouns)))])
                lang = str(langs[int(rng.integers(0, len(langs)))])
                proj_desc = f"a {adj} {noun}"
                turns = [
                    (f"Hi! I'm {name}, and I'm building {proj_desc} in {lang}.", f"Hi {name}! Building {proj_desc} in {lang} sounds useful. How can I help?"),
                    (cs_q, cs_a),
                    ("Wait, do you remember my name and what I'm building?", f"Yes, your name is {name} and you're building {proj_desc} in {lang}."),
                ]
            else:
                # 15% Corrections & missing-attribute refusals
                lang = str(langs[int(rng.integers(0, len(langs)))])
                if i % 2 == 0:
                    turns = [
                        (f"Hi, I'm {name} and I mostly write {lang}.", f"Hi {name}! Good to know you write {lang}."),
                        ("What project am I working on?", "You haven't mentioned a project yet."),
                    ]
                else:
                    city1 = str(cities[int(rng.integers(0, len(cities)))])
                    city2 = str(cities[int(rng.integers(0, len(cities)))])
                    while city2 == city1:
                        city2 = str(cities[int(rng.integers(0, len(cities)))])
                    turns = [
                        (f"I'm {name} and I live in {city1}.", f"Hi {name}! Got it, you live in {city1}."),
                        (f"Actually, I just moved to {city2}.", f"Thanks for the update, {name} — I've noted that you now live in {city2}."),
                        ("Where do I live now?", f"You live in {city2}."),
                    ]
            convs.append(turns)
        return convs

    def _build_synthetic_multiturn_chained_convs(self, n_convs: int = 2500):
        rng = np.random.default_rng(20261227 + self.seed_offset)
        names = (
            ["Aoi", "Bram", "Cora", "Dante", "Esme", "Leif", "Maren", "Orla"]
            if self.split == "val"
            else ["Hannah", "Daniel", "Sofia", "Mateo", "Owen", "Nora", "Leo", "Aria", "Caleb", "Mila", "Ethan", "Ruby", "Sam", "Iris", "Jude", "Eva"]
        )
        langs = ["Rust", "Python", "C++", "TypeScript", "C", "Go"]
        code_pairs = [
            ("Write a Python function count_vowels(s) to count vowels in a string.", "```python\ndef count_vowels(s: str) -> int:\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n```"),
            ("Write a Rust function find_max(nums: &[i32]) -> Option<i32> to find the maximum element.", "```rust\nfn find_max(nums: &[i32]) -> Option<i32> {\n    nums.iter().copied().max()\n}\n```"),
            ("Write a C function sum_array(const int *arr, int n) to sum all elements.", "```c\nint sum_array(const int *arr, int n) {\n    int total = 0;\n    for (int i = 0; i < n; ++i) total += arr[i];\n    return total;\n}\n```"),
            ("Write a Python function is_prime(n) to check if n is prime.", "```python\ndef is_prime(n: int) -> bool:\n    if n < 2: return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0: return False\n    return True\n```"),
        ]
        convs = []
        for i in range(n_convs):
            name = str(names[int(rng.integers(0, len(names)))])
            lang = str(langs[int(rng.integers(0, len(langs)))])
            a2, b2 = int(rng.integers(11, 100)), int(rng.integers(4, 99))
            expr2 = f"{a2} * {b2}"
            ans2 = a2 * b2

            # Compound $ans expressions matching Rust's 6-decimal fmt_num:
            # 30% single-op, 25% sub/add then div, 20% mul then add/sub, 20% add/sub then mul, 5% 3-op
            r = int(rng.integers(0, 100))
            if r < 30:
                op_k = int(rng.integers(0, 4))
                if op_k == 0:
                    k = int(rng.integers(2, 21))
                    carry_q = f"Now divide that result by {k}."
                    carry_expr = f"$ans / {k}"
                    carry_val = ans2 / k
                elif op_k == 1:
                    k = int(rng.integers(5, 95))
                    carry_q = f"Now subtract {k} from that result."
                    carry_expr = f"$ans - {k}"
                    carry_val = ans2 - k
                elif op_k == 2:
                    k = int(rng.integers(5, 95))
                    carry_q = f"Now add {k} to that result."
                    carry_expr = f"$ans + {k}"
                    carry_val = ans2 + k
                else:
                    k = int(rng.integers(2, 12))
                    carry_q = f"Now multiply that result by {k}."
                    carry_expr = f"$ans * {k}"
                    carry_val = ans2 * k
            elif r < 55:
                k1 = int(rng.integers(10, 150))
                k2 = int(rng.integers(2, 21))
                if r % 2 == 0:
                    carry_q = f"Now subtract {k1} from that result and divide by {k2}."
                    carry_expr = f"($ans - {k1}) / {k2}"
                    carry_val = (ans2 - k1) / k2
                else:
                    carry_q = f"Now add {k1} to that result and divide by {k2}."
                    carry_expr = f"($ans + {k1}) / {k2}"
                    carry_val = (ans2 + k1) / k2
            elif r < 75:
                k1 = int(rng.integers(2, 9))
                k2 = int(rng.integers(3, 50))
                if r % 2 == 0:
                    carry_q = f"Multiply that result by {k1} and add {k2}."
                    carry_expr = f"$ans * {k1} + {k2}"
                    carry_val = ans2 * k1 + k2
                else:
                    carry_q = f"Multiply that result by {k1} and subtract {k2}."
                    carry_expr = f"$ans * {k1} - {k2}"
                    carry_val = ans2 * k1 - k2
            elif r < 95:
                k1 = int(rng.integers(3, 40))
                k2 = int(rng.integers(2, 12))
                if r % 2 == 0:
                    carry_q = f"Add {k1} to that result, then multiply by {k2}."
                    carry_expr = f"($ans + {k1}) * {k2}"
                    carry_val = (ans2 + k1) * k2
                else:
                    carry_q = f"Subtract {k1} from that result, then multiply by {k2}."
                    carry_expr = f"($ans - {k1}) * {k2}"
                    carry_val = (ans2 - k1) * k2
            else:
                k1 = int(rng.integers(2, 6))
                k2 = int(rng.integers(4, 30))
                k3 = int(rng.integers(2, 12))
                carry_q = f"Double or scale that by {k1}, subtract {k2}, and divide by {k3}."
                carry_expr = f"($ans * {k1} - {k2}) / {k3}"
                carry_val = (ans2 * k1 - k2) / k3
            carry_str = fmt_num(carry_val)

            a4, x4, b4 = int(rng.integers(2, 15)), int(rng.integers(2, 30)), int(rng.integers(3, 40))
            c4 = a4 * x4 + b4
            q4 = f"Solve {a4}x + {b4} = {c4}" if i % 2 == 0 else f"Solve {a4}x + {b4} = {c4} for x."
            call4 = f"solve: {a4}x + {b4} = {c4}"
            q5, code5 = code_pairs[i % len(code_pairs)]
            turns = [
                (f"Hi! My name is {name} and I like {lang}.", f"Hi {name}! {lang} is great. How can I help?"),
                (f"What is {expr2}?", f"<|call:math|>{expr2}<|end|><|result:math|>{ans2}<|end|>The result of {expr2} is {ans2}."),
                (carry_q, f"<|call:math|>{carry_expr}<|end|><|result:math|>{carry_str}<|end|>The result is {carry_str}."),
                (q4, f"<|call:math|>{call4}<|end|><|result:math|>x = {x4}<|end|>Solving gives x = {x4}."),
                (q5, f"<|call:code|>{q5}<|end|><|result:code|>{code5}<|end|>Here is the implementation:\n{code5}"),
                ("What was my name and favorite language?", f"Your name is {name}, and you like {lang}."),
            ]
            convs.append(turns)
        return convs

    def _build_synthetic_cross_turn_inference_convs(self, n_convs: int = 2500):
        rng = np.random.default_rng(20261228 + self.seed_offset)
        # Independently sampled names, drinks, and allergen->snack pairs (no coupled tuples!)
        fnames = (
            ["Aoi", "Bram", "Cora", "Dante", "Esme", "Leif"]
            if self.split == "val"
            else ["Yuki", "Marco", "Nadia", "Devon", "Priya", "Soren", "Tessa", "Omar", "Rina", "Felix", "Kai", "Mina"]
        )
        drinks = ["green tea", "espresso", "chamomile tea", "iced coffee", "mango lassi", "hot chocolate", "matcha latte", "mint tea", "lemonade", "apple cider"]
        allergen_snacks = [
            ("peanuts", ["a peanut butter cookie", "peanut noodles", "a satay skewer"]),
            ("shellfish", ["shrimp pasta", "crab cake", "lobster bisque", "shrimp dumplings"]),
            ("dairy", ["a cheese croissant", "a butter scone", "a cream tart"]),
            ("tree nuts", ["an almond tart", "a walnut brownie", "pistachio gelato"]),
            ("wheat", ["a wheat bagel", "sourdough toast", "an udon bowl"]),
            ("sesame", ["a sesame bun", "a tahini wrap", "a halva bar"]),
            ("eggs", ["an egg custard", "a brioche bun", "a mayo sandwich"]),
            ("soy", ["a soy milk latte", "tofu stirfry", "miso soup"]),
        ]
        items = [
            ("packs", "pencils", "cases"),
            ("packs", "stickers", "albums"),
            ("boxes", "muffins", "trays"),
            ("crates", "apples", "baskets"),
            ("bags", "marbles", "jars"),
            ("stacks", "cards", "decks"),
            ("bundles", "notebooks", "folders"),
        ]
        convs = []
        for i in range(n_convs):
            if i % 2 == 0:
                pack_w, item_w, cont_w = items[int(rng.integers(0, len(items)))]
                for _ in range(16):
                    packs = int(rng.integers(3, 15))
                    per_pack = int(rng.integers(8, 35))
                    conts = int(rng.integers(2, 21))
                    total = packs * per_pack
                    max_q = (total - 2) // conts
                    if max_q < 2:
                        continue
                    per_cont = int(rng.integers(2, max_q + 1))
                    rem = per_cont * conts
                    given = total - rem
                    if given > 0 and len({packs, per_pack, given, conts}) == 4:
                        break
                sub_phrasings = [
                    f"I give {given} to my friend. How many are left?",
                    f"I gave away {given} {item_w}. How many are left?",
                    f"I handed out {given} {item_w}. How many are left?",
                    f"I gave {given} {item_w} away. How many are left?",
                ]
                sub_q = sub_phrasings[int(rng.integers(0, 4))]
                turns = [
                    (f"I have {packs} {pack_w} of {per_pack} {item_w}.", f"Got it — you have {packs} {pack_w} of {per_pack} {item_w}."),
                    (sub_q, f"<|call:math|>{packs} * {per_pack} - {given}<|end|><|result:math|>{rem}<|end|>You have {rem} {item_w} left."),
                    (f"If I split those equally into {conts} {cont_w}, how many per {cont_w.rstrip('s')}?", f"<|call:math|>$ans / {conts}<|end|><|result:math|>{per_cont}<|end|>There are {per_cont} {item_w} per {cont_w.rstrip('s')}."),
                ]
            else:
                fname = str(fnames[int(rng.integers(0, len(fnames)))])
                drink = str(drinks[int(rng.integers(0, len(drinks)))])
                allergy, snacks = allergen_snacks[int(rng.integers(0, len(allergen_snacks)))]
                snack = str(snacks[int(rng.integers(0, len(snacks)))])
                turns = [
                    (f"My friend {fname} loves {drink} and is allergic to {allergy}.", f"Good to know! I'll remember that {fname} loves {drink} and is allergic to {allergy}."),
                    ("We are going to a cafe. What drink should I order for them?", f"You should order {drink} for {fname}."),
                    (f"Should I get them {snack}?", f"No, {fname} is allergic to {allergy}, so avoid {snack}."),
                ]
            convs.append(turns)
        return convs

    def _build_synthetic_logic_routing_convs(self, n_convs: int = 2000):
        """50% positive <|call:logic|> routing + 50% hard negatives that must NOT call logic."""
        rng = np.random.default_rng(20261232 + self.seed_offset)
        people = (
            ["Aoi", "Bram", "Cora", "Dante", "Leif", "Maren"]
            if self.split == "val"
            else ["Ren", "Sora", "Yuki", "Kai", "Hana", "Marco", "Nadia", "Priya", "Owen", "Tessa", "Liam", "Zara"]
        )
        entities = (
            ["birch", "falcon", "quartz", "europa", "node_x", "cedar"]
            if self.split == "val"
            else ["Socrates", "Pingu", "Tweety", "Rex", "oak", "pine", "sparrow", "copper", "mars", "alpha", "server_a"]
        )
        hard_negatives = [
            ("If my Linux server runs out of disk space, how do I find large files?", "Run `du -sh * | sort -h` or `find / -size +100M` to locate the largest directories and files."),
            ("Suppose I want to learn Rust this weekend — where should I start?", "Start with The Rust Programming Language book (chapters 1–4) and practice ownership with small CLI exercises."),
            ("If a Python function returns None unexpectedly, what usually causes it?", "A missing `return` statement or an early bare `return` along one of the branches."),
            ("If it rains tomorrow, should I bring an umbrella?", "Yes, bringing an umbrella or a waterproof jacket is a sensible precaution."),
            ("Suppose I have a slow SQL query; what should I check first?", "Run `EXPLAIN ANALYZE` to check for full table scans and missing indexes on filter/join columns."),
            ("If I accidentally commit a file in git, how can I unstage it?", "Use `git reset HEAD~1` (keeping your working changes) or `git restore --staged <file>` before committing."),
        ]
        convs = []
        for i in range(n_convs):
            if i % 2 == 0:
                # Positive <|call:logic|> routing (forward raw natural language, summarize VERDICT)
                pat = (i // 2) % 4
                if pat == 0:
                    p = str(people[int(rng.integers(0, len(people)))])
                    q = f"{p} is allergic to shellfish. The shrimp dumplings contain shrimp. Can {p} eat shrimp dumplings?"
                    res = f"VERDICT=NO | PROOF: allergic({p.lower()}, shellfish), contains(shrimp_dumplings, shrimp)"
                    ans = f"<|call:logic|>{q}<|end|><|result:logic|>{res}<|end|>No, {p} cannot eat shrimp dumplings because they contain shrimp (shellfish)."
                elif pat == 1:
                    e = str(entities[int(rng.integers(0, len(entities)))])
                    q = f"All conifers are evergreen. {e} is a conifer. Is {e} evergreen?"
                    res = f"VERDICT=YES | PROOF: conifer({e.lower()}) -> evergreen({e.lower()})"
                    ans = f"<|call:logic|>{q}<|end|><|result:logic|>{res}<|end|>Yes, {e} is evergreen."
                elif pat == 2:
                    e = str(entities[int(rng.integers(0, len(entities)))])
                    q = f"If something is a bird, it is feathered. {e} is not feathered. Is {e} a bird?"
                    res = f"VERDICT=NO | PROOF: modus_tollens(!feathered({e.lower()}))"
                    ans = f"<|call:logic|>{q}<|end|><|result:logic|>{res}<|end|>No, by Modus Tollens {e} is not a bird."
                else:
                    e = str(entities[int(rng.integers(0, len(entities)))])
                    q = f"We only know {e} is tall. Can we conclude {e} is fast?"
                    res = f"VERDICT=UNKNOWN | PROOF: open_world(fast({e.lower()}))"
                    ans = f"<|call:logic|>{q}<|end|><|result:logic|>{res}<|end|>Unknown — there is not enough information to conclude whether {e} is fast."
                convs.append([(q, ans)])
            else:
                # Hard negative: MUST NOT emit <|call:logic|>
                hq, ha = hard_negatives[int(rng.integers(0, len(hard_negatives)))]
                convs.append([(hq, ha)])
        return convs

    def _build_synthetic_code_routing_convs(self, n_convs: int = 1000):
        rng = np.random.default_rng(20261233 + self.seed_offset)
        pairs = [
            ("Write a Python function reverse_string(s) to reverse a string.", "```python\ndef reverse_string(s: str) -> str:\n    return s[::-1]\n```"),
            ("Write a Rust function is_even(n: i64) -> bool.", "```rust\nfn is_even(n: i64) -> bool {\n    n % 2 == 0\n}\n```"),
            ("Write a C function max_int(int a, int b) to return the larger integer.", "```c\nint max_int(int a, int b) {\n    return a > b ? a : b;\n}\n```"),
            ("Write a Python function sum_even(nums) to sum even numbers in a list.", "```python\ndef sum_even(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)\n```"),
        ]
        convs = []
        for _ in range(n_convs):
            q, code = pairs[int(rng.integers(0, len(pairs)))]
            convs.append([(q, f"<|call:code|>{q}<|end|><|result:code|>{code}<|end|>")])
        return convs

    def _build_synthetic_tool_convs(self, n_convs: int = 3000):
        rng = np.random.default_rng(20261224)
        arith_stems = [
            "What is {expr}?",
            "Compute {expr}.",
            "Calculate {expr}.",
            "Evaluate {expr}.",
            "Can you compute {expr} for me?",
        ]
        solve_stems = [
            "Solve {a}x + {b} = {c} for x.",
            "Can you solve {a}x + {b} = {c} for x?",
            "What is x if {a}x + {b} = {c}?",
            "Find x: {a}x + {b} = {c}.",
            "Solve {a}x - {b} = {c} for x.",
        ]
        code_tasks = [
            ("Write a Python function to check if a string is a palindrome.", "```python\ndef is_palindrome(s: str) -> bool:\n    return s == s[::-1]\n```"),
            ("Write a Python function to sum all even numbers in a list.", "```python\ndef sum_even(nums: list[int]) -> int:\n    return sum(x for x in nums if x % 2 == 0)\n```"),
            ("Write a Rust function to check if an integer n is even.", "```rust\nfn is_even(n: i64) -> bool {\n    n % 2 == 0\n}\n```"),
            ("Write a Rust function to find the maximum value in a slice of i32.", "```rust\nfn max_val(nums: &[i32]) -> Option<i32> {\n    nums.iter().copied().max()\n}\n```"),
            ("Write a Rust function to clamp x between lo and hi.", "```rust\nfn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {\n    x.max(lo).min(hi)\n}\n```"),
            ("Write a C function to compute the maximum of two ints.", "```c\nint max_int(int a, int b) {\n    return a > b ? a : b;\n}\n```"),
            ("Write a C function to compute the factorial of n.", "```c\nlong long factorial(int n) {\n    long long r = 1;\n    for (int i = 2; i <= n; ++i) r *= i;\n    return r;\n}\n```"),
        ]
        convs = []
        for i in range(n_convs):
            kind = i % 5
            if kind == 0:
                a = int(rng.integers(12, 950))
                b = int(rng.integers(3, 450))
                op = ["+", "-", "*"][i % 3]
                if op == "-" and b > a:
                    a, b = b, a
                expr = f"{a} {op} {b}"
                ans = (a + b) if op == "+" else ((a - b) if op == "-" else (a * b))
                q = f"What is {expr}?"
                turns = [
                    (q, f"<|call:math|>{expr}<|end|><|result:math|>{ans}<|end|>The result of {expr} is {ans}."),
                ]
            elif kind == 1:
                a = int(rng.integers(12, 95))
                b = int(rng.integers(3, 29))
                c = int(rng.integers(5, 80))
                if i % 10 == 1:
                    expr = f"({a} + {b}) * {c}"
                    ans = (a + b) * c
                else:
                    expr = f"{a} * {b} + {c}"
                    ans = a * b + c
                q = arith_stems[int(rng.integers(0, len(arith_stems)))].format(expr=expr)
                turns = [
                    (q, f"<|call:math|>{expr}<|end|><|result:math|>{ans}<|end|>The result of {expr} is {ans}."),
                    ("Thanks! What is a prime number?", "A prime number is an integer greater than 1 that has no positive divisors other than 1 and itself."),
                ]
            elif kind == 2:
                a = int(rng.integers(2, 12))
                x = int(rng.integers(2, 25))
                b = int(rng.integers(1, 30))
                if i % 10 == 2:
                    c = a * x - b
                    q = f"Solve {a}x - {b} = {c} for x."
                else:
                    c = a * x + b
                    q = solve_stems[int(rng.integers(0, 4))].format(a=a, b=b, c=c)
                turns = [
                    (q, f"<|call:math|>{q}<|end|><|result:math|>x = {x}<|end|>Solving gives x = {x}."),
                ]
            elif kind == 3:
                sub = i % 3
                if sub == 0:
                    a = int(rng.integers(24, 120))
                    b = int(rng.integers(4, 24))
                    c = int(rng.integers(2, 9))
                    q = f"A library has {a} books, lends out {b}, and splits the rest equally across {c} shelves. How many books per shelf?"
                    ans = (a - b) / c
                elif sub == 1:
                    qty = int(rng.integers(2, 18))
                    price = int(rng.integers(3, 45))
                    ship = int(rng.integers(2, 15))
                    q = f"A customer buys {qty} notebooks at ${price} each plus ${ship} shipping. What is the total cost?"
                    ans = qty * price + ship
                else:
                    a = int(rng.integers(10, 60))
                    b = int(rng.integers(2, 9))
                    c = int(rng.integers(2, 8))
                    q = f"A baker makes {a} muffins, sells {b}, and packs the rest into boxes of {c}. How many boxes?"
                    ans = (a - b) / c
                ans_s = str(int(ans)) if ans == int(ans) else f"{ans:.2f}"
                turns = [
                    (q, f"<|call:math|>{q}<|end|><|result:math|>{ans_s}<|end|>The answer is {ans_s}."),
                ]
            else:
                q, code = code_tasks[int(rng.integers(0, len(code_tasks)))]
                turns = [
                    (q, f"<|call:code|>{q}<|end|><|result:code|>{code}<|end|>Here is the implementation:\n{code}"),
                    ("Thanks, have a great day!", "You're welcome! Have a great day!"),
                ]
            convs.append(turns)
        return convs

    def _init_math_streams(self):
        rng = np.random.default_rng(20261225 + self.seed_offset)
        is_val = (self.split == "val")
        # Independent semantic role pools (zero i % 7 modulo collisions!)
        actors = (
            ["orchard", "warehouse", "workshop", "studio", "roastery"]
            if is_val
            else ["farm", "bakery", "shop", "factory", "market", "garden", "kitchen", "depot"]
        )
        items = (
            ["pears", "loaves", "candles", "tiles", "folders", "bottles"]
            if is_val
            else ["apples", "muffins", "cookies", "books", "pencils", "oranges", "jars", "cupcakes", "stickers", "donuts"]
        )
        containers = (
            ["cartons", "bins", "sacks", "packs"]
            if is_val
            else ["crates", "boxes", "baskets", "trays", "bags", "cases"]
        )
        v_make = ["harvests", "makes", "bakes", "produces", "collects", "prepares"]
        v_rem = ["sells", "ships", "gives away", "delivers", "donates"]
        v_pack = ["packs", "stacks", "splits", "divides", "sorts"]

        def sg(w: str) -> str:
            return w[:-2] if w.endswith("xes") else (w[:-1] if w.endswith("s") else w)

        n_total = 1200 if is_val else 20000
        gsm_convs = []
        # 20% verified GSM8K expression extraction (graceful fallback to procedural if offline)
        try:
            ds = self._load_dataset("openai/gsm8k", name="main", split="test" if is_val else "train", streaming=True)
            import re
            for row in ds:
                if len(gsm_convs) >= n_total // 5:
                    break
                q = (row.get("question") or "").strip()
                ans_raw = (row.get("answer") or "").strip()
                if "####" not in ans_raw:
                    continue
                target_str = ans_raw.split("####")[-1].strip().replace(",", "")
                try:
                    target_val = float(target_str)
                except ValueError:
                    continue
                steps = re.findall(r"<<([^<>]+)>>", ans_raw)
                if not steps or len(steps) > 4:
                    continue
                expr_map = {}
                final_expr = None
                ok = True
                for st in steps:
                    if "=" not in st:
                        ok = False; break
                    lhs, rhs = st.split("=", 1)
                    lhs, rhs = lhs.strip(), rhs.strip().replace(",", "")
                    if not re.fullmatch(r"[0-9+\-*/().\s]+", lhs):
                        ok = False; break
                    # Substitute previously computed intermediate values
                    for prev_val, prev_expr in expr_map.items():
                        lhs = re.sub(rf"(?<![0-9.]){re.escape(prev_val)}(?![0-9.])", f"({prev_expr})", lhs)
                    expr_map[rhs] = lhs
                    final_expr = lhs
                if ok and final_expr and len(final_expr) <= 80:
                    try:
                        ev = float(eval(final_expr, {"__builtins__": {}}, {}))
                        if abs(ev - target_val) < 1e-6:
                            gsm_convs.append([(q, final_expr)])
                    except Exception:
                        pass
        except Exception:
            pass
        self._local_convs.extend(gsm_convs)

        rem_n = n_total - len(gsm_convs)
        for _ in range(rem_n):
            r = int(rng.integers(0, 100))
            actor = str(actors[int(rng.integers(0, len(actors)))])
            item = str(items[int(rng.integers(0, len(items)))])
            cont = str(containers[int(rng.integers(0, len(containers)))])
            vm = str(v_make[int(rng.integers(0, len(v_make)))])
            vr = str(v_rem[int(rng.integers(0, len(v_rem)))])
            vp = str(v_pack[int(rng.integers(0, len(v_pack)))])

            if r < 35:
                # 2-op procedural stories: a*b - c, (a - b) / c (up to 999), a*b + c, a/b + c
                sub = int(rng.integers(0, 4))
                if sub == 0:
                    a, b = int(rng.integers(3, 25)), int(rng.integers(6, 40))
                    c = int(rng.integers(2, max(3, a * b - 2)))
                    q = f"A {actor} {vm} {a} {cont} of {b} {item} and {vr} {c} {item}. How many {item} remain?"
                    expr = f"{a} * {b} - {c}"
                elif sub == 1:
                    c = int(rng.integers(2, 26))
                    q_ans = int(rng.integers(3, 35))
                    b = int(rng.integers(5, 180))
                    a = min(999, q_ans * c + b)
                    if a <= b + c:
                        a = b + c * 4
                    q = f"A {actor} {vm} {a} {item}, {vr} {b}, and {vp} the rest into {c} equal {cont}. How many {item} per {sg(cont)}?"
                    expr = f"({a} - {b}) / {c}"
                elif sub == 2:
                    a, b, c = int(rng.integers(3, 20)), int(rng.integers(4, 30)), int(rng.integers(5, 120))
                    q = f"A {actor} has {a} {cont} of {b} {item}, and receives {c} more {item}. How many {item} in total?"
                    expr = f"{a} * {b} + {c}"
                else:
                    b = int(rng.integers(2, 16))
                    q_ans = int(rng.integers(4, 40))
                    a = b * q_ans
                    c = int(rng.integers(3, 50))
                    q = f"{a} {item} are divided equally among {b} {cont}, and {c} extra {item} are added to one {sg(cont)}. How many {item} are in that {sg(cont)}?"
                    expr = f"{a} / {b} + {c}"
            elif r < 65:
                # 3-op procedural stories with exact divisibility: (a*b - c)/d, (a*b + c)/d, (a - b)/c + d
                sub = int(rng.integers(0, 3))
                if sub == 0:
                    d = int(rng.integers(2, 21))
                    a, b = int(rng.integers(4, 20)), int(rng.integers(6, 30))
                    prod = a * b
                    q_ans = int(rng.integers(2, max(3, (prod - 2) // d)))
                    c = prod - q_ans * d
                    if c <= 0:
                        c = d
                        a = (q_ans * d + c) // b + 1
                    q = f"A {actor} {vm} {a} {cont} of {b} {item}, {vr} {c} {item}, and {vp} the rest equally into {d} groups. How many {item} per group?"
                    expr = f"({a} * {b} - {c}) / {d}"
                elif sub == 1:
                    d = int(rng.integers(2, 16))
                    a, b = int(rng.integers(3, 18)), int(rng.integers(4, 24))
                    rem = (a * b) % d
                    c = (d - rem) % d + d * int(rng.integers(1, 5))
                    q = f"A {actor} has {a} {cont} of {b} {item}, adds {c} more, and splits all of them into {d} equal {cont}. How many {item} per {sg(cont)}?"
                    expr = f"({a} * {b} + {c}) / {d}"
                else:
                    c = int(rng.integers(2, 20))
                    q_ans = int(rng.integers(3, 25))
                    b = int(rng.integers(5, 80))
                    a = q_ans * c + b
                    d = int(rng.integers(2, 30))
                    q = f"From {a} {item}, {b} are removed and the rest are split into {c} equal {cont}. If {d} more {item} are placed in each {sg(cont)}, how many per {sg(cont)}?"
                    expr = f"({a} - {b}) / {c} + {d}"
            elif r < 85:
                # Direct arithmetic & nested parens (including 3-digit operands)
                sub = int(rng.integers(0, 3))
                if sub == 0:
                    a, b, c = int(rng.integers(10, 400)), int(rng.integers(2, 60)), int(rng.integers(1, 200))
                    op = "+" if int(rng.integers(0, 2)) == 0 else "-"
                    expr = f"{a} * {b} {op} {c}"
                    q = f"Compute {expr}."
                elif sub == 1:
                    a, b, c = int(rng.integers(10, 250)), int(rng.integers(10, 250)), int(rng.integers(2, 30))
                    expr = f"({a} + {b}) * {c}"
                    q = f"What is {expr}?"
                else:
                    d1, d2 = int(rng.integers(40, 350)), int(rng.integers(40, 350))
                    t1, t2 = int(rng.integers(1, 8)), int(rng.integers(1, 8))
                    expr = f"({d1} + {d2}) / ({t1} + {t2})"
                    q = f"A vehicle travels {d1} km in {t1} hours and {d2} km in {t2} hours. What is the average speed?"
            else:
                # Linear equation solve: ax +/- b = c
                a, x, b = int(rng.integers(2, 18)), int(rng.integers(1, 45)), int(rng.integers(1, 60))
                if int(rng.integers(0, 2)) == 0:
                    c = a * x - b
                    expr = f"solve: {a}x - {b} = {c}"
                    q = f"Solve {a}x - {b} = {c} for x."
                else:
                    c = a * x + b
                    expr = f"solve: {a}x + {b} = {c}"
                    q = f"Solve {a}x + {b} = {c} for x."
            self._local_convs.append([(q, expr)])
        print(f"  [math-symbolic:{self.split}] generated {len(self._local_convs)} problems ({len(gsm_convs)} verified GSM8K + {rem_n} procedural)", flush=True)

    def _init_code_streams(self):
        rng = np.random.default_rng(20261226 + self.seed_offset)
        is_val = (self.split == "val")
        # Parameterized leak-free task families partitioned cleanly between train and val
        train_families = [
            lambda r: (
                f"Write a Python function {r.choice(['is_palindrome', 'check_pal', 'pal_check'])}({r.choice(['s', 'text', 'word'])}) to check if a string is a palindrome.",
                lambda fn, p: f"```python\ndef {fn}({p}: str) -> bool:\n    return {p} == {p}[::-1]\n```",
            ),
            lambda r: (
                f"Write a Python function {r.choice(['sum_even', 'even_total', 'add_evens'])}({r.choice(['nums', 'vals', 'arr'])}) to sum all even numbers in a list.",
                lambda fn, p: f"```python\ndef {fn}({p}: list[int]) -> int:\n    return sum(x for x in {p} if x % 2 == 0)\n```",
            ),
            lambda r: (
                f"Write a Python function {r.choice(['reverse_string', 'rev_str', 'flip_text'])}({r.choice(['s', 'text'])}) to reverse a string.",
                lambda fn, p: f"```python\ndef {fn}({p}: str) -> str:\n    return {p}[::-1]\n```",
            ),
            lambda r: (
                f"Write a Python function {r.choice(['is_prime', 'check_prime'])}({r.choice(['n', 'num'])}) to check if an integer is prime.",
                lambda fn, p: f"```python\ndef {fn}({p}: int) -> bool:\n    if {p} < 2:\n        return False\n    for i in range(2, int({p} ** 0.5) + 1):\n        if {p} % i == 0:\n            return False\n    return True\n```",
            ),
            lambda r: (
                f"Write a Rust function {r.choice(['find_max', 'max_elem', 'slice_max'])}({r.choice(['nums', 'arr'])}: &[i32]) -> Option<i32> to find the maximum element.",
                lambda fn, p: f"```rust\nfn {fn}({p}: &[i32]) -> Option<i32> {{\n    {p}.iter().copied().max()\n}}\n```",
            ),
            lambda r: (
                f"Write a Rust function {r.choice(['clamp', 'clamp_val', 'bound_f64'])}({r.choice(['x', 'v'])}: f64, lo: f64, hi: f64) -> f64.",
                lambda fn, p: f"```rust\nfn {fn}({p}: f64, lo: f64, hi: f64) -> f64 {{\n    {p}.max(lo).min(hi)\n}}\n```",
            ),
            lambda r: (
                f"Write a C function {r.choice(['sum_array', 'array_sum', 'total_ints'])}(const int *{r.choice(['arr', 'xs'])}, int n) to sum all elements.",
                lambda fn, p: f"```c\nint {fn}(const int *{p}, int n) {{\n    int total = 0;\n    for (int i = 0; i < n; ++i) total += {p}[i];\n    return total;\n}}\n```",
            ),
            lambda r: (
                f"Write a C function {r.choice(['gcd', 'calc_gcd'])}(int a, int b) to compute the greatest common divisor.",
                lambda fn, _p: f"```c\nint {fn}(int a, int b) {{\n    while (b != 0) {{\n        int t = a % b;\n        a = b;\n        b = t;\n    }}\n    return a < 0 ? -a : a;\n}}\n```",
            ),
        ]
        val_families = [
            lambda r: (
                f"Write a Python function {r.choice(['count_vowels', 'vowel_count'])}({r.choice(['s', 'text'])}) to count vowels in a string.",
                lambda fn, p: f"```python\ndef {fn}({p}: str) -> int:\n    return sum(1 for ch in {p}.lower() if ch in 'aeiou')\n```",
            ),
            lambda r: (
                f"Write a Rust function {r.choice(['is_even', 'check_even'])}({r.choice(['n', 'x'])}: i64) -> bool.",
                lambda fn, p: f"```rust\nfn {fn}({p}: i64) -> bool {{\n    {p} % 2 == 0\n}}\n```",
            ),
            lambda r: (
                f"Write a C function {r.choice(['max_int', 'larger_int'])}(int a, int b) to return the larger of two integers.",
                lambda fn, _p: f"```c\nint {fn}(int a, int b) {{\n    return a > b ? a : b;\n}}\n```",
            ),
        ]
        import re
        fams = val_families if is_val else train_families
        n_syn = 400 if is_val else 6000
        for _ in range(n_syn):
            q, builder = fams[int(rng.integers(0, len(fams)))](rng)
            m = re.search(r"function\s+([a-zA-Z_][a-zA-Z0-9_]*)\((?:const\s+int\s+\*)?([a-zA-Z_][a-zA-Z0-9_]*)", q)
            fn_name = m.group(1) if m else "solve"
            p_name = m.group(2) if m else "x"
            self._local_convs.append([(q, builder(fn_name, p_name))])
        print(f"  [code-clean:{self.split}] generated {len(self._local_convs)} leak-free parameterized Python/Rust/C examples", flush=True)
        specs = [
            ("ise-uiuc/Magicoder-Evol-Instruct-110K", None, "train", "instruction", "response"),
            ("sahil2801/CodeAlpaca-20k", None, "train", "instruction", "output"),
            ("iamtarun/python_code_instructions_18k_alpaca", None, "train", "instruction", "output"),
        ]
        for ds_name, cfg_name, split, qk, ak in specs:
            try:
                ds = self._load_dataset(ds_name, name=cfg_name, split=split, streaming=True) if cfg_name else self._load_dataset(ds_name, split=split, streaming=True)
                def _part_iter(raw_ds, want_val, q_key, a_key):
                    for idx, row in enumerate(raw_ds):
                        if want_val != (idx % 20 == 0):
                            continue
                        ans = (row.get(a_key) or "").strip()
                        if len(ans) > 600:
                            continue
                        yield row
                self._code_iters.append((ds_name, _part_iter(ds, is_val, qk, ak), qk, ak))
                print(f"  [code-stream:{self.split}] connected {ds_name} (disjoint partition)", flush=True)
            except Exception as e:
                print(f"  [code-stream:{self.split}] skipped {ds_name}: {e}", flush=True)

    def _init_logic_streams(self):
        rng = np.random.default_rng(20261230 + self.seed_offset)
        # Pure Natural-Language -> MeiLogic DSL translator (matches crates/mei-runtime/src/logic.rs bit-for-bit).
        # Never emits prose or true/false/unknown; emits ONLY `fact: ...`, `rule: ...`, `query: ?...`.
        people = [
            "Ren", "Aoi", "Sora", "Yuki", "Kai", "Mei", "Hana", "Kenji", "Mina", "Taro",
            "Rina", "Haru", "Kaito", "Yuna", "Daiki", "Natsuki", "Sho", "Emi", "Riku", "Saki",
            "Alice", "Bruno", "Chloe", "Devon", "Elena", "Felix", "Grace", "Ivan", "Juno", "Luna",
            "Marco", "Nadia", "Omar", "Priya", "Quinn", "Rosa", "Samir", "Tessa", "Uri", "Vera",
            "Walt", "Xena", "Yusuf", "Zara", "Liam", "Noah", "Maya", "Aria", "Ezra", "Milo",
            "Clara", "Hugo", "Nora", "Theo", "Iris", "Owen", "Freya", "Caleb", "Lydia", "Jude",
            "Amara", "Bram", "Cora", "Dante", "Esme", "Finn", "Gemma", "Hector", "Ines", "Jonas",
            "Kira", "Leif", "Maren", "Nico", "Orla", "Pavel", "Rhea", "Soren", "Talia", "Vance",
        ]
        # (allergen, [(ingredient, dish_name), ...])
        allergy_cases = [
            ("shellfish", [
                ("shrimp", "shrimp_dumplings"), ("crab", "crab_cake"), ("lobster", "lobster_bisque"),
                ("prawn", "prawn_curry"), ("oyster", "oyster_stew"), ("clam", "clam_chowder"),
                ("mussel", "mussel_pasta"), ("scallop", "scallop_risotto"), ("krill", "krill_broth"),
            ]),
            ("peanuts", [
                ("peanuts", "peanut_noodles"), ("peanut_butter", "pb_cookie"), ("peanuts", "satay_skewer"),
                ("peanuts", "kung_pao_bowl"), ("peanut_oil", "crispy_tofu"), ("peanuts", "peanut_brittle"),
            ]),
            ("tree_nuts", [
                ("almonds", "almond_tart"), ("walnuts", "walnut_brownie"), ("pistachios", "pistachio_gelato"),
                ("cashews", "cashew_stirfry"), ("hazelnuts", "hazelnut_crepe"), ("pecans", "pecan_pie"),
            ]),
            ("dairy", [
                ("cheese", "cheese_croissant"), ("butter", "butter_scone"), ("cream", "cream_tart"),
                ("milk", "milk_pudding"), ("yogurt", "yogurt_parfait"), ("whey", "whey_shake"),
            ]),
            ("eggs", [
                ("eggs", "egg_custard"), ("egg_yolk", "brioche_bun"), ("mayo", "mayo_sandwich"),
                ("eggs", "omelette_wrap"), ("meringue", "lemon_meringue"), ("eggs", "carbonara"),
            ]),
            ("fish", [
                ("salmon", "salmon_roll"), ("tuna", "tuna_salad"), ("anchovy", "anchovy_toast"),
                ("cod", "cod_fritter"), ("mackerel", "mackerel_bento"), ("sardine", "sardine_pasta"),
            ]),
            ("wheat", [
                ("wheat", "wheat_bagel"), ("flour", "sourdough_toast"), ("wheat", "udon_bowl"),
                ("gluten", "ramen_noodles"), ("semolina", "couscous_salad"), ("barley", "barley_soup"),
            ]),
            ("soy", [
                ("tofu", "tofu_stirfry"), ("soy_milk", "soy_latte"), ("edamame", "edamame_salad"),
                ("miso", "miso_soup"), ("tempeh", "tempeh_taco"), ("soy_sauce", "teriyaki_bowl"),
            ]),
            ("sesame", [
                ("sesame", "sesame_bun"), ("tahini", "tahini_wrap"), ("sesame", "halva_bar"),
                ("sesame_oil", "dan_dan_noodles"), ("sesame", "sesame_mochi"), ("hummus", "hummus_plate"),
            ]),
        ]
        safe_dishes = [
            ("apple", "apple_slice"), ("rice", "rice_cake"), ("berries", "fruit_salad"),
            ("mint", "mint_tea"), ("oats", "oat_porridge"), ("cucumber", "cucumber_roll"),
            ("mango", "mango_sorbet"), ("potato", "baked_potato"), ("corn", "corn_tortilla"),
            ("spinach", "spinach_soup"), ("carrot", "carrot_sticks"), ("banana", "banana_smoothie"),
        ]
        # Entities for syllogisms / MP / MT / Open-World
        entities = [
            "Socrates", "Pingu", "Tweety", "Rex", "Whiskers", "Bambi", "Nemo", "Dumbo", "Simba", "Koko",
            "cedar", "oak", "pine", "maple", "birch", "willow", "spruce", "redwood", "bamboo", "fern",
            "sparrow", "eagle", "owl", "robin", "falcon", "penguin", "ostrich", "swan", "crow", "finch",
            "cobalt", "copper", "iron", "gold", "silver", "zinc", "nickel", "quartz", "granite", "basalt",
            "saturn", "mars", "venus", "pluto", "ceres", "europa", "titan", "phobos", "comet_x", "vega",
            "alpha", "beta", "gamma", "delta", "server_a", "node_b", "router_c", "sensor_d", "valve_e", "pump_f",
            "dr_lin", "prof_wu", "chef_sato", "pilot_kim", "nurse_ali", "judge_fox", "coach_ray", "mayor_lee",
        ]
        # 2-step chains (A -> B) for Modus Ponens & Modus Tollens
        mp_mt_pairs = [
            ("human", "mortal"), ("bird", "feathered"), ("mammal", "warm_blooded"), ("fish", "aquatic"),
            ("conifer", "evergreen"), ("cactus", "succulent"), ("metal", "conductive"), ("gas", "compressible"),
            ("square", "rectangle"), ("prime_gt_2", "odd"), ("surgeon", "doctor"), ("violinist", "musician"),
            ("rained", "wet"), ("frozen", "solid"), ("charged", "powered"), ("encrypted", "secure"),
            ("verified", "trusted"), ("compiled", "executable"), ("indexed", "searchable"), ("cached", "fast"),
            ("unlocked", "accessible"), ("hydrated", "healthy"), ("calibrated", "accurate"), ("insulated", "warm"),
            ("pollinated", "fruiting"), ("fermented", "acidic"), ("pressurized", "sealed"), ("grounded", "safe"),
        ]
        # 3-step transitive chains (A -> B -> C)
        trans_triples = [
            ("cedar", "conifer", "tree"), ("sparrow", "songbird", "bird"), ("poodle", "dog", "mammal"),
            ("cobra", "snake", "reptile"), ("salmon", "trout_family", "fish"), ("oak", "hardwood", "plant"),
            ("copper", "metal", "conductor"), ("ruby", "gemstone", "mineral"), ("square", "rectangle", "polygon"),
            ("surgeon", "doctor", "clinician"), ("haiku", "poem", "literature"), ("sonata", "piece", "music"),
            ("sedan", "car", "vehicle"), ("ferry", "ship", "watercraft"), ("glider", "aircraft", "machine"),
            ("laptop", "computer", "electronic"), ("rust_crate", "package", "artifact"), ("neuron", "cell", "organism_part"),
            ("glacier", "ice_sheet", "freshwater"), ("hurricane", "cyclone", "storm"), ("espresso", "coffee", "beverage"),
        ]
        # Unrelated predicates for Open-World Unknown
        open_world_pairs = [
            ("tall", "fast"), ("blue", "heavy"), ("wooden", "magnetic"), ("sweet", "spicy"),
            ("local", "expensive"), ("quiet", "broken"), ("ancient", "fragile"), ("solar", "waterproof"),
            ("organic", "frozen"), ("metallic", "transparent"), ("striped", "nocturnal"), ("coastal", "arid"),
        ]

        syn_count = 600 if self.split == "val" else 12000
        syn_logic = []
        for i in range(syn_count):
            mode = i % 5
            if mode == 0:
                # Pattern 1: Allergy / dietary safety
                person = str(people[int(rng.integers(0, len(people)))])
                allergen, dishes = allergy_cases[int(rng.integers(0, len(allergy_cases)))]
                if i % 10 == 0:
                    ing, dish = safe_dishes[int(rng.integers(0, len(safe_dishes)))]
                else:
                    ing, dish = dishes[int(rng.integers(0, len(dishes)))]
                p_lo = person.lower()
                dish_spaced = dish.replace("_", " ")
                ing_spaced = ing.replace("_", " ")
                prompts = [
                    f"{person} is allergic to {allergen}. The {dish_spaced} contains {ing_spaced}. Can {person} eat {dish_spaced}?",
                    f"If {person} has a {allergen} allergy and {dish_spaced} is made with {ing_spaced}, is {dish_spaced} safe for {person} to eat?",
                    f"{person} cannot eat {allergen}. {dish_spaced} has {ing_spaced} in it. May {person} eat {dish_spaced}?",
                ]
                user = prompts[int(rng.integers(0, len(prompts)))]
                ans = (
                    f"fact: allergic({p_lo}, {allergen})\n"
                    f"fact: contains({dish}, {ing})\n"
                    f"query: ?eat({p_lo}, {dish})"
                )
            elif mode == 1:
                # Pattern 2: Modus Ponens
                ent = str(entities[int(rng.integers(0, len(entities)))])
                a_pred, b_pred = mp_mt_pairs[int(rng.integers(0, len(mp_mt_pairs)))]
                e_lo = ent.lower()
                prompts = [
                    f"All {a_pred} things are {b_pred}. {ent} is {a_pred}. Is {ent} {b_pred}?",
                    f"If something is {a_pred}, then it is {b_pred}. We know {ent} is {a_pred}. Does that mean {ent} is {b_pred}?",
                    f"Every {a_pred} is {b_pred}, and {ent} is {a_pred}. Is {ent} {b_pred}?",
                ]
                user = prompts[int(rng.integers(0, len(prompts)))]
                ans = (
                    f"rule: {b_pred}(X) :- {a_pred}(X)\n"
                    f"fact: {a_pred}({e_lo})\n"
                    f"query: ?{b_pred}({e_lo})"
                )
            elif mode == 2:
                # Pattern 3: Modus Tollens
                ent = str(entities[int(rng.integers(0, len(entities)))])
                a_pred, b_pred = mp_mt_pairs[int(rng.integers(0, len(mp_mt_pairs)))]
                e_lo = ent.lower()
                prompts = [
                    f"If something is {a_pred}, then it is {b_pred}. {ent} is not {b_pred}. Is {ent} {a_pred}?",
                    f"All {a_pred} are {b_pred}. However, {ent} is not {b_pred}. Could {ent} be {a_pred}?",
                    f"Every {a_pred} must be {b_pred}, and {ent} is definitely not {b_pred}. Is {ent} {a_pred}?",
                ]
                user = prompts[int(rng.integers(0, len(prompts)))]
                ans = (
                    f"rule: {b_pred}(X) :- {a_pred}(X)\n"
                    f"fact: !{b_pred}({e_lo})\n"
                    f"query: ?{a_pred}({e_lo})"
                )
            elif mode == 3:
                # Pattern 4: Open-World Unknown
                ent = str(entities[int(rng.integers(0, len(entities)))])
                a_pred, b_pred = open_world_pairs[int(rng.integers(0, len(open_world_pairs)))]
                e_lo = ent.lower()
                prompts = [
                    f"{ent} is {a_pred}. Is {ent} {b_pred}?",
                    f"We only know that {ent} is {a_pred}. Can we conclude that {ent} is {b_pred}?",
                    f"Given that {ent} is {a_pred}, is {ent} {b_pred}?",
                ]
                user = prompts[int(rng.integers(0, len(prompts)))]
                ans = (
                    f"fact: {a_pred}({e_lo})\n"
                    f"query: ?{b_pred}({e_lo})"
                )
            else:
                # Pattern 5: Multi-hop transitive syllogism
                ent = str(entities[int(rng.integers(0, len(entities)))])
                a_pred, b_pred, c_pred = trans_triples[int(rng.integers(0, len(trans_triples)))]
                e_lo = ent.lower()
                prompts = [
                    f"All {a_pred} are {b_pred}, and all {b_pred} are {c_pred}. {ent} is a {a_pred}. Is {ent} a {c_pred}?",
                    f"Every {a_pred} is a {b_pred}. Every {b_pred} is a {c_pred}. Since {ent} is a {a_pred}, is {ent} a {c_pred}?",
                    f"If X is {a_pred} then X is {b_pred}; if X is {b_pred} then X is {c_pred}. {ent} is {a_pred}. Is {ent} {c_pred}?",
                ]
                user = prompts[int(rng.integers(0, len(prompts)))]
                ans = (
                    f"rule: {b_pred}(X) :- {a_pred}(X)\n"
                    f"rule: {c_pred}(X) :- {b_pred}(X)\n"
                    f"fact: {a_pred}({e_lo})\n"
                    f"query: ?{c_pred}({e_lo})"
                )
            syn_logic.append([(user, ans)])

        def syn_gen():
            idx = 0
            while True:
                yield syn_logic[idx % len(syn_logic)]
                idx += 1

        self._logic_iters.append(syn_gen())
        print(f"  [logic:{self.split}] initialized pure MeiLogic DSL translator stream ({len(syn_logic)} examples across 5 reasoning patterns)", flush=True)

    def _next_specialist_seq(self, iters_list):
        while len(self._st_tok_buf) < self.seq_len:
            self._spec_idx += 1
            turns = None
            if self._local_convs and (not iters_list or self._spec_idx % 2 == 0):
                turns = self._local_convs[self._local_idx % len(self._local_convs)]
                self._local_idx += 1
            elif iters_list:
                slot = self._spec_idx % len(iters_list)
                entry = iters_list[slot]
                try:
                    if isinstance(entry, tuple) and len(entry) == 4:
                        ds_name, it, qk, ak = entry
                        row = next(it)
                        q = (row.get(qk) or "").strip()
                        inp = (row.get("input") or "").strip()
                        a = (row.get(ak) or "").strip()
                        if inp:
                            q = f"{q}\n\n{inp}"
                        if q and a and self._is_clean(a):
                            turns = [(q, a)]
                    else:
                        turns = next(entry)
                except StopIteration:
                    iters_list.pop(slot)
                except Exception:
                    iters_list.pop(slot)
            if not turns:
                continue
            t_ids, m_ids = encode_turns(self.trie, turns)
            if t_ids:
                self._st_tok_buf.extend(t_ids)
                self._st_msk_buf.extend(m_ids)
        t = self._st_tok_buf[:self.seq_len]
        m = self._st_msk_buf[:self.seq_len]
        del self._st_tok_buf[:self.seq_len]
        del self._st_msk_buf[:self.seq_len]
        return t, m

    def _init_pretrain_streams(self):
        # 30% wikipedia + 30% fineweb-edu + 15% cosmopedia-v2 + 10% finemath-4plus + 10% codeparrot-clean + 5% wiki-def QA
        specs = [
            ("wikimedia/wikipedia", "20231101.en", 0.30, False),
            ("HuggingFaceFW/fineweb-edu", "sample-10BT", 0.30, False),
            ("HuggingFaceTB/smollm-corpus", "cosmopedia-v2", 0.15, False),
            ("HuggingFaceTB/finemath", "finemath-4plus", 0.10, False),
            ("codeparrot/codeparrot-clean", None, 0.10, False),
            ("wikimedia/wikipedia", "20231101.en", 0.05, True),
        ]
        self._pt_streams = []
        self._pt_weights = []
        want_val = (self.split == "val")

        def _make_text_gen(ds_path, ds_name, wiki_qa: bool):
            while True:
                kwargs = dict(split="train", streaming=True)
                if ds_name is not None:
                    kwargs["name"] = ds_name
                ds = self._load_dataset(ds_path, **kwargs)
                if self.stream_skip > 0 and not want_val:
                    ds = ds.skip(self.stream_skip)
                empty_streak = 0
                for idx, row in enumerate(ds):
                    if want_val != (idx % 20 == 0):
                        continue
                    text = (row.get("text") or row.get("content") or "").strip()
                    if len(text) >= 64:
                        empty_streak = 0
                        if wiki_qa:
                            title = (row.get("title") or "").strip()
                            lead = text.split("\n\n")[0].strip()[:240]
                            if title and len(lead) >= 40:
                                yield f"Question: What is {title}?\nAnswer: {lead}"
                        else:
                            yield text
                    else:
                        empty_streak += 1
                        if empty_streak >= 200:
                            raise RuntimeError(f"no text/content column in {ds_path}/{ds_name}")

        for ds_path, ds_name, w, wiki_qa in specs:
            try:
                gen = _make_text_gen(ds_path, ds_name, wiki_qa)
                first_txt = next(gen)
                self._pt_streams.append((first_txt, gen))
                self._pt_weights.append(w)
                tag = f"{ds_path}/{ds_name}" + (":qa" if wiki_qa else "")
                print(f"  [pretrain:{self.split}] streaming {tag} (w={w:.2f}, skip={0 if want_val else self.stream_skip})", flush=True)
            except Exception as e:
                print(f"  [pretrain:{self.split}] skipping {ds_path}/{ds_name} ({e}); falling back", flush=True)
        if not self._pt_streams:
            gen = _make_text_gen("HuggingFaceFW/fineweb-edu", "sample-10BT", False)
            self._pt_streams.append((next(gen), gen))
            self._pt_weights.append(1.0)
        tot = sum(self._pt_weights)
        self._pt_probs = np.array([w / tot for w in self._pt_weights], dtype=np.float64)
        self._pt_rng = np.random.default_rng(20261231 + self.seed_offset)
        self._pt_first_pending = [True] * len(self._pt_streams)

    def _next_fineweb_seq(self):
        if not hasattr(self, "_pt_streams"):
            self._init_pretrain_streams()
        while len(self._fw_tok_buf) < self.seq_len:
            si = int(self._pt_rng.choice(len(self._pt_streams), p=self._pt_probs))
            first_txt, gen = self._pt_streams[si]
            if self._pt_first_pending[si]:
                self._pt_first_pending[si] = False
                text = first_txt
            else:
                text = next(gen)
            ids = self.trie.encode_str(text)
            self._fw_tok_buf.append(TOK_BOS)
            self._fw_msk_buf.append(0)
            self._fw_tok_buf.extend(ids)
            self._fw_msk_buf.extend([1] * len(ids))
            self._fw_tok_buf.append(TOK_EOS)
            self._fw_msk_buf.append(1)

        t = self._fw_tok_buf[:self.seq_len]
        m = self._fw_msk_buf[:self.seq_len]
        del self._fw_tok_buf[:self.seq_len]
        del self._fw_msk_buf[:self.seq_len]
        return t, m

    def _init_sft_factual_streams(self):
        self._factual_iters = []
        want_val = (self.split == "val")

        # 1. google-research-datasets/nq_open (short direct factual QA)
        try:
            ds = self._load_dataset("google-research-datasets/nq_open", split="validation" if want_val else "train", streaming=True)
            def _nq_gen(s):
                while True:
                    for row in s:
                        q = (row.get("question") or "").strip()
                        ans_list = row.get("answer") or []
                        a = str(ans_list[0]).strip() if ans_list else ""
                        if q and a and len(a) <= 120:
                            q_fmt = q[0].upper() + q[1:] + ("?" if not q.endswith("?") else "")
                            yield [(q_fmt, f"{a}.")]
            g = _nq_gen(ds)
            self._factual_iters.append((next(g), g))
            print(f"  [sft-factual:{self.split}] streaming google-research-datasets/nq_open", flush=True)
        except Exception as e:
            print(f"  [sft-factual:{self.split}] skipping nq_open ({e})", flush=True)

        # 2. HuggingFaceTB/smoltalk smol-magpie-ultra (short explanatory QA <= 240 chars)
        try:
            ds = self._load_dataset("HuggingFaceTB/smoltalk", name="smol-magpie-ultra", split="test" if want_val else "train", streaming=True)
            def _magpie_gen(s):
                for row in s:
                    msgs = row.get("messages") or []
                    if len(msgs) >= 2 and msgs[0].get("role") == "user" and msgs[1].get("role") == "assistant":
                        u = (msgs[0].get("content") or "").strip()
                        a = (msgs[1].get("content") or "").strip()
                        if 8 <= len(u) <= 160 and 16 <= len(a) <= 240 and self._is_clean(a):
                            yield [(u, a)]
            g = _magpie_gen(ds)
            self._factual_iters.append((next(g), g))
            print(f"  [sft-factual:{self.split}] streaming smoltalk/smol-magpie-ultra", flush=True)
        except Exception as e:
            print(f"  [sft-factual:{self.split}] skipping smol-magpie-ultra ({e})", flush=True)

        # 3. wikimedia/wikipedia lead-paragraph explanatory QA
        try:
            ds = self._load_dataset("wikimedia/wikipedia", name="20231101.en", split="train", streaming=True)
            def _wiki_qa_gen(s):
                for idx, row in enumerate(s):
                    if want_val != (idx % 20 == 0):
                        continue
                    title = (row.get("title") or "").strip()
                    text = (row.get("text") or "").strip()
                    lead = text.split("\n\n")[0].strip()[:240]
                    if title and 40 <= len(lead) <= 240:
                        yield [(f"What is {title}?", lead)]
            g = _wiki_qa_gen(ds)
            self._factual_iters.append((next(g), g))
            print(f"  [sft-factual:{self.split}] streaming wikimedia/wikipedia QA", flush=True)
        except Exception as e:
            print(f"  [sft-factual:{self.split}] skipping wikipedia QA ({e})", flush=True)

        self._factual_first_pending = [True] * len(self._factual_iters)
        self._factual_idx = 0

    def _next_smoltalk_seq(self):
        if not hasattr(self, "_factual_iters"):
            self._init_sft_factual_streams()
        # Token-budgeted SFT mix: 25% general, 25% factual, 15% memory, 20% math, 10% logic, 5% code.
        # Intact packing: never slice a `<|call:*|>...<|result:*|>...<|end|>` conversation across seq boundaries.
        slot_order = (
            ["general"] * 5 + ["factual"] * 5 + ["memory"] * 3 + ["math"] * 4 + ["logic"] * 2 + ["code"] * 1
        )
        while len(self._st_tok_buf) < self.seq_len:
            slot = slot_order[self._sft_mix_counter % len(slot_order)]
            self._sft_mix_counter += 1
            turns = None
            if slot == "factual" and self._factual_iters:
                fi = self._factual_idx % len(self._factual_iters)
                self._factual_idx += 1
                first_t, gen = self._factual_iters[fi]
                if self._factual_first_pending[fi]:
                    self._factual_first_pending[fi] = False
                    turns = first_t
                else:
                    try:
                        turns = next(gen)
                    except StopIteration:
                        continue
            elif hasattr(self, "_sft_buckets") and slot in self._sft_buckets and self._sft_buckets[slot]:
                b_items = self._sft_buckets[slot]
                bi = self._sft_bucket_idx[slot]
                self._sft_bucket_idx[slot] = bi + 1
                turns = b_items[bi % len(b_items)]
            else:
                if self._st_iter is None:
                    st_split = "test" if self.split == "val" else "train"
                    ds = self._load_dataset("HuggingFaceTB/smoltalk", name="everyday-conversations", split=st_split, streaming=True)
                    self._st_iter = iter(ds)
                try:
                    row = next(self._st_iter)
                except StopIteration:
                    self._st_iter = None
                    continue
                msgs = row.get("messages") or []
                turns = []
                pending_u = None
                has_boilerplate = False
                for msg in msgs:
                    role = msg.get("role", "")
                    content = (msg.get("content") or "").strip()
                    if not self._is_clean(content):
                        has_boilerplate = True
                        break
                    if role == "user":
                        pending_u = content
                    elif role == "assistant" and pending_u is not None:
                        turns.append((pending_u, content))
                        pending_u = None
                if has_boilerplate or not turns:
                    continue
            t_ids, m_ids = encode_turns(self.trie, turns)
            if not t_ids:
                continue
            # If adding this conversation would cross `seq_len` and it contains a tool call,
            # pad the remainder of the current sequence with TOK_PAD (mask=0) so the tool exchange stays intact.
            if self._st_tok_buf and len(self._st_tok_buf) + len(t_ids) > self.seq_len and len(t_ids) <= self.seq_len:
                pad_n = self.seq_len - len(self._st_tok_buf)
                self._st_tok_buf.extend([TOK_PAD] * pad_n)
                self._st_msk_buf.extend([0] * pad_n)
                self._st_tok_buf.extend(t_ids)
                self._st_msk_buf.extend(m_ids)
                break
            self._st_tok_buf.extend(t_ids)
            self._st_msk_buf.extend(m_ids)

        t = self._st_tok_buf[:self.seq_len]
        m = self._st_msk_buf[:self.seq_len]
        del self._st_tok_buf[:self.seq_len]
        del self._st_msk_buf[:self.seq_len]
        return t, m

    def next_batch(self, batch_size: int, seq_len: int, force_primary: bool = False):
        assert seq_len == self.seq_len
        toks_list, msks_list = [], []
        for _ in range(batch_size):
            self._seq_counter += 1
            if self.stage == "pretrain":
                t, m = self._next_fineweb_seq()
            elif self.stage == "math":
                t, m = self._next_specialist_seq(self._math_iters)
            elif self.stage == "code":
                t, m = self._next_specialist_seq(self._code_iters)
            elif self.stage == "logic":
                t, m = self._next_specialist_seq(self._logic_iters)
            else:
                use_replay = (not force_primary) and (self.replay_ratio > 0.0) and (self._seq_counter % max(1, int(round(1.0 / self.replay_ratio))) == 0)
                t, m = self._next_fineweb_seq() if use_replay else self._next_smoltalk_seq()
            toks_list.append(t)
            msks_list.append(m)
        return (
            torch.tensor(toks_list, dtype=torch.long),
            torch.tensor(msks_list, dtype=torch.float32),
        )


@torch.no_grad()
def eval_val_loss(model, val_ds: MeisDataset, cfg: dict, batch_size: int, seq_len: int, device, amp_dtype, n_batches: int = 8):
    model.eval()
    rng = np.random.default_rng(1337)
    total_ce = 0.0
    total_jepa = 0.0
    for _ in range(n_batches):
        toks, masks = val_ds.sample_batch(batch_size, seq_len, rng)
        toks = toks.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        x_in = toks[:, :-1]
        y_tgt = toks[:, 1:]
        y_msk = masks[:, 1:]
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            logits, h = model(x_in, return_hidden=True)
            ce_per_tok = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y_tgt.reshape(-1), reduction="none")
            loss_ce = (ce_per_tok * y_msk.reshape(-1)).sum() / y_msk.sum().clamp(min=1.0)
            loss_jepa = torch.tensor(0.0, device=device)
            if model.enable_jepa and h.size(1) > 2:
                pred_h = model.jepa_pred(h[:, :-1, :])
                target_h = h[:, 1:, :].detach()
                cos_sim = F.cosine_similarity(pred_h.float(), target_h.float(), dim=-1)
                jepa_msk = y_msk[:, 1:]
                loss_jepa = ((1.0 - cos_sim) * jepa_msk).sum() / jepa_msk.sum().clamp(min=1.0)
        total_ce += loss_ce.item()
        total_jepa += loss_jepa.item()
    model.train()
    return total_ce / n_batches, total_jepa / n_batches


@torch.no_grad()
def sanity_chat(model, cfg: dict, trie: CompactTrie, device, prompt: str, max_new_tokens: int = 64) -> str:
    model.eval()
    prefix = [TOK_BOS, TOK_USER] + trie.encode_str(prompt) + [TOK_END, TOK_ASSISTANT]
    ids = list(prefix)
    for _ in range(max_new_tokens):
        x = torch.tensor([ids[-cfg["context_window"]:]], dtype=torch.long, device=device)
        logits = model(x)
        nxt = int(torch.argmax(logits[0, -1]).item())
        if nxt in (TOK_END, TOK_EOS):
            break
        ids.append(nxt)
    return trie.decode_to_string(ids[len(prefix):])


def scheduled_jepa_lambda(step: int, total_steps: int, peak_lambda: float) -> float:
    if peak_lambda <= 0.0 or step < 200:
        return 0.0
    if step < 1000:
        return peak_lambda * ((step - 200) / 800.0)
    prog = (step - 1000) / max(1, total_steps - 1000)
    floor = min(0.02, peak_lambda)
    return floor + (peak_lambda - floor) * 0.5 * (1.0 + math.cos(math.pi * prog))


def main():
    ap = argparse.ArgumentParser(description="Train little-mei Looped t2 QAT + LLM-JEPA on CUDA and export MEI1.")
    ap.add_argument("--stage", default="legacy", choices=["legacy", "pretrain", "sft", "math", "code", "logic"])
    ap.add_argument("--arch", default="212m", choices=list(ARCH_CONFIGS.keys()))
    ap.add_argument("--loop-curriculum", action="store_true", help="Progressive loop curriculum stepping 2L -> 4L at 50% steps")
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-resume-warmup", type=int, default=0)
    ap.add_argument("--jepa-lambda", type=float, default=0.0)
    ap.add_argument("--replay-ratio", type=float, default=0.1)
    ap.add_argument("--val-batches", type=int, default=16)
    ap.add_argument("--out", default="chat_212m.mei")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--val-every", type=int, default=500)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--init-mei", default="", help="Bit-exact initialize weights directly from a MEI1 .mei cartridge")
    ap.add_argument("--upcycle-from", default="", help="Zero-retrain depth-stacking upcycler from a smaller same-width checkpoint")
    ap.add_argument("--upcycle-from-mei", default="", help="Zero-retrain depth-stacking upcycler directly from a smaller same-width .mei cartridge")
    ap.add_argument("--save-ckpt", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--ckpt-every", type=int, default=500)
    ap.add_argument("--work-dir", default="./mei_work")
    ap.add_argument("--stream-skip", type=int, default=0, help="Skip N documents on streaming pretrain datasets")
    ap.add_argument("--seed", type=int, default=20261221)
    args = ap.parse_args()

    cfg = ARCH_CONFIGS[args.arch]
    enable_jepa = args.jepa_lambda > 0.0
    work_dir = Path(args.work_dir).resolve()
    data_dir = work_dir / "data"
    work_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if torch.cuda.is_available() else torch.float32)
    eff_batch = args.batch_size * args.grad_accum
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    print(f"Stage={args.stage} | Arch={args.arch} | Device={device} | AMP={amp_dtype} | RoPE={rope_theta} | JEPA={enable_jepa} (peak={args.jepa_lambda}) | LoopCurr={args.loop_curriculum}", flush=True)
    print(f"Steps={args.steps} | Batch={args.batch_size}x{args.grad_accum}={eff_batch} | SeqLen={args.seq_len} | LR={args.lr}", flush=True)

    trie = CompactTrie.p0_default()
    print(f"CompactTrie ready: V={len(trie.vocab)}, nodes={len(trie.nodes)}, edges={len(trie.edges)}, bytes={len(trie.to_bytes())}", flush=True)

    train_meis = work_dir / f"public_chat_v2_bos_train_s{args.seq_len}.meis"
    val_meis = work_dir / f"public_chat_v2_bos_val_s{args.seq_len}.meis"
    if args.stage == "legacy":
        if train_meis.exists() and val_meis.exists():
            print(f"Reusing existing MEIS shards: {train_meis}, {val_meis}", flush=True)
        else:
            print("Downloading ungated public chat datasets...", flush=True)
            for fname, url in DATASET_URLS.items():
                download_if_missing(fname, url, data_dir / fname)

            print("Tokenizing with CompactTrie (V=2,048, BOS/EOS, 3x multi-turn upsample) into 95/5 MEIS shards...", flush=True)
            t_tok = time.time()
            train_toks, train_masks = [], []
            val_toks, val_masks = [], []
            n_conv = 0
            n_multiturn = 0
            for idx, turns in enumerate(iter_all_conversations(data_dir)):
                t, m = encode_turns(trie, turns)
                if not t:
                    continue
                n_conv += 1
                is_multi = len(turns) >= 2
                if is_multi:
                    n_multiturn += 1
                if idx % 20 == 0:
                    val_toks.extend(t); val_masks.extend(m)
                else:
                    reps = 3 if is_multi else 1
                    for _ in range(reps):
                        train_toks.extend(t); train_masks.extend(m)
                if n_conv % 50000 == 0:
                    print(f"  tokenized {n_conv} conversations ({n_multiturn} multi-turn, {len(train_toks)/1e6:.2f}M train toks)...", flush=True)
            tr_seqs = write_meis_shard(train_meis, args.seq_len, train_toks, train_masks)
            va_seqs = write_meis_shard(val_meis, args.seq_len, val_toks, val_masks)
            print(f"Tokenized {n_conv} conversations ({n_multiturn} multi-turn, 3x upsampled) in {time.time() - t_tok:.1f}s -> train={tr_seqs} seqs, val={va_seqs} seqs", flush=True)

    model = LittleMeiModel(cfg, enable_jepa=enable_jepa).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M", flush=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.1)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_step = 0
    best_val_loss = float("inf")
    saved_cursor = None
    ckpt_path = Path(args.save_ckpt) if args.save_ckpt else None
    init_path = Path(args.init_ckpt) if args.init_ckpt else None
    init_mei_path = Path(args.init_mei) if args.init_mei else None
    upcycle_path = Path(args.upcycle_from) if args.upcycle_from else None
    upcycle_mei_path = Path(args.upcycle_from_mei) if args.upcycle_from_mei else None
    resume_path = Path(args.resume) if args.resume else None
    if upcycle_mei_path is not None and upcycle_mei_path.exists() and (resume_path is None or not resume_path.exists()):
        print(f"Upcycling depth-stacked weights from MEI1 cartridge {upcycle_mei_path} ...", flush=True)
        src_sd, src_cfg = load_mei1_state_dict(upcycle_mei_path)
        copied, src_n_core, dst_n_core, dup_zeroed = upcycle_state_dict_depth(model, src_sd)
        print(f"Upcycled {copied} tensors from MEI1 ({src_n_core} -> {dst_n_core} core blocks, {dup_zeroed} duplicated residual projections zero-initialized)", flush=True)
    elif upcycle_path is not None and upcycle_path.exists() and (resume_path is None or not resume_path.exists()):
        print(f"Upcycling depth-stacked weights from {upcycle_path} ...", flush=True)
        src_obj = torch.load(upcycle_path, map_location=device)
        src_sd = src_obj["model"] if isinstance(src_obj, dict) and "model" in src_obj else src_obj
        copied, src_n_core, dst_n_core, dup_zeroed = upcycle_state_dict_depth(model, src_sd)
        print(f"Upcycled {copied} tensors ({src_n_core} -> {dst_n_core} core blocks, {dup_zeroed} duplicated residual projections zero-initialized)", flush=True)
    elif init_mei_path is not None and init_mei_path.exists() and (resume_path is None or not resume_path.exists()):
        print(f"Initializing weights from MEI1 cartridge {init_mei_path} (fresh optimizer & schedule) ...", flush=True)
        src_sd, _ = load_mei1_state_dict(init_mei_path)
        model.load_state_dict(src_sd, strict=False)
    elif init_path is not None and init_path.exists() and (resume_path is None or not resume_path.exists()):
        print(f"Initializing weights from {init_path} (fresh optimizer & schedule) ...", flush=True)
        state = torch.load(init_path, map_location=device)
        model.load_state_dict(state["model"], strict=False)
    if resume_path is not None and resume_path.exists():
        print(f"Resuming from {resume_path} ...", flush=True)
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state["model"], strict=False)
        optimizer.load_state_dict(state["optimizer"])
        if "scaler" in state and state["scaler"] is not None:
            scaler.load_state_dict(state["scaler"])
        start_step = int(state["step"])
        best_val_loss = float(state.get("best_val_loss", float("inf")))
        saved_cursor = state.get("cursor", None)
        print(f"Resumed at step {start_step} (best_val_loss={best_val_loss:.4f}, cursor={saved_cursor})", flush=True)

    if args.stage in ("pretrain", "sft", "math", "code", "logic"):
        print(f"Building disjoint streaming train/val datasets (stage={args.stage}, replay={args.replay_ratio}) and carving {args.val_batches} fixed holdout val batches...", flush=True)
        train_ds = StreamingPackedDataset(args.seq_len, args.stage, trie, data_dir=data_dir, replay_ratio=args.replay_ratio, split="train", seed_offset=0, stream_skip=args.stream_skip)
        val_ds = StreamingPackedDataset(args.seq_len, args.stage, trie, data_dir=data_dir, replay_ratio=0.0, split="val", seed_offset=100003)
        fixed_val_batches = [val_ds.next_batch(args.batch_size, args.seq_len, force_primary=True) for _ in range(args.val_batches)]
    else:
        train_ds = MeisDataset(train_meis, seed=args.seed + start_step)
        if saved_cursor is not None and 0 <= int(saved_cursor) < train_ds.num_seqs:
            train_ds.cursor = int(saved_cursor)
        val_ds = MeisDataset(val_meis, seed=1337)
        val_rng = np.random.default_rng(1337)
        fixed_val_batches = [val_ds.sample_batch(args.batch_size, args.seq_len, val_rng) for _ in range(args.val_batches)]

    init_val_ce, init_val_jepa = eval_val_loss_fixed(model, fixed_val_batches, cfg, device, amp_dtype)
    print(f"step {start_step:6d}/{args.steps} | val_loss={init_val_ce:.4f} | val_jepa={init_val_jepa:.4f}", flush=True)
    if init_val_ce < best_val_loss:
        best_val_loss = init_val_ce

    out_path = Path(args.out)
    best_out_path = out_path.with_name(f"best_{out_path.name}")

    model.train()
    t_start = time.time()
    t_log = t_start
    warmup = 150 if args.stage in ("sft", "math", "code", "logic") else max(1, int((0.03 if args.stage == "pretrain" else 0.05) * args.steps))
    warmup = min(warmup, max(1, args.steps // 5))
    total_toks_processed = 0
    toks_per_step = eff_batch * (args.seq_len - 1)
    q8_start_step = int(0.85 * args.steps) if args.stage in ("sft", "math", "code", "logic") else max(start_step + 1, args.steps - 1000)

    for step in range(start_step + 1, args.steps + 1):
        if start_step > 0 and args.lr_resume_warmup > 0:
            rel = step - start_step
            if rel <= args.lr_resume_warmup:
                lr = 2e-5 + (args.lr - 2e-5) * (rel / float(args.lr_resume_warmup))
            else:
                prog = (rel - args.lr_resume_warmup) / max(1, (args.steps - start_step) - args.lr_resume_warmup)
                min_lr = min(1.5e-5, args.lr * 0.125)
                lr = min_lr + (args.lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            if step < warmup:
                lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, args.steps - warmup)
                lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        if start_step > 0:
            cur_jepa_lambda = args.jepa_lambda if enable_jepa else 0.0
        else:
            cur_jepa_lambda = scheduled_jepa_lambda(step, args.steps, args.jepa_lambda) if enable_jepa else 0.0
        use_q8_embed = step >= q8_start_step
        cur_loops = cfg["default_loops"]
        if args.loop_curriculum and cfg["default_loops"] >= 4:
            cur_loops = 2 if step <= (args.steps // 2) else cfg["default_loops"]
        optimizer.zero_grad(set_to_none=True)

        last_ce = None
        last_jepa = None
        for _ in range(args.grad_accum):
            toks, masks = train_ds.next_batch(args.batch_size, args.seq_len)
            toks = toks.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            x_in = toks[:, :-1]
            y_tgt = toks[:, 1:]
            y_msk = masks[:, 1:]
            ce_w = torch.where(y_tgt == TOK_END, y_msk * 2.0, y_msk)
            if args.stage == "sft":
                ce_w = torch.where(y_tgt == TOK_CALL_MATH, y_msk * 5.0, ce_w)
                ce_w = torch.where(y_tgt == TOK_CALL_LOGIC, y_msk * 4.0, ce_w)
                ce_w = torch.where(y_tgt == TOK_CALL_CODE, y_msk * 3.5, ce_w)
                # Upweight ASCII digits (48..=57) and operators/parens/$ (+,-,*,/,(,),$) inside `<|call:math|>...<|end|>` by 3.0x
                # Use cummax last-seen index so prior turns' TOK_END never mask out later calls!
                pos = torch.arange(x_in.size(1), device=x_in.device).unsqueeze(0)
                neg_one = torch.full_like(pos, -1)
                last_math = torch.where(x_in == TOK_CALL_MATH, pos, neg_one).cummax(dim=1).values
                last_end = torch.where(x_in == TOK_END, pos, neg_one).cummax(dim=1).values
                in_math = last_math > last_end
                is_math_sym = (
                    ((y_tgt >= 48) & (y_tgt <= 57))
                    | (y_tgt == 36)  # '$'
                    | (y_tgt == 40)  # '('
                    | (y_tgt == 41)  # ')'
                    | (y_tgt == 42)  # '*'
                    | (y_tgt == 43)  # '+'
                    | (y_tgt == 45)  # '-'
                    | (y_tgt == 47)  # '/'
                )
                ce_w = torch.where(in_math & is_math_sym, y_msk * 3.0, ce_w)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, h = model(x_in, loops=cur_loops, return_hidden=True, q8_embed=use_q8_embed)
                ce_per_tok = F.cross_entropy(logits.reshape(-1, cfg["vocab_size"]), y_tgt.reshape(-1), reduction="none")
                loss_ce = (ce_per_tok * ce_w.reshape(-1)).sum() / ce_w.sum().clamp(min=1.0)

                loss_jepa = torch.zeros((), device=device, dtype=torch.float32)
                if cur_jepa_lambda > 0.0 and h.size(1) > 2:
                    pred_h = model.jepa_pred(h[:, :-1, :])
                    target_h = h[:, 1:, :].detach()
                    cos_sim = F.cosine_similarity(pred_h.float(), target_h.float(), dim=-1)
                    jepa_msk = y_msk[:, 1:]
                    loss_jepa = ((1.0 - cos_sim) * jepa_msk).sum() / jepa_msk.sum().clamp(min=1.0)
                loss = (loss_ce + cur_jepa_lambda * loss_jepa) / float(args.grad_accum)

            scaler.scale(loss).backward()
            last_ce = loss_ce.detach()
            last_jepa = loss_jepa.detach()

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        total_toks_processed += toks_per_step

        need_val = (step % args.val_every == 0) or (step == args.steps)
        need_log = (step == start_step + 1) or (step % args.log_every == 0) or need_val
        if need_log:
            dt = time.time() - t_log
            steps_in_win = 1 if step == start_step + 1 else (args.log_every if step % args.log_every == 0 else max(1, step % args.log_every))
            toks_per_s = (toks_per_step * steps_in_win) / max(dt, 1e-6)
            val_str = ""
            if need_val:
                val_ce, _ = eval_val_loss_fixed(model, fixed_val_batches, cfg, device, amp_dtype, q8_embed=use_q8_embed)
                val_str = f" | val_loss={val_ce:.4f}"
                if val_ce < best_val_loss:
                    best_val_loss = val_ce
                    export_mei1_cartridge(model, cfg, trie, best_out_path)
                    model.train()
                    val_str += " [best]"
            print(
                f"step {step:6d}/{args.steps} | train_loss={last_ce.item():.4f} | jepa_loss={last_jepa.item():.4f} "
                f"(lam={cur_jepa_lambda:.3f}){val_str} | lr={lr:.2e} | {toks_per_s/1e3:.1f}k tok/s",
                flush=True,
            )
            t_log = time.time()

        if ckpt_path is not None and (step % args.ckpt_every == 0 or step == args.steps):
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "step": step,
                    "arch": args.arch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scaler": scaler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "cursor": getattr(train_ds, "cursor", None),
                },
                ckpt_path,
            )
            print(f"  [saved ckpt] {ckpt_path} (step {step}, best_val={best_val_loss:.4f})", flush=True)

    total_time = time.time() - t_start
    avg_tok_s = total_toks_processed / max(total_time, 1e-6)
    print(f"Training complete in {total_time:.1f}s ({total_time/60:.2f} min) | avg {avg_tok_s/1e3:.1f}k tok/s", flush=True)

    nbytes = export_mei1_cartridge(model, cfg, trie, out_path)
    print(f"Exported bit-exact MEI1 cartridge: {out_path} ({nbytes} bytes / {nbytes / (1024 * 1024):.2f} MB)", flush=True)

    print("\n=== 3-Prompt Sanity Chat ===", flush=True)
    for p in [
        "Hello! How are you?",
        "What is a hash map?",
        "Give me a short tip for learning Rust.",
    ]:
        print(f"User:      {p}", flush=True)
        print(f"Assistant: {sanity_chat(model, cfg, trie, device, p)}\n", flush=True)


if __name__ == "__main__":
    main()
