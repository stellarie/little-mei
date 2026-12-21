use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GgufError {
    Io(String),
    BadMagic([u8; 4]),
    UnsupportedVersion(u32),
    UnsupportedValueType(u32),
    InvalidUtf8,
}

impl From<io::Error> for GgufError {
    fn from(e: io::Error) -> Self {
        GgufError::Io(e.to_string())
    }
}

impl std::fmt::Display for GgufError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GgufError::Io(s) => write!(f, "io error: {s}"),
            GgufError::BadMagic(m) => write!(f, "bad magic: {m:?}"),
            GgufError::UnsupportedVersion(v) => write!(f, "unsupported GGUF version: {v}"),
            GgufError::UnsupportedValueType(t) => write!(f, "unsupported GGUF value type: {t}"),
            GgufError::InvalidUtf8 => write!(f, "invalid UTF-8 string in GGUF"),
        }
    }
}

impl std::error::Error for GgufError {}

#[derive(Debug, Clone)]
pub enum KvValue {
    Uint(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    ArrayLen(u64),
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().copied().fold(1u64, |acc, d| acc.saturating_mul(d))
    }

    pub fn byte_size(&self) -> u64 {
        let n = self.n_elements();
        let (block_elems, type_size) = ggml_type_layout(self.ggml_type);
        if block_elems == 0 {
            return 0;
        }
        let blocks = n.div_ceil(block_elems);
        blocks.saturating_mul(type_size)
    }
}

/// Returns (block_elements, bytes_per_block) for GGML quant types.
pub fn ggml_type_layout(t: u32) -> (u64, u64) {
    match t {
        0 => (1, 4),        // F32
        1 => (1, 2),        // F16
        2 => (32, 18),      // Q4_0
        3 => (32, 20),      // Q4_1
        6 => (32, 22),      // Q5_0
        7 => (32, 24),      // Q5_1
        8 => (32, 34),      // Q8_0
        9 => (32, 36),      // Q8_1
        10 => (256, 84),    // Q2_K
        11 => (256, 110),   // Q3_K
        12 => (256, 144),   // Q4_K
        13 => (256, 176),   // Q5_K
        14 => (256, 210),   // Q6_K
        15 => (256, 292),   // Q8_K
        16 => (256, 66),    // IQ2_XXS
        17 => (256, 74),    // IQ2_XS
        18 => (256, 98),    // IQ3_XXS
        19 => (256, 50),    // IQ1_S
        20 => (32, 18),     // IQ4_NL
        21 => (256, 110),   // IQ3_S
        22 => (256, 82),    // IQ2_S
        23 => (256, 136),   // IQ4_XS
        24 => (1, 1),       // I8
        25 => (1, 2),       // I16
        26 => (1, 4),       // I32
        27 => (1, 8),       // I64
        28 => (1, 8),       // F64
        29 => (256, 56),    // IQ1_M
        30 => (1, 2),       // BF16
        34 => (256, 54),    // TQ1_0 (~1.6875 bpw)
        35 => (256, 66),    // TQ2_0 (~2.0625 bpw)
        39 => (32, 17),     // MXFP4
        40 => (128, 34),    // PQ2_0 / Q2_0 (g128 ternary: 32B packed 2-bit + 2B FP16 scale)
        // Unknown ternary/2-bit fallback
        _ => (256, 68),     // Conservative ~2.125 bpw estimate for unknown ternary/2-bit
    }
}

pub fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        9 => "Q8_1",
        10 => "Q2_K",
        11 => "Q3_K",
        12 => "Q4_K",
        13 => "Q5_K",
        14 => "Q6_K",
        15 => "Q8_K",
        16 => "IQ2_XXS",
        17 => "IQ2_XS",
        18 => "IQ3_XXS",
        19 => "IQ1_S",
        20 => "IQ4_NL",
        21 => "IQ3_S",
        22 => "IQ2_S",
        23 => "IQ4_XS",
        24 => "I8",
        25 => "I16",
        26 => "I32",
        27 => "I64",
        28 => "F64",
        29 => "IQ1_M",
        30 => "BF16",
        34 => "TQ1_0",
        35 => "TQ2_0",
        39 => "MXFP4",
        40 => "PQ2_0",
        _ => "UNKNOWN",
    }
}

#[derive(Debug, Clone, Default)]
pub struct TypeGroup {
    pub count: u64,
    pub elements: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone)]
pub struct GgufSummary {
    pub file: String,
    pub file_bytes: u64,
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub arch: String,
    pub n_layers: u64,
    pub d_model: u64,
    pub ffn: u64,
    pub n_heads: u64,
    pub n_kv_heads: u64,
    pub head_dim: u64,
    pub vocab_size: u64,
    pub context_length: u64,
    pub total_params: u64,
    pub embed_params: u64,
    pub norm_params: u64,
    pub backbone_params: u64,
    pub by_type: BTreeMap<String, TypeGroup>,
    pub little_gemm_t2_bytes: u64,
    pub little_gemm_q8_embed_bytes: u64,
    pub little_gemm_norm_bytes: u64,
    pub little_gemm_total_bytes: u64,
    pub kv_fp16_c2048_bytes: u64,
    pub kv_fp16_c65536_bytes: u64,
}

/// A single `little_gemm` `t2` ternary block (128 weights):
/// - `packed`: 32 bytes in interleaved layout where weight `j + 32*s` (code `0,1,2` for `-1,0,+1`)
///   lives in `packed[j]` at bit shift `2*s`.
/// - `scale_f16`: IEEE-754 binary16 block scale.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GemmT2Block {
    pub packed: [u8; 32],
    pub scale_f16: u16,
}

/// Repacks a `g128` `PQ2_0` / `Q2_0` ternary block (32 bytes sequential 2-bit codes + 2-byte LE FP16 scale)
/// into `little_gemm` `t2` 32-byte interleaved format + FP16 scale.
///
/// Sequential 2-bit codes use `0 => -1`, `1 => 0`, `2 => +1` (reserved code `3` is mapped to `1` / zero).
pub fn repack_pq2_to_gemm_t2(pq2_block: &[u8; 34]) -> GemmT2Block {
    let mut packed = [0u8; 32];
    for idx in 0..128 {
        let raw_code = (pq2_block[idx / 4] >> ((idx % 4) * 2)) & 0x03;
        let code = if raw_code == 3 { 1 } else { raw_code };
        let j = idx % 32;
        let s = idx / 32;
        packed[j] |= code << (2 * s);
    }
    let scale_f16 = u16::from_le_bytes([pq2_block[32], pq2_block[33]]);
    GemmT2Block { packed, scale_f16 }
}

/// Unpacks a single ternary weight (`-1`, `0`, or `+1`) at index `0..128` from a `GemmT2Block`.
pub fn unpack_gemm_t2_weight(block: &GemmT2Block, idx: usize) -> i8 {
    debug_assert!(idx < 128);
    let j = idx % 32;
    let s = idx / 32;
    let code = (block.packed[j] >> (2 * s)) & 0x03;
    (code as i8) - 1
}

fn read_u8<R: Read>(r: &mut R) -> io::Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_u16<R: Read>(r: &mut R) -> io::Result<u16> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b))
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

fn skip_string<R: Read + Seek>(r: &mut R) -> io::Result<()> {
    let len = read_u64(r)?;
    skip_bytes(r, len)
}

fn read_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<KvValue, GgufError> {
    match vtype {
        0 => Ok(KvValue::Uint(read_u8(r)? as u64)),
        1 => Ok(KvValue::Int(read_u8(r)? as i8 as i64)),
        2 => Ok(KvValue::Uint(read_u16(r)? as u64)),
        3 => Ok(KvValue::Int(read_u16(r)? as i16 as i64)),
        4 => Ok(KvValue::Uint(read_u32(r)? as u64)),
        5 => Ok(KvValue::Int(read_u32(r)? as i32 as i64)),
        6 => Ok(KvValue::Float(f32::from_bits(read_u32(r)?) as f64)),
        7 => Ok(KvValue::Bool(read_u8(r)? != 0)),
        8 => Ok(KvValue::Str(read_string(r)?)),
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
                        skip_string(r)?;
                    }
                }
                9 => {
                    for _ in 0..count {
                        let _ = read_value(r, 9)?;
                    }
                }
                other => return Err(GgufError::UnsupportedValueType(other)),
            }
            Ok(KvValue::ArrayLen(count))
        }
        10 => Ok(KvValue::Uint(read_u64(r)?)),
        11 => Ok(KvValue::Int(read_u64(r)? as i64)),
        12 => Ok(KvValue::Float(f64::from_bits(read_u64(r)?))),
        other => Err(GgufError::UnsupportedValueType(other)),
    }
}

pub fn parse_gguf_file(path: &Path) -> Result<GgufSummary, GgufError> {
    let file = File::open(path)?;
    let file_bytes = file.metadata()?.len();
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    parse_gguf_reader(&mut reader, path.display().to_string(), file_bytes)
}

pub fn parse_gguf_reader<R: Read + Seek>(
    r: &mut R,
    file_label: String,
    file_bytes: u64,
) -> Result<GgufSummary, GgufError> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Err(GgufError::BadMagic(magic));
    }

    let version = read_u32(r)?;
    if version < 2 || version > 3 {
        return Err(GgufError::UnsupportedVersion(version));
    }

    let tensor_count = read_u64(r)?;
    let kv_count = read_u64(r)?;

    let mut kvs: BTreeMap<String, KvValue> = BTreeMap::new();
    for _ in 0..kv_count {
        let key = read_string(r)?;
        let vtype = read_u32(r)?;
        let val = read_value(r, vtype)?;
        kvs.insert(key, val);
    }

    let get_u64 = |k: &str| -> u64 {
        match kvs.get(k) {
            Some(KvValue::Uint(v)) => *v,
            Some(KvValue::Int(v)) if *v >= 0 => *v as u64,
            Some(KvValue::ArrayLen(v)) => *v,
            _ => 0,
        }
    };

    let arch = match kvs.get("general.architecture") {
        Some(KvValue::Str(s)) => s.clone(),
        _ => "unknown".to_string(),
    };

    let n_layers = get_u64(&format!("{arch}.block_count"));
    let d_model = get_u64(&format!("{arch}.embedding_length"));
    let ffn = get_u64(&format!("{arch}.feed_forward_length"));
    let n_heads = get_u64(&format!("{arch}.attention.head_count"));
    let n_kv_heads = {
        let v = get_u64(&format!("{arch}.attention.head_count_kv"));
        if v == 0 { n_heads } else { v }
    };
    let context_length = get_u64(&format!("{arch}.context_length"));
    let mut vocab_size = get_u64(&format!("{arch}.vocab_size"));
    if vocab_size == 0 {
        vocab_size = get_u64("tokenizer.ggml.tokens");
    }
    let head_dim = {
        let explicit = get_u64(&format!("{arch}.attention.key_length"));
        if explicit > 0 {
            explicit
        } else if n_heads > 0 {
            d_model / n_heads
        } else {
            0
        }
    };

    let mut by_type: BTreeMap<String, TypeGroup> = BTreeMap::new();
    let mut total_params = 0u64;
    let mut embed_params = 0u64;
    let mut norm_params = 0u64;
    let mut backbone_params = 0u64;

    for _ in 0..tensor_count {
        let name = read_string(r)?;
        let n_dims = read_u32(r)? as usize;
        let mut dims = Vec::with_capacity(n_dims);
        for _ in 0..n_dims {
            dims.push(read_u64(r)?);
        }
        let ggml_type = read_u32(r)?;
        let offset = read_u64(r)?;

        let info = TensorInfo {
            name,
            dims,
            ggml_type,
            offset,
        };
        let elems = info.n_elements();
        let bytes = info.byte_size();
        total_params = total_params.saturating_add(elems);

        if info.name.contains("embd") || info.name == "output.weight" {
            embed_params = embed_params.saturating_add(elems);
        } else if info.name.contains("norm") || info.dims.len() == 1 {
            norm_params = norm_params.saturating_add(elems);
        } else {
            backbone_params = backbone_params.saturating_add(elems);
        }

        let tname = ggml_type_name(ggml_type);
        let key = if tname == "UNKNOWN" {
            format!("TYPE_{ggml_type}")
        } else {
            tname.to_string()
        };
        let entry = by_type.entry(key).or_default();
        entry.count += 1;
        entry.elements = entry.elements.saturating_add(elems);
        entry.bytes = entry.bytes.saturating_add(bytes);
    }

    // little-gemm projections:
    // - t2 ternary backbone: 2.125 bpw (34 bytes per 128 elements)
    // - q8 embed/head: 8.5 bpw (34 bytes per 32 elements)
    // - FP32 norms: 4 bytes per element
    let little_gemm_t2_bytes = backbone_params.div_ceil(128).saturating_mul(34);
    let little_gemm_q8_embed_bytes = embed_params.div_ceil(32).saturating_mul(34);
    let little_gemm_norm_bytes = norm_params.saturating_mul(4);
    let little_gemm_total_bytes = little_gemm_t2_bytes
        .saturating_add(little_gemm_q8_embed_bytes)
        .saturating_add(little_gemm_norm_bytes);

    // FP16 KV cache: 2 (K+V) * n_layers * n_kv_heads * head_dim * ctx * 2 bytes
    let kv_per_tok = 2u64
        .saturating_mul(n_layers)
        .saturating_mul(n_kv_heads)
        .saturating_mul(head_dim)
        .saturating_mul(2);
    let kv_fp16_c2048_bytes = kv_per_tok.saturating_mul(2048);
    let kv_fp16_c65536_bytes = kv_per_tok.saturating_mul(65536);

    Ok(GgufSummary {
        file: file_label,
        file_bytes,
        version,
        tensor_count,
        kv_count,
        arch,
        n_layers,
        d_model,
        ffn,
        n_heads,
        n_kv_heads,
        head_dim,
        vocab_size,
        context_length,
        total_params,
        embed_params,
        norm_params,
        backbone_params,
        by_type,
        little_gemm_t2_bytes,
        little_gemm_q8_embed_bytes,
        little_gemm_norm_bytes,
        little_gemm_total_bytes,
        kv_fp16_c2048_bytes,
        kv_fp16_c65536_bytes,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

impl GgufSummary {
    pub fn to_json_line(&self) -> String {
        let mut types_json = String::from("{");
        for (i, (k, v)) in self.by_type.iter().enumerate() {
            if i > 0 {
                types_json.push(',');
            }
            types_json.push_str(&format!(
                "\"{}\":{{\"count\":{},\"elements\":{},\"bytes\":{}}}",
                json_escape(k),
                v.count,
                v.elements,
                v.bytes
            ));
        }
        types_json.push('}');

        format!(
            "[mei-gguf] {{\"file\":\"{}\",\"file_bytes\":{},\"version\":{},\"arch\":\"{}\",\"n_layers\":{},\"d_model\":{},\"ffn\":{},\"n_heads\":{},\"n_kv_heads\":{},\"head_dim\":{},\"vocab_size\":{},\"context_length\":{},\"tensor_count\":{},\"total_params\":{},\"backbone_params\":{},\"embed_params\":{},\"norm_params\":{},\"by_type\":{},\"little_gemm_t2_bytes\":{},\"little_gemm_q8_embed_bytes\":{},\"little_gemm_norm_bytes\":{},\"little_gemm_total_bytes\":{},\"kv_fp16_c2048_bytes\":{},\"kv_fp16_c65536_bytes\":{}}}",
            json_escape(&self.file),
            self.file_bytes,
            self.version,
            json_escape(&self.arch),
            self.n_layers,
            self.d_model,
            self.ffn,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.vocab_size,
            self.context_length,
            self.tensor_count,
            self.total_params,
            self.backbone_params,
            self.embed_params,
            self.norm_params,
            types_json,
            self.little_gemm_t2_bytes,
            self.little_gemm_q8_embed_bytes,
            self.little_gemm_norm_bytes,
            self.little_gemm_total_bytes,
            self.kv_fp16_c2048_bytes,
            self.kv_fp16_c65536_bytes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    #[test]
    fn parses_synthetic_gguf_v3() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version
        buf.extend_from_slice(&3u64.to_le_bytes()); // tensor_count
        buf.extend_from_slice(&6u64.to_le_bytes()); // kv_count

        // 1. general.architecture = "qwen3"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, "qwen3");

        // 2. qwen3.block_count = 28
        push_str(&mut buf, "qwen3.block_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&28u32.to_le_bytes());

        // 3. qwen3.embedding_length = 2048
        push_str(&mut buf, "qwen3.embedding_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2048u32.to_le_bytes());

        // 4. qwen3.feed_forward_length = 6144
        push_str(&mut buf, "qwen3.feed_forward_length");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&6144u32.to_le_bytes());

        // 5. qwen3.attention.head_count = 16
        push_str(&mut buf, "qwen3.attention.head_count");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&16u32.to_le_bytes());

        // 6. qwen3.attention.head_count_kv = 4
        push_str(&mut buf, "qwen3.attention.head_count_kv");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());

        // Tensor 1: token_embd.weight [2048, 1024] Q8_0 (type 8)
        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&1024u64.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 2: blk.0.attn_q.weight [2048, 2048] TQ2_0 (type 35)
        push_str(&mut buf, "blk.0.attn_q.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&35u32.to_le_bytes());
        buf.extend_from_slice(&4096u64.to_le_bytes());

        // Tensor 3: blk.0.attn_norm.weight [2048] F32 (type 0)
        push_str(&mut buf, "blk.0.attn_norm.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&2048u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        buf.extend_from_slice(&8192u64.to_le_bytes());

        let len = buf.len() as u64;
        let mut cur = Cursor::new(buf);
        let summary = parse_gguf_reader(&mut cur, "synthetic.gguf".into(), len).unwrap();

        assert_eq!(summary.version, 3);
        assert_eq!(summary.arch, "qwen3");
        assert_eq!(summary.n_layers, 28);
        assert_eq!(summary.d_model, 2048);
        assert_eq!(summary.ffn, 6144);
        assert_eq!(summary.n_heads, 16);
        assert_eq!(summary.n_kv_heads, 4);
        assert_eq!(summary.head_dim, 128);
        assert_eq!(summary.tensor_count, 3);
        assert_eq!(summary.embed_params, 2048 * 1024);
        assert_eq!(summary.backbone_params, 2048 * 2048);
        assert_eq!(summary.norm_params, 2048);
        assert!(summary.to_json_line().starts_with("[mei-gguf] {"));
    }

    #[test]
    fn recognizes_pq2_0_layout_and_repacks_to_gemm_t2() {
        assert_eq!(ggml_type_name(40), "PQ2_0");
        assert_eq!(ggml_type_layout(40), (128, 34));

        // Build a deterministic g128 PQ2_0 block: codes cycle 0 (-1), 1 (0), 2 (+1), 3 (reserved -> 0)
        let mut pq2 = [0u8; 34];
        let mut expected = [0i8; 128];
        for idx in 0..128 {
            let raw_code = (idx % 4) as u8;
            pq2[idx / 4] |= raw_code << ((idx % 4) * 2);
            expected[idx] = match raw_code {
                0 => -1,
                1 | 3 => 0,
                2 => 1,
                _ => unreachable!(),
            };
        }
        let scale_bits: u16 = 0x3C00; // 1.0 in FP16
        pq2[32..34].copy_from_slice(&scale_bits.to_le_bytes());

        let t2 = repack_pq2_to_gemm_t2(&pq2);
        assert_eq!(t2.scale_f16, scale_bits);
        for idx in 0..128 {
            assert_eq!(unpack_gemm_t2_weight(&t2, idx), expected[idx], "mismatch at idx {idx}");
        }
    }
}
