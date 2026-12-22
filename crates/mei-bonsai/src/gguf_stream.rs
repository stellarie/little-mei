//! Streaming GGUF v2/v3 reader and `TYPE_142` (`PQ2_0`) -> `little-vk` `t2` repacker.
//!
//! Reads one tensor at a time from disk so Host RAM stays tiny (~100-150 MB).

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use little_vk::pack::f16_to_f32;
use mei_gguf::{GgufError, KvValue, TensorInfo};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_PQ2_0: u32 = 142;
pub const PQ2_BLOCK_ELEMS: usize = 128;
pub const PQ2_BLOCK_BYTES: usize = 34;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pq2Layout {
    /// `[scale_f16 (2B), packed_codes (32B)]`
    ScaleFirst,
    /// `[packed_codes (32B), scale_f16 (2B)]`
    ScaleLast,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pq2CodeMap {
    /// `0 => -1, 1 => 0, 2 => +1` (already `little-vk` `t2` code!)
    ZeroNegOne,
    /// Two's complement / signed 2-bit or `{0 => 0, 1 => +1, 2 => -1, 3 => -1}`
    ZeroIsZero,
}

#[derive(Debug, Clone)]
pub struct Pq2Inspection {
    pub layout: Pq2Layout,
    pub code_map: Pq2CodeMap,
    pub blocks_checked: usize,
    pub scale_first_finite_pos: usize,
    pub scale_last_finite_pos: usize,
    pub scale_first_mean: f64,
    pub scale_last_mean: f64,
    pub code_hist: [u64; 4],
}

pub struct GgufStream {
    pub version: u32,
    pub kvs: BTreeMap<String, KvValue>,
    pub tensors: BTreeMap<String, TensorInfo>,
    pub data_offset: u64,
    file: File,
    cached_tensors: BTreeMap<String, Vec<u8>>,
    row_scratch: Vec<u8>,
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

impl GgufStream {
    pub fn open(path: &Path) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let mut r = BufReader::with_capacity(64 * 1024, file);

        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(GgufError::BadMagic(magic));
        }

        let version = read_u32(&mut r)?;
        if !(2..=3).contains(&version) {
            return Err(GgufError::UnsupportedVersion(version));
        }

        let tensor_count = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;

        let mut kvs = BTreeMap::new();
        for _ in 0..kv_count {
            let key = read_string(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let val = read_value(&mut r, vtype)?;
            kvs.insert(key, val);
        }

        let mut tensors = BTreeMap::new();
        for _ in 0..tensor_count {
            let name = read_string(&mut r)?;
            let n_dims = read_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut r)?);
            }
            let ggml_type = read_u32(&mut r)?;
            let offset = read_u64(&mut r)?;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                },
            );
        }

        let alignment = match kvs.get("general.alignment") {
            Some(KvValue::Uint(v)) if *v > 0 => *v,
            _ => 32,
        };
        let pos = r.stream_position()?;
        let data_offset = ((pos + alignment - 1) / alignment) * alignment;

        let file = r.into_inner();
        Ok(Self {
            version,
            kvs,
            tensors,
            data_offset,
            file,
            cached_tensors: BTreeMap::new(),
            row_scratch: Vec::new(),
        })
    }

    pub fn get_u64(&self, k: &str) -> u64 {
        match self.kvs.get(k) {
            Some(KvValue::Uint(v)) => *v,
            Some(KvValue::Int(v)) if *v >= 0 => *v as u64,
            Some(KvValue::ArrayLen(v)) => *v,
            _ => 0,
        }
    }

    pub fn get_f64(&self, k: &str) -> Option<f64> {
        match self.kvs.get(k) {
            Some(KvValue::Float(v)) => Some(*v),
            _ => None,
        }
    }

    pub fn get_str(&self, k: &str) -> Option<&str> {
        match self.kvs.get(k) {
            Some(KvValue::Str(s)) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn tensor_byte_size(info: &TensorInfo) -> u64 {
        let n = info.n_elements();
        match info.ggml_type {
            GGML_TYPE_F32 => n * 4,
            GGML_TYPE_PQ2_0 => n.div_ceil(PQ2_BLOCK_ELEMS as u64) * (PQ2_BLOCK_BYTES as u64),
            _ => info.byte_size(),
        }
    }

    pub fn read_tensor_bytes(&mut self, name: &str) -> Result<Vec<u8>, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?
            .clone();
        let nbytes = Self::tensor_byte_size(&info) as usize;
        let mut buf = vec![0u8; nbytes];
        self.file
            .seek(SeekFrom::Start(self.data_offset + info.offset))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("read {name}: {e}"))?;
        Ok(buf)
    }

    /// Reads a contiguous range of rows `[row_start .. row_start + row_count)` of a `TYPE_142`
    /// 2D tensor `[N, K]` into `dst` (which must have length `row_count * (K/128) * 34`).
    pub fn read_pq2_rows_into(
        &mut self,
        name: &str,
        row_start: usize,
        row_count: usize,
        k: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let nb = k / PQ2_BLOCK_ELEMS;
        let row_bytes = nb * PQ2_BLOCK_BYTES;
        let nbytes = row_count * row_bytes;
        assert_eq!(dst.len(), nbytes);
        let off = self.data_offset + info.offset + (row_start * row_bytes) as u64;
        self.file
            .seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek {name}[{row_start}..]: {e}"))?;
        self.file
            .read_exact(dst)
            .map_err(|e| format!("read {name}[{row_start}..]: {e}"))?;
        Ok(())
    }

    pub fn read_f32_tensor(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let raw = self.read_tensor_bytes(name)?;
        if raw.len() % 4 != 0 {
            return Err(format!("tensor {name} byte len {} not multiple of 4", raw.len()));
        }
        let mut out = Vec::with_capacity(raw.len() / 4);
        for chunk in raw.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    /// Loads a tensor's raw bytes into RAM if its byte size is `<= max_bytes`.
    /// Returns `Ok(true)` if cached, `Ok(false)` if skipped due to size limit.
    pub fn cache_tensor(&mut self, name: &str, max_bytes: usize) -> Result<bool, String> {
        if self.cached_tensors.contains_key(name) {
            return Ok(true);
        }
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let nbytes = Self::tensor_byte_size(info) as usize;
        if nbytes > max_bytes {
            return Ok(false);
        }
        let bytes = self.read_tensor_bytes(name)?;
        self.cached_tensors.insert(name.to_string(), bytes);
        Ok(true)
    }

    /// Reads a single row of a `TYPE_142` (`PQ2_0`) 2D tensor `[N, K]` (GGUF dims `[K, N]`)
    /// and dequantizes it directly into `out[0..K]`.
    pub fn read_pq2_row_f32(
        &mut self,
        name: &str,
        row: usize,
        k: usize,
        layout: Pq2Layout,
        code_map: Pq2CodeMap,
        out: &mut [f32],
    ) -> Result<(), String> {
        let nb = k / PQ2_BLOCK_ELEMS;
        let row_bytes = nb * PQ2_BLOCK_BYTES;
        let row_off = row * row_bytes;
        if let Some(cached) = self.cached_tensors.get(name) {
            let end = row_off + row_bytes;
            if end > cached.len() {
                return Err(format!(
                    "cached tensor {name} out of bounds: row={row} end={end} > len={}",
                    cached.len()
                ));
            }
            dequant_pq2_row(&cached[row_off..end], layout, code_map, &mut out[..k]);
            return Ok(());
        }
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?;
        let off = self.data_offset + info.offset + row_off as u64;
        if self.row_scratch.len() < row_bytes {
            self.row_scratch.resize(row_bytes, 0);
        }
        let raw = &mut self.row_scratch[..row_bytes];
        self.file
            .seek(SeekFrom::Start(off))
            .map_err(|e| format!("seek {name}[{row}]: {e}"))?;
        self.file
            .read_exact(raw)
            .map_err(|e| format!("read {name}[{row}]: {e}"))?;
        dequant_pq2_row(raw, layout, code_map, &mut out[..k]);
        Ok(())
    }

    /// Inspects the first `max_blocks` blocks of a `TYPE_142` tensor to verify
    /// whether the FP16 scale is at bytes `[0..2]` (`ScaleFirst`) or `[32..34]` (`ScaleLast`),
    /// and collects the 2-bit code histogram.
    pub fn inspect_pq2_tensor(
        &mut self,
        name: &str,
        max_blocks: usize,
    ) -> Result<Pq2Inspection, String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor: {name}"))?
            .clone();
        let total_blocks = (info.n_elements() as usize) / PQ2_BLOCK_ELEMS;
        let n_blocks = total_blocks.min(max_blocks);
        let mut raw = vec![0u8; n_blocks * PQ2_BLOCK_BYTES];
        self.file
            .seek(SeekFrom::Start(self.data_offset + info.offset))
            .map_err(|e| format!("seek {name}: {e}"))?;
        self.file
            .read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;

        let mut sf_ok = 0usize;
        let mut sl_ok = 0usize;
        let mut sf_sum = 0.0f64;
        let mut sl_sum = 0.0f64;

        for b in 0..n_blocks {
            let blk = &raw[b * PQ2_BLOCK_BYTES..(b + 1) * PQ2_BLOCK_BYTES];
            let s_first = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
            let s_last = f16_to_f32(u16::from_le_bytes([blk[32], blk[33]]));
            if s_first.is_finite() && s_first > 0.0 && s_first < 10.0 {
                sf_ok += 1;
                sf_sum += s_first as f64;
            }
            if s_last.is_finite() && s_last > 0.0 && s_last < 10.0 {
                sl_ok += 1;
                sl_sum += s_last as f64;
            }
        }

        let layout = if sf_ok >= sl_ok {
            Pq2Layout::ScaleFirst
        } else {
            Pq2Layout::ScaleLast
        };

        let mut code_hist = [0u64; 4];
        for b in 0..n_blocks {
            let blk = &raw[b * PQ2_BLOCK_BYTES..(b + 1) * PQ2_BLOCK_BYTES];
            let codes = match layout {
                Pq2Layout::ScaleFirst => &blk[2..34],
                Pq2Layout::ScaleLast => &blk[0..32],
            };
            for &byte in codes {
                code_hist[(byte & 3) as usize] += 1;
                code_hist[((byte >> 2) & 3) as usize] += 1;
                code_hist[((byte >> 4) & 3) as usize] += 1;
                code_hist[((byte >> 6) & 3) as usize] += 1;
            }
        }

        // If code 3 is rare/absent (ternary in {0, 1, 2}), it's ZeroNegOne (0=>-1, 1=>0, 2=>+1).
        let code_map = if code_hist[3] <= code_hist[1] / 10 {
            Pq2CodeMap::ZeroNegOne
        } else {
            Pq2CodeMap::ZeroIsZero
        };

        Ok(Pq2Inspection {
            layout,
            code_map,
            blocks_checked: n_blocks,
            scale_first_finite_pos: sf_ok,
            scale_last_finite_pos: sl_ok,
            scale_first_mean: if sf_ok > 0 { sf_sum / sf_ok as f64 } else { 0.0 },
            scale_last_mean: if sl_ok > 0 { sl_sum / sl_ok as f64 } else { 0.0 },
            code_hist,
        })
    }
}

#[inline]
fn map_code_to_t2(raw_code: u8, code_map: Pq2CodeMap) -> u32 {
    match code_map {
        Pq2CodeMap::ZeroNegOne => {
            // 0 => -1 (t2=0), 1 => 0 (t2=1), 2 => +1 (t2=2), 3 => 0 (t2=1)
            if raw_code == 3 { 1 } else { raw_code as u32 }
        }
        Pq2CodeMap::ZeroIsZero => {
            // 0 => 0 (t2=1), 1 => +1 (t2=2), 2/3 => -1 (t2=0)
            match raw_code {
                0 => 1,
                1 => 2,
                _ => 0,
            }
        }
    }
}

pub fn dequant_pq2_row(raw: &[u8], layout: Pq2Layout, code_map: Pq2CodeMap, out: &mut [f32]) {
    let nb = out.len() / PQ2_BLOCK_ELEMS;
    for b in 0..nb {
        let blk = &raw[b * PQ2_BLOCK_BYTES..(b + 1) * PQ2_BLOCK_BYTES];
        let (scale_u16, codes) = match layout {
            Pq2Layout::ScaleFirst => (u16::from_le_bytes([blk[0], blk[1]]), &blk[2..34]),
            Pq2Layout::ScaleLast => (u16::from_le_bytes([blk[32], blk[33]]), &blk[0..32]),
        };
        let scale = f16_to_f32(scale_u16);
        let base = b * PQ2_BLOCK_ELEMS;
        for byte_idx in 0..32 {
            let byte = codes[byte_idx];
            for s in 0..4 {
                let raw_c = (byte >> (2 * s)) & 3;
                let t2_c = map_code_to_t2(raw_c, code_map) as i32 - 1;
                out[base + byte_idx * 4 + s] = (t2_c as f32) * scale;
            }
        }
    }
}

/// Repacks a `TYPE_142` (`PQ2_0`) 2D tensor `[N, K]` (where `K % 128 == 0`) directly into
/// `little-vk` `t2` `u32` dot4 words `[N, K/16]` and FP16 scales `[N, K/128]`.
///
/// `little-vk` `gemm_t2.comp` layout:
/// For each 16-element word `w` (`0..K/16`), value `16*w + 4*p + b` (`p=0..4, b=0..4`)
/// sits at bits `8*b + 2*p` in `words[r * (K/16) + w]`, with code in `{0, 1, 2}` for `{-1, 0, +1}`.
pub fn repack_pq2_to_vk_t2(
    raw: &[u8],
    n: usize,
    k: usize,
    layout: Pq2Layout,
    code_map: Pq2CodeMap,
) -> (Vec<u32>, Vec<u16>) {
    assert_eq!(k % PQ2_BLOCK_ELEMS, 0, "K must be multiple of 128");
    let nb = k / PQ2_BLOCK_ELEMS;
    let nw = k / 16;
    assert_eq!(raw.len(), n * nb * PQ2_BLOCK_BYTES);

    let mut words = vec![0u32; n * nw];
    let mut scales = vec![0u16; n * nb];

    for r in 0..n {
        for blk in 0..nb {
            let blk_off = (r * nb + blk) * PQ2_BLOCK_BYTES;
            let block = &raw[blk_off..blk_off + PQ2_BLOCK_BYTES];
            let (scale_u16, codes) = match layout {
                Pq2Layout::ScaleFirst => (u16::from_le_bytes([block[0], block[1]]), &block[2..34]),
                Pq2Layout::ScaleLast => (u16::from_le_bytes([block[32], block[33]]), &block[0..32]),
            };
            scales[r * nb + blk] = scale_u16;

            let wbase = r * nw + blk * 8;
            // Each 128-element block = 8 u32 words (16 elements per word = 4 input bytes per word)
            for w in 0..8 {
                let mut word = 0u32;
                // p = 0..4 corresponds to 4 sequential input bytes codes[w*4 + p]
                for p in 0..4 {
                    let byte = codes[w * 4 + p];
                    for b in 0..4 {
                        let raw_c = (byte >> (2 * b)) & 3;
                        let c = map_code_to_t2(raw_c, code_map);
                        word |= c << (8 * b + 2 * p);
                    }
                }
                words[wbase + w] = word;
            }
        }
    }

    (words, scales)
}

#[cfg(test)]
mod tests {
    use super::*;
    use little_vk::pack::pack_t2;

    #[test]
    fn repack_pq2_matches_little_vk_pack_t2() {
        let n = 2;
        let k = 128;
        let mut codes_flat = vec![0u8; n * k];
        for i in 0..codes_flat.len() {
            codes_flat[i] = (i % 3) as u8;
        }
        let expected_words = pack_t2(&codes_flat, n, k);

        // Build ScaleFirst PQ2_0 bytes
        let mut raw = vec![0u8; n * PQ2_BLOCK_BYTES];
        for r in 0..n {
            let off = r * PQ2_BLOCK_BYTES;
            raw[off] = 0x00;
            raw[off + 1] = 0x3c; // 1.0 in f16
            for idx in 0..128 {
                raw[off + 2 + idx / 4] |= (codes_flat[r * k + idx] & 3) << ((idx % 4) * 2);
            }
        }

        let (words, scales) = repack_pq2_to_vk_t2(
            &raw,
            n,
            k,
            Pq2Layout::ScaleFirst,
            Pq2CodeMap::ZeroNegOne,
        );
        assert_eq!(words, expected_words);
        assert_eq!(scales, vec![0x3c00, 0x3c00]);
    }
}
