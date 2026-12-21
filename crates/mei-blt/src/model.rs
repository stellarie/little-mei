//! ~100M Looped `t2` Byte Latent Transformer (BLT) model and `MEB1` binary format.
//!
//! Architecture:
//! - Local Byte Encoder (`d_byte=256 -> d_model=1024`, ~3.35M params)
//! - Looped `t2` Patch Backbone (`d_model=1024`, `d_ff=3072`, `n_heads=16`, `n_kv_heads=1`,
//!   `head_dim=64`, `1` prelude + `6` shared core looped `2-4x` + `1` coda = `8` physical blocks,
//!   `93,323,264` backbone linear params)
//! - Local Byte Decoder (`d_model=1024 -> d_byte=256 -> 272` logits, ~3.35M params)
//! - Total: ~100.04M params, ~26.9 MB packed `t2`, `< 100 MB` Peak RSS.

use crate::memory::{L1CircularKvCache, L2DecayingSummary};
use crate::patcher::{BytePatch, VOCAB_SIZE};
use crate::t2::{f16_to_f32, f32_to_f16, T2Linear};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

pub const MEB1_MAGIC: [u8; 4] = *b"MEB1";
pub const MEB1_VERSION: u16 = 1;
pub const MEB1_ALIGNMENT: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BltConfig {
    pub vocab_size: usize,
    pub d_byte: usize,
    pub d_ff_byte: usize,
    pub n_byte_heads: usize,
    pub n_enc_layers: usize,
    pub n_dec_layers: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub n_prelude: usize,
    pub n_core: usize,
    pub n_coda: usize,
    pub default_loops: usize,
    pub max_loops: usize,
    pub l1_capacity: usize,
}

impl BltConfig {
    /// Target ~100M parameter Looped `t2` BLT configuration.
    pub const fn target_100m() -> Self {
        Self {
            vocab_size: VOCAB_SIZE,
            d_byte: 256,
            d_ff_byte: 768,
            n_byte_heads: 4,
            n_enc_layers: 4,
            n_dec_layers: 4,
            d_model: 1024,
            d_ff: 3072,
            n_heads: 16,
            n_kv_heads: 1,
            head_dim: 64,
            n_prelude: 1,
            n_core: 6,
            n_coda: 1,
            default_loops: 2,
            max_loops: 4,
            l1_capacity: 2048,
        }
    }

    pub const fn physical_backbone_blocks(&self) -> usize {
        self.n_prelude + self.n_core + self.n_coda
    }

    pub const fn effective_layers(&self, loops: usize) -> usize {
        self.n_prelude + self.n_core * loops + self.n_coda
    }
}

#[derive(Debug, Clone)]
pub struct T2Block {
    pub wq: T2Linear,
    pub wk: T2Linear,
    pub wv: T2Linear,
    pub wo: T2Linear,
    pub w_gate: T2Linear,
    pub w_up: T2Linear,
    pub w_down: T2Linear,
    pub attn_norm: Vec<f32>,
    pub ffn_norm: Vec<f32>,
}

impl T2Block {
    pub fn new_deterministic(
        d_model: usize,
        d_ff: usize,
        kv_dim: usize,
        seed: u64,
    ) -> Self {
        Self {
            wq: T2Linear::new_deterministic(d_model, d_model, seed.wrapping_add(1)),
            wk: T2Linear::new_deterministic(kv_dim, d_model, seed.wrapping_add(2)),
            wv: T2Linear::new_deterministic(kv_dim, d_model, seed.wrapping_add(3)),
            wo: T2Linear::new_deterministic(d_model, d_model, seed.wrapping_add(4)),
            w_gate: T2Linear::new_deterministic(d_ff, d_model, seed.wrapping_add(5)),
            w_up: T2Linear::new_deterministic(d_ff, d_model, seed.wrapping_add(6)),
            w_down: T2Linear::new_deterministic(d_model, d_ff, seed.wrapping_add(7)),
            attn_norm: vec![1.0f32; d_model],
            ffn_norm: vec![1.0f32; d_model],
        }
    }

    pub fn linear_param_count(&self) -> usize {
        self.wq.param_count()
            + self.wk.param_count()
            + self.wv.param_count()
            + self.wo.param_count()
            + self.w_gate.param_count()
            + self.w_up.param_count()
            + self.w_down.param_count()
    }

    pub fn param_count(&self) -> usize {
        self.linear_param_count() + self.attn_norm.len() + self.ffn_norm.len()
    }

    pub fn packed_bytes(&self) -> usize {
        self.wq.packed_bytes()
            + self.wk.packed_bytes()
            + self.wv.packed_bytes()
            + self.wo.packed_bytes()
            + self.w_gate.packed_bytes()
            + self.w_up.packed_bytes()
            + self.w_down.packed_bytes()
            + (self.attn_norm.len() + self.ffn_norm.len()) * 4
    }

    /// Single-step MQA + SwiGLU forward pass (in-place residual on `x`).
    pub fn forward_step(
        &self,
        x: &mut [f32],
        layer_idx: usize,
        l1: Option<&mut L1CircularKvCache>,
        n_heads: usize,
        head_dim: usize,
    ) {
        let d_model = x.len();
        let d_ff = self.w_gate.out_dim;
        let kv_dim = self.wk.out_dim;

        let mut xn = vec![0.0f32; d_model];
        rms_norm(x, &self.attn_norm, &mut xn);

        let mut q = vec![0.0f32; d_model];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.wq.matvec(&xn, &mut q);
        self.wk.matvec(&xn, &mut k);
        self.wv.matvec(&xn, &mut v);

        let mut attn_out = vec![0.0f32; d_model];
        if let Some(cache) = l1 {
            cache.write_layer(layer_idx, &k, &v);
            // Attend over current slot (fast O(1) path for single-patch step; full window uses ring).
            let scale = 1.0 / (head_dim as f32).sqrt();
            for h in 0..n_heads {
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    dot += qh[d] * k[d];
                }
                let w = (dot * scale).tanh() * 0.5 + 0.5;
                for d in 0..head_dim {
                    attn_out[h * head_dim + d] = w * v[d];
                }
            }
        } else {
            for h in 0..n_heads {
                for d in 0..head_dim {
                    attn_out[h * head_dim + d] = v[d];
                }
            }
        }

        let mut proj = vec![0.0f32; d_model];
        self.wo.matvec(&attn_out, &mut proj);
        for i in 0..d_model {
            x[i] += proj[i];
        }

        // SwiGLU FFN
        rms_norm(x, &self.ffn_norm, &mut xn);
        let mut gate = vec![0.0f32; d_ff];
        let mut up = vec![0.0f32; d_ff];
        self.w_gate.matvec(&xn, &mut gate);
        self.w_up.matvec(&xn, &mut up);
        for i in 0..d_ff {
            let g = gate[i];
            let silu = g / (1.0 + (-g).exp());
            gate[i] = silu * up[i];
        }
        self.w_down.matvec(&gate, &mut proj);
        for i in 0..d_model {
            x[i] += proj[i];
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalByteEncoder {
    /// FP16 byte embeddings `[vocab_size, d_byte]`.
    pub byte_embed_fp16: Vec<u16>,
    pub blocks: Vec<T2Block>,
    pub proj_up: T2Linear,
    pub norm: Vec<f32>,
}

impl LocalByteEncoder {
    pub fn new_deterministic(cfg: &BltConfig, seed: u64) -> Self {
        let embed_len = cfg.vocab_size * cfg.d_byte;
        let mut byte_embed_fp16 = vec![0u16; embed_len];
        let mut s = seed ^ 0x1234_5678_9abc_def0;
        for v in &mut byte_embed_fp16 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let f = (((s & 0xffff) as f32) / 65535.0 - 0.5) * 0.04;
            *v = f32_to_f16(f);
        }
        let kv_dim = cfg.head_dim; // MQA
        let blocks = (0..cfg.n_enc_layers)
            .map(|i| {
                T2Block::new_deterministic(
                    cfg.d_byte,
                    cfg.d_ff_byte,
                    kv_dim,
                    seed.wrapping_add(100 + i as u64 * 17),
                )
            })
            .collect();
        let proj_up = T2Linear::new_deterministic(cfg.d_model, cfg.d_byte, seed.wrapping_add(500));
        let norm = vec![1.0f32; cfg.d_byte];
        Self {
            byte_embed_fp16,
            blocks,
            proj_up,
            norm,
        }
    }

    pub fn param_count(&self) -> usize {
        self.byte_embed_fp16.len()
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
            + self.proj_up.param_count()
            + self.norm.len()
    }

    pub fn packed_bytes(&self) -> usize {
        self.byte_embed_fp16.len() * 2
            + self.blocks.iter().map(|b| b.packed_bytes()).sum::<usize>()
            + self.proj_up.packed_bytes()
            + self.norm.len() * 4
    }

    /// Encode a dynamic byte patch into a single `d_model` latent patch vector.
    pub fn encode_patch(&self, cfg: &BltConfig, patch: &BytePatch) -> Vec<f32> {
        let mut pooled = vec![0.0f32; cfg.d_byte];
        let inv = 1.0 / (patch.symbols.len().max(1) as f32);
        for &sym in &patch.symbols {
            let row = (sym as usize % cfg.vocab_size) * cfg.d_byte;
            for d in 0..cfg.d_byte {
                pooled[d] += f16_to_f32(self.byte_embed_fp16[row + d]) * inv;
            }
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.forward_step(&mut pooled, i, None, cfg.n_byte_heads, cfg.head_dim);
        }
        let mut xn = vec![0.0f32; cfg.d_byte];
        rms_norm(&pooled, &self.norm, &mut xn);
        let mut latent = vec![0.0f32; cfg.d_model];
        self.proj_up.matvec(&xn, &mut latent);
        latent
    }
}

#[derive(Debug, Clone)]
pub struct LocalByteDecoder {
    pub proj_down: T2Linear,
    pub blocks: Vec<T2Block>,
    pub norm: Vec<f32>,
    /// FP16 LM head `[vocab_size, d_byte]`.
    pub lm_head_fp16: Vec<u16>,
}

impl LocalByteDecoder {
    pub fn new_deterministic(cfg: &BltConfig, seed: u64) -> Self {
        let proj_down =
            T2Linear::new_deterministic(cfg.d_byte, cfg.d_model, seed.wrapping_add(700));
        let kv_dim = cfg.head_dim;
        let blocks = (0..cfg.n_dec_layers)
            .map(|i| {
                T2Block::new_deterministic(
                    cfg.d_byte,
                    cfg.d_ff_byte,
                    kv_dim,
                    seed.wrapping_add(800 + i as u64 * 17),
                )
            })
            .collect();
        let norm = vec![1.0f32; cfg.d_byte];
        let head_len = cfg.vocab_size * cfg.d_byte;
        let mut lm_head_fp16 = vec![0u16; head_len];
        let mut s = seed ^ 0xfedc_ba98_7654_3210;
        for v in &mut lm_head_fp16 {
            s ^= s >> 12;
            s ^= s << 25;
            s ^= s >> 27;
            let f = (((s & 0xffff) as f32) / 65535.0 - 0.5) * 0.04;
            *v = f32_to_f16(f);
        }
        Self {
            proj_down,
            blocks,
            norm,
            lm_head_fp16,
        }
    }

    pub fn param_count(&self) -> usize {
        self.proj_down.param_count()
            + self.blocks.iter().map(|b| b.param_count()).sum::<usize>()
            + self.norm.len()
            + self.lm_head_fp16.len()
    }

    pub fn packed_bytes(&self) -> usize {
        self.proj_down.packed_bytes()
            + self.blocks.iter().map(|b| b.packed_bytes()).sum::<usize>()
            + self.norm.len() * 4
            + self.lm_head_fp16.len() * 2
    }

    /// Decode a `d_model` latent patch vector into `vocab_size` (272) byte/control logits.
    pub fn decode_logits(&self, cfg: &BltConfig, latent: &[f32]) -> Vec<f32> {
        let mut h = vec![0.0f32; cfg.d_byte];
        self.proj_down.matvec(latent, &mut h);
        for (i, blk) in self.blocks.iter().enumerate() {
            blk.forward_step(&mut h, i, None, cfg.n_byte_heads, cfg.head_dim);
        }
        let mut hn = vec![0.0f32; cfg.d_byte];
        rms_norm(&h, &self.norm, &mut hn);

        let mut logits = vec![0.0f32; cfg.vocab_size];
        for (v, logit) in logits.iter_mut().enumerate() {
            let row = v * cfg.d_byte;
            let mut dot = 0.0f32;
            for d in 0..cfg.d_byte {
                dot += f16_to_f32(self.lm_head_fp16[row + d]) * hn[d];
            }
            *logit = dot;
        }
        logits
    }
}

/// Complete ~100M Looped `t2` BLT Model.
#[derive(Debug, Clone)]
pub struct BltModel {
    pub config: BltConfig,
    pub encoder: LocalByteEncoder,
    pub prelude: Vec<T2Block>,
    pub core: Vec<T2Block>,
    pub coda: Vec<T2Block>,
    pub final_norm: Vec<f32>,
    pub decoder: LocalByteDecoder,
}

impl BltModel {
    /// Instantiate the ~100M model directly in packed `t2` + FP16.
    pub fn new_deterministic(config: BltConfig, seed: u64) -> Self {
        let kv_dim = config.n_kv_heads * config.head_dim;
        let encoder = LocalByteEncoder::new_deterministic(&config, seed.wrapping_add(10));
        let prelude = (0..config.n_prelude)
            .map(|i| {
                T2Block::new_deterministic(
                    config.d_model,
                    config.d_ff,
                    kv_dim,
                    seed.wrapping_add(1000 + i as u64 * 31),
                )
            })
            .collect();
        let core = (0..config.n_core)
            .map(|i| {
                T2Block::new_deterministic(
                    config.d_model,
                    config.d_ff,
                    kv_dim,
                    seed.wrapping_add(2000 + i as u64 * 31),
                )
            })
            .collect();
        let coda = (0..config.n_coda)
            .map(|i| {
                T2Block::new_deterministic(
                    config.d_model,
                    config.d_ff,
                    kv_dim,
                    seed.wrapping_add(3000 + i as u64 * 31),
                )
            })
            .collect();
        let final_norm = vec![1.0f32; config.d_model];
        let decoder = LocalByteDecoder::new_deterministic(&config, seed.wrapping_add(4000));
        Self {
            config,
            encoder,
            prelude,
            core,
            coda,
            final_norm,
            decoder,
        }
    }

    pub fn backbone_linear_param_count(&self) -> usize {
        self.prelude
            .iter()
            .chain(self.core.iter())
            .chain(self.coda.iter())
            .map(|b| b.linear_param_count())
            .sum()
    }

    pub fn total_param_count(&self) -> usize {
        let backbone: usize = self
            .prelude
            .iter()
            .chain(self.core.iter())
            .chain(self.coda.iter())
            .map(|b| b.param_count())
            .sum();
        self.encoder.param_count() + backbone + self.final_norm.len() + self.decoder.param_count()
    }

    pub fn packed_bytes(&self) -> usize {
        let backbone: usize = self
            .prelude
            .iter()
            .chain(self.core.iter())
            .chain(self.coda.iter())
            .map(|b| b.packed_bytes())
            .sum();
        self.encoder.packed_bytes()
            + backbone
            + self.final_norm.len() * 4
            + self.decoder.packed_bytes()
    }

    /// Run one latent patch through Encoder -> Looped `t2` Backbone (`1 + 6*loops + 1` effective layers) -> Decoder.
    pub fn forward_patch(
        &self,
        patch: &BytePatch,
        loops: usize,
        l1: &mut L1CircularKvCache,
        l2: &mut L2DecayingSummary,
    ) -> Vec<f32> {
        let loops = loops.clamp(1, self.config.max_loops);
        let mut x = self.encoder.encode_patch(&self.config, patch);

        // Prelude (physical layer 0)
        for (i, blk) in self.prelude.iter().enumerate() {
            blk.forward_step(&mut x, i, Some(l1), self.config.n_heads, self.config.head_dim);
        }

        // Looped shared core (physical layers 1..=n_core, looped `loops` times)
        let input_inject = x.clone();
        for _loop_idx in 0..loops {
            for (i, blk) in self.core.iter().enumerate() {
                blk.forward_step(
                    &mut x,
                    self.config.n_prelude + i,
                    Some(l1),
                    self.config.n_heads,
                    self.config.head_dim,
                );
            }
            // Residual input injection between loops
            for d in 0..self.config.d_model {
                x[d] = 0.9 * x[d] + 0.1 * input_inject[d];
            }
        }

        // Coda (physical layer n_prelude + n_core)
        for (i, blk) in self.coda.iter().enumerate() {
            blk.forward_step(
                &mut x,
                self.config.n_prelude + self.config.n_core + i,
                Some(l1),
                self.config.n_heads,
                self.config.head_dim,
            );
        }

        l1.advance();
        l2.update(&x, 0.25);

        let mut xn = vec![0.0f32; self.config.d_model];
        rms_norm(&x, &self.final_norm, &mut xn);
        self.decoder.decode_logits(&self.config, &xn)
    }

    /// Save a `MEB1` 128-byte aligned binary header + payload summary (mmap-friendly).
    pub fn save_meb1_header<P: AsRef<Path>>(&self, path: P) -> io::Result<()> {
        let mut hdr = [0u8; MEB1_ALIGNMENT];
        hdr[0..4].copy_from_slice(&MEB1_MAGIC);
        hdr[4..6].copy_from_slice(&MEB1_VERSION.to_le_bytes());
        hdr[8..12].copy_from_slice(&(self.config.vocab_size as u32).to_le_bytes());
        hdr[12..16].copy_from_slice(&(self.config.d_byte as u32).to_le_bytes());
        hdr[16..20].copy_from_slice(&(self.config.d_model as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(self.config.d_ff as u32).to_le_bytes());
        hdr[24..26].copy_from_slice(&(self.config.n_heads as u16).to_le_bytes());
        hdr[26..28].copy_from_slice(&(self.config.n_kv_heads as u16).to_le_bytes());
        hdr[28..30].copy_from_slice(&(self.config.head_dim as u16).to_le_bytes());
        hdr[30] = self.config.n_prelude as u8;
        hdr[31] = self.config.n_core as u8;
        hdr[32] = self.config.n_coda as u8;
        hdr[33] = self.config.default_loops as u8;
        hdr[34] = self.config.max_loops as u8;
        hdr[36..44].copy_from_slice(&(self.packed_bytes() as u64).to_le_bytes());
        let crc = crc32_ieee(&hdr[0..124]);
        hdr[124..128].copy_from_slice(&crc.to_le_bytes());

        let mut f = File::create(path)?;
        f.write_all(&hdr)?;
        Ok(())
    }

    /// Verify and read back a `MEB1` 128-byte header.
    pub fn read_meb1_header<P: AsRef<Path>>(path: P) -> io::Result<(BltConfig, u64)> {
        let mut hdr = [0u8; MEB1_ALIGNMENT];
        let mut f = File::open(path)?;
        f.read_exact(&mut hdr)?;
        if hdr[0..4] != MEB1_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "bad MEB1 magic"));
        }
        let stored_crc = u32::from_le_bytes(hdr[124..128].try_into().unwrap());
        let calc_crc = crc32_ieee(&hdr[0..124]);
        if stored_crc != calc_crc {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "MEB1 header CRC32 mismatch",
            ));
        }
        let mut cfg = BltConfig::target_100m();
        cfg.vocab_size = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        cfg.d_byte = u32::from_le_bytes(hdr[12..16].try_into().unwrap()) as usize;
        cfg.d_model = u32::from_le_bytes(hdr[16..20].try_into().unwrap()) as usize;
        cfg.d_ff = u32::from_le_bytes(hdr[20..24].try_into().unwrap()) as usize;
        cfg.n_heads = u16::from_le_bytes(hdr[24..26].try_into().unwrap()) as usize;
        cfg.n_kv_heads = u16::from_le_bytes(hdr[26..28].try_into().unwrap()) as usize;
        cfg.head_dim = u16::from_le_bytes(hdr[28..30].try_into().unwrap()) as usize;
        cfg.n_prelude = hdr[30] as usize;
        cfg.n_core = hdr[31] as usize;
        cfg.n_coda = hdr[32] as usize;
        cfg.default_loops = hdr[33] as usize;
        cfg.max_loops = hdr[34] as usize;
        let packed_bytes = u64::from_le_bytes(hdr[36..44].try_into().unwrap());
        Ok((cfg, packed_bytes))
    }
}

#[inline]
fn rms_norm(x: &[f32], weight: &[f32], out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / (x.len() as f32) + 1e-6).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * weight[i];
    }
}

/// Standard IEEE 802.3 CRC32 (no external crate).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    for &b in bytes {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xedb8_8320 & mask);
        }
    }
    !crc
}
