//! Native Rust + `little-vk` Looped `t2` QAT Transformer Trainer & `MEI1` Cartridge Exporter.
//!
//! Supports both `micro` (fast unit tests) and `100m` (`107.1M`, `d=1024, f=3072, n_heads=16,
//! n_kv_heads=1, head_dim=64, 1+7+1, 2 loops, V=2048`) architectures with:
//! - `t2_qat_quant.comp` (STE ternary quantization-aware training, 1-layer shared GPU shadow)
//! - `gemm_fp` / `gemm_bw_dx` / `gemm_bw_dw` (forward & backward linear projections)
//! - `act_swiglu` / `act_swiglu_bw` (SwiGLU activation forward & backward)
//! - `axpy` (residual connections)
//! - `DeviceSlimOptim` (`lion_slim.comp`, ~1.03125 B/param 8-bit 1-moment Lion optimizer)
//! - Per-layer activation checkpointing + streaming `MEI1` export (Host Peak RSS `<= 100 MB`).

use std::fs::{self, File};
use std::io::{self, BufWriter, Cursor, Seek, SeekFrom, Write};
use std::path::Path;

use little_vk::host::{VkBuf, VkCtx};
use little_vk::ops::{
    record_axpy, record_gemm_bw_dw, record_gemm_bw_dx, record_gemm_f32, record_swiglu,
    record_swiglu_bw, record_t2_qat_quant,
};
use little_vk::optim::{DeviceSlimOptim, ParamSpec};
use little_vk::pack::{f16_to_f32, pack_t2_gemm, quant_q8, quant_t2, Q8_BLOCK, T2_BLOCK};
use little_vk::shaders::ShaderLib;
use mei_core::format::{
    MeiHeader, SectionEntry, ALIGNMENT, FORMAT_VERSION, HEADER_SIZE, MAGIC, SECTION_ENTRY_SIZE,
};
use mei_core::{
    CompactTrie, MeiCartridgeRef, MeiConfig, MeiFlags, PackedShard, SectionId, TOK_EOS, VOCAB_SIZE,
};

use crate::shard::ShardSource;

fn read_into_offset(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    byte_offset: u64,
    dst: &mut [f32],
) -> Result<(), String> {
    let bytes = std::mem::size_of_val(dst) as u64;
    let rc = unsafe {
        little_vk::ffi::vkh_buf_read(
            ctx.raw(),
            buf.raw(),
            byte_offset,
            dst.as_mut_ptr() as *mut std::ffi::c_void,
            bytes,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(())
}

fn read_into(ctx: &VkCtx, buf: &VkBuf<'_>, dst: &mut [f32]) -> Result<(), String> {
    read_into_offset(ctx, buf, 0, dst)
}

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub n_prelude: usize,
    pub n_core: usize,
    pub n_coda: usize,
    pub n_loops: usize,
    pub seq_len: usize,
    pub batch_size: usize,
}

impl TrainConfig {
    /// Fast micro configuration for unit tests and quick smoke runs.
    pub const fn micro() -> Self {
        Self {
            vocab_size: VOCAB_SIZE, // 2048
            d_model: 128,           // multiple of T2_BLOCK (128) & 64
            d_ff: 256,              // multiple of T2_BLOCK (128) & 64
            n_heads: 4,             // head_dim = 32
            n_kv_heads: 2,          // kv_dim = 64 (multiple of 64)
            n_prelude: 1,
            n_core: 1,
            n_coda: 1,
            n_loops: 2,
            seq_len: 128,
            batch_size: 2, // M = 256 (multiple of 64)
        }
    }

    /// Alias for `micro()` to preserve backward compatibility.
    pub const fn compact_specialist() -> Self {
        Self::micro()
    }

    /// 100M (`107.1M`) chat cartridge architecture:
    /// `d=1024, f=3072, n_heads=16, n_kv_heads=1, head_dim=64, 1+7+1, 2 loops, V=2048`.
    pub const fn arch_100m() -> Self {
        Self {
            vocab_size: VOCAB_SIZE, // 2048
            d_model: 1024,
            d_ff: 3072,
            n_heads: 16,
            n_kv_heads: 1, // MQA: kv_dim = 64
            n_prelude: 1,
            n_core: 7,
            n_coda: 1,
            n_loops: 2,
            seq_len: 128,
            batch_size: 1, // M = 128 (multiple of 64), keeps VRAM ~1.05 GB & Host RSS <= 100 MB
        }
    }

    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim()
    }

    pub const fn total_layers(&self) -> usize {
        self.n_prelude + self.n_core + self.n_coda
    }

    pub const fn effective_layers(&self) -> usize {
        self.n_prelude + self.n_core * self.n_loops + self.n_coda
    }

    pub const fn m(&self) -> usize {
        self.batch_size * self.seq_len
    }

    pub fn to_mei_config(&self) -> MeiConfig {
        let ctx_win = if self.d_model >= 1024 {
            2048
        } else {
            self.seq_len.max(256) as u32
        };
        MeiConfig {
            flags: MeiFlags::LOOP_NORM | MeiFlags::LOOP_INJECT | MeiFlags::Q8_KV_CACHE,
            vocab_size: self.vocab_size as u32,
            d_model: self.d_model as u32,
            d_ff: self.d_ff as u32,
            n_heads: self.n_heads as u16,
            n_kv_heads: self.n_kv_heads as u16,
            head_dim: self.head_dim() as u16,
            n_prelude: self.n_prelude as u8,
            n_core: self.n_core as u8,
            n_coda: self.n_coda as u8,
            default_loops: self.n_loops as u8,
            max_loops: self.n_loops.max(2) as u8,
            context_window: ctx_win,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct StepMetrics {
    pub loss: f64,
    pub acc: f64,
    pub active_tokens: usize,
    pub grad_norm: f64,
}

struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn uniform_sym(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
    fn fill_uniform_sym(&mut self, dst: &mut [f32], scale: f32) {
        for v in dst.iter_mut() {
            *v = self.uniform_sym(scale);
        }
    }
}

fn rmsnorm_fwd(x: &[f32], out: &mut [f32], inv_rms: &mut [f32], rows: usize, d: usize) {
    let eps = 1e-5f32;
    for r in 0..rows {
        let base = r * d;
        let mut ss = 0.0f32;
        for c in 0..d {
            let v = x[base + c];
            ss += v * v;
        }
        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
        inv_rms[r] = inv;
        for c in 0..d {
            out[base + c] = x[base + c] * inv;
        }
    }
}

fn rmsnorm_bwd(
    x: &[f32],
    inv_rms: &[f32],
    dout: &[f32],
    dx: &mut [f32],
    rows: usize,
    d: usize,
    accum: bool,
) {
    let inv_d = 1.0 / d as f32;
    for r in 0..rows {
        let base = r * d;
        let inv = inv_rms[r];
        let mut dot = 0.0f32;
        for c in 0..d {
            dot += dout[base + c] * x[base + c];
        }
        let coeff = dot * inv * inv * inv * inv_d;
        for c in 0..d {
            let g = dout[base + c] * inv - x[base + c] * coeff;
            if accum {
                dx[base + c] += g;
            } else {
                dx[base + c] = g;
            }
        }
    }
}

/// Causal GQA/MQA multi-head self-attention forward.
/// `q, out`: `[B, T, D]` (`D = H * Dh`); `k, v`: `[B, T, KV_H * Dh]`; `probs`: `[B, H, T, T]`.
#[allow(clippy::too_many_arguments)]
fn causal_attn_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    probs: &mut [f32],
    b: usize,
    t: usize,
    h: usize,
    kv_h_count: usize,
    dh: usize,
) {
    let d = h * dh;
    let kv_dim = kv_h_count * dh;
    let scale = 1.0 / (dh as f32).sqrt();
    out.fill(0.0);
    for bi in 0..b {
        for hi in 0..h {
            let kv_h = hi * kv_h_count / h;
            let h_off = hi * dh;
            let kv_off = kv_h * dh;
            let p_base = (bi * h + hi) * t * t;
            for i in 0..t {
                let q_off = (bi * t + i) * d + h_off;
                let row_p = p_base + i * t;
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..=i {
                    let k_off = (bi * t + j) * kv_dim + kv_off;
                    let mut s = 0.0f32;
                    for c in 0..dh {
                        s += q[q_off + c] * k[k_off + c];
                    }
                    s *= scale;
                    probs[row_p + j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_e = 0.0f32;
                for j in 0..=i {
                    let e = (probs[row_p + j] - max_s).exp();
                    probs[row_p + j] = e;
                    sum_e += e;
                }
                let inv_sum = 1.0 / sum_e;
                for j in 0..=i {
                    probs[row_p + j] *= inv_sum;
                }
                for j in (i + 1)..t {
                    probs[row_p + j] = 0.0;
                }
                let o_off = (bi * t + i) * d + h_off;
                for j in 0..=i {
                    let p = probs[row_p + j];
                    let v_off = (bi * t + j) * kv_dim + kv_off;
                    for c in 0..dh {
                        out[o_off + c] += p * v[v_off + c];
                    }
                }
            }
        }
    }
}

/// Causal GQA/MQA multi-head self-attention backward.
#[allow(clippy::too_many_arguments)]
fn causal_attn_bwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    probs: &[f32],
    dout: &[f32],
    dq: &mut [f32],
    dk: &mut [f32],
    dv: &mut [f32],
    b: usize,
    t: usize,
    h: usize,
    kv_h_count: usize,
    dh: usize,
) {
    let d = h * dh;
    let kv_dim = kv_h_count * dh;
    let scale = 1.0 / (dh as f32).sqrt();
    dq.fill(0.0);
    dk.fill(0.0);
    dv.fill(0.0);
    let mut dp = vec![0.0f32; t];
    for bi in 0..b {
        for hi in 0..h {
            let kv_h = hi * kv_h_count / h;
            let h_off = hi * dh;
            let kv_off = kv_h * dh;
            let p_base = (bi * h + hi) * t * t;
            for i in 0..t {
                let o_off = (bi * t + i) * d + h_off;
                let q_off = o_off;
                let row_p = p_base + i * t;
                let mut dot_p_dp = 0.0f32;
                for j in 0..=i {
                    let p = probs[row_p + j];
                    let v_off = (bi * t + j) * kv_dim + kv_off;
                    let mut g = 0.0f32;
                    for c in 0..dh {
                        let go = dout[o_off + c];
                        dv[v_off + c] += p * go;
                        g += go * v[v_off + c];
                    }
                    dp[j] = g;
                    dot_p_dp += p * g;
                }
                for j in 0..=i {
                    let p = probs[row_p + j];
                    let ds = p * (dp[j] - dot_p_dp) * scale;
                    let k_off = (bi * t + j) * kv_dim + kv_off;
                    for c in 0..dh {
                        dq[q_off + c] += ds * k[k_off + c];
                        dk[k_off + c] += ds * q[q_off + c];
                    }
                }
            }
        }
    }
}

/// Masked next-token cross-entropy loss & accuracy (computes `dlogits` in-place in `logits`).
fn masked_softmax_ce_inplace(
    logits: &mut [f32],
    tokens: &[u16],
    masks: &[u8],
    b: usize,
    t: usize,
    v: usize,
) -> (f64, f64, usize) {
    let mut active = 0usize;
    for bi in 0..b {
        for ti in 0..(t - 1) {
            if masks[bi * t + ti + 1] != 0 {
                active += 1;
            }
        }
    }
    if active == 0 {
        logits.fill(0.0);
        return (0.0, 0.0, 0);
    }
    let inv_active = 1.0 / active as f32;
    let mut total_loss = 0.0f64;
    let mut correct = 0usize;

    for bi in 0..b {
        for ti in 0..t {
            let row = (bi * t + ti) * v;
            let is_active = ti + 1 < t && masks[bi * t + ti + 1] != 0;
            if !is_active {
                logits[row..row + v].fill(0.0);
                continue;
            }
            let target = tokens[bi * t + ti + 1] as usize;
            let slice = &mut logits[row..row + v];

            let mut max_v = f32::NEG_INFINITY;
            let mut argmax = 0usize;
            for (k, &val) in slice.iter().enumerate() {
                if val > max_v {
                    max_v = val;
                    argmax = k;
                }
            }
            if argmax == target {
                correct += 1;
            }

            let mut sum_e = 0.0f32;
            for k in 0..v {
                let e = (slice[k] - max_v).exp();
                slice[k] = e;
                sum_e += e;
            }
            let inv_sum = 1.0 / sum_e;
            let p_target = (slice[target] * inv_sum).max(1e-12);
            total_loss += -(p_target as f64).ln();

            for k in 0..v {
                let p = slice[k] * inv_sum;
                let g = if k == target { p - 1.0 } else { p };
                slice[k] = g * inv_active;
            }
        }
    }

    (
        total_loss / active as f64,
        correct as f64 / active as f64,
        active,
    )
}

/// Device-resident FP32 master weights and gradients for one unique transformer block.
struct LayerBufs<'a> {
    wq: VkBuf<'a>,
    wk: VkBuf<'a>,
    wv: VkBuf<'a>,
    wo: VkBuf<'a>,
    w1: VkBuf<'a>, // [2*F, D] (top F = wg, bottom F = wu)
    w2: VkBuf<'a>, // [D, F] (wd)

    dwq: VkBuf<'a>,
    dwk: VkBuf<'a>,
    dwv: VkBuf<'a>,
    dwo: VkBuf<'a>,
    dw1: VkBuf<'a>,
    dw2: VkBuf<'a>,
}

/// Streaming IEEE 802.3 CRC32 (matches `mei_core::format::crc32`).
struct Crc32Hasher {
    crc: u32,
}

impl Crc32Hasher {
    fn new() -> Self {
        Self { crc: 0xFFFF_FFFF }
    }
    fn update(&mut self, data: &[u8]) {
        for &byte in data {
            self.crc ^= byte as u32;
            for _ in 0..8 {
                let mask = (self.crc & 1).wrapping_neg();
                self.crc = (self.crc >> 1) ^ (0xEDB8_8320u32 & mask);
            }
        }
    }
    fn finalize(self) -> u32 {
        !self.crc
    }
}

fn write_aligned_16<W: Write>(w: &mut W, crc: &mut Crc32Hasher, data: &[u8]) -> io::Result<usize> {
    w.write_all(data)?;
    crc.update(data);
    let aligned = align_up(data.len(), 16);
    if aligned > data.len() {
        let pad = [0u8; 16];
        let diff = aligned - data.len();
        w.write_all(&pad[..diff])?;
        crc.update(&pad[..diff]);
    }
    Ok(aligned)
}

fn write_t2_matrix_from_gpu<W: Write>(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    row_offset: usize,
    n: usize,
    k: usize,
    w_buf: &mut [f32],
    w: &mut W,
    crc: &mut Crc32Hasher,
) -> Result<usize, String> {
    let kp = align_up(k, T2_BLOCK);
    let nb = kp / T2_BLOCK;
    let chunk_rows = (w_buf.len() / k).max(1);
    let mut sc_bytes = Vec::with_capacity(n * nb * 2);
    let mut packed_written = 0usize;
    let mut r0 = 0;
    while r0 < n {
        let rows = (n - r0).min(chunk_rows);
        let byte_off = ((row_offset + r0) * k * 4) as u64;
        read_into_offset(ctx, buf, byte_off, &mut w_buf[..rows * k])?;
        let (c, s, _) = quant_t2(&w_buf[..rows * k], rows, k);
        let packed = pack_t2_gemm(&c, rows, kp);
        w.write_all(&packed).map_err(|e| format!("write t2: {e}"))?;
        crc.update(&packed);
        packed_written += packed.len();
        for &sc in &s {
            sc_bytes.extend_from_slice(&sc.to_le_bytes());
        }
        r0 += rows;
    }
    let aligned_packed = align_up(packed_written, 16);
    if aligned_packed > packed_written {
        let zeros = [0u8; 16];
        let pad = &zeros[..aligned_packed - packed_written];
        w.write_all(pad).map_err(|e| format!("pad t2: {e}"))?;
        crc.update(pad);
    }
    let written = aligned_packed
        + write_aligned_16(w, crc, &sc_bytes).map_err(|e| format!("write t2 scales: {e}"))?;
    Ok(written)
}

pub struct LoopedT2Trainer<'a> {
    pub cfg: TrainConfig,
    ctx: &'a VkCtx,
    shaders: ShaderLib<'a>,
    optim: DeviceSlimOptim<'a>,
    dummy: VkBuf<'a>,

    // Tied embedding weights & gradient
    embed: VkBuf<'a>,
    dembed: VkBuf<'a>,

    // Unique layers: [0..n_prelude] prelude, [n_prelude..n_prelude+n_core] core, [..] coda
    layers: Vec<LayerBufs<'a>>,

    // Single shared t2 STE QAT shadow layer on GPU (reused across all layers to minimize VRAM)
    wq_q: VkBuf<'a>,
    wk_q: VkBuf<'a>,
    wv_q: VkBuf<'a>,
    wo_q: VkBuf<'a>,
    w1_q: VkBuf<'a>,
    w2_q: VkBuf<'a>,

    // Per-effective-layer checkpointed boundary states: xs[0..=E], xa[0..E]
    xs: Vec<VkBuf<'a>>,
    xa: Vec<VkBuf<'a>>,
    // Pre-loop-injection states for lp >= 1 (size = n_loops.saturating_sub(1))
    x_pre_loop: Vec<VkBuf<'a>>,

    // O(1) inner-layer GPU scratch buffers
    xn_buf: VkBuf<'a>,
    q_buf: VkBuf<'a>,
    k_buf: VkBuf<'a>,
    v_buf: VkBuf<'a>,
    ctx_buf: VkBuf<'a>,
    attn_out_buf: VkBuf<'a>,
    gu_buf: VkBuf<'a>,
    act_buf: VkBuf<'a>,
    mlp_out_buf: VkBuf<'a>,
    logits_buf: VkBuf<'a>,

    // Backward GPU scratch
    dlogits_buf: VkBuf<'a>,
    dx_cur: VkBuf<'a>,
    dx_tmp: VkBuf<'a>,
    dx_orig: VkBuf<'a>,
    dact_buf: VkBuf<'a>,
    dgu_buf: VkBuf<'a>,
    dq_buf: VkBuf<'a>,
    dk_buf: VkBuf<'a>,
    dv_buf: VkBuf<'a>,
    dctx_buf: VkBuf<'a>,

    // Host scratch (reused across steps to keep Peak Host RSS <= 100 MB)
    h_embed: Vec<f32>,
    h_dembed: Vec<f32>,
    h_x: Vec<f32>,
    h_x_orig: Vec<f32>,
    h_xn: Vec<f32>,
    h_inv_rms: Vec<f32>,
    h_q: Vec<f32>,
    h_k: Vec<f32>,
    h_v: Vec<f32>,
    h_probs: Vec<f32>,
    h_ctx: Vec<f32>,
    h_logits: Vec<f32>,
    h_dx: Vec<f32>,
    h_dx_in: Vec<f32>,
    h_dq: Vec<f32>,
    h_dk: Vec<f32>,
    h_dv: Vec<f32>,
}

impl<'a> LoopedT2Trainer<'a> {
    pub fn new(
        ctx: &'a VkCtx,
        vulkan_root: &Path,
        cfg: TrainConfig,
        seed: u64,
    ) -> Result<Self, String> {
        let shaders = ShaderLib::load(ctx, vulkan_root)?;
        let mut rng = XorShift64::new(seed);

        let v = cfg.vocab_size;
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let kv_dim = cfg.kv_dim();
        let t = cfg.seq_len;
        let m = cfg.m();
        let total_layers = cfg.total_layers();
        let eff_layers = cfg.effective_layers();

        let s_emb = 0.04f32;
        let s_lin = (1.0 / (d as f32).sqrt()) * 0.7;
        let s_down = (1.0 / (f as f32).sqrt()) * 0.5;

        // Reusable init scratch buffer (bounded by max single weight tensor, e.g. 24 MB for 100M w1)
        let max_init_len = (v * d).max(2 * f * d);
        let mut init_buf = vec![0.0f32; max_init_len];

        rng.fill_uniform_sym(&mut init_buf[..v * d], s_emb);
        let embed = ctx.alloc_slice(&init_buf[..v * d], "mei.embed")?;
        let dembed = ctx.alloc_zeros((v * d * 4) as u64, "mei.dembed")?;

        let mut layers = Vec::with_capacity(total_layers);
        let mut specs = Vec::with_capacity(1 + total_layers * 6);
        specs.push(ParamSpec {
            name: "embed".into(),
            len: (v * d) as u32,
            decay: false,
        });

        for li in 0..total_layers {
            rng.fill_uniform_sym(&mut init_buf[..d * d], s_lin);
            let wq = ctx.alloc_slice(&init_buf[..d * d], &format!("mei.l{li}.wq"))?;
            rng.fill_uniform_sym(&mut init_buf[..kv_dim * d], s_lin);
            let wk = ctx.alloc_slice(&init_buf[..kv_dim * d], &format!("mei.l{li}.wk"))?;
            rng.fill_uniform_sym(&mut init_buf[..kv_dim * d], s_lin);
            let wv = ctx.alloc_slice(&init_buf[..kv_dim * d], &format!("mei.l{li}.wv"))?;
            rng.fill_uniform_sym(&mut init_buf[..d * d], s_down);
            let wo = ctx.alloc_slice(&init_buf[..d * d], &format!("mei.l{li}.wo"))?;
            rng.fill_uniform_sym(&mut init_buf[..2 * f * d], s_lin);
            let w1 = ctx.alloc_slice(&init_buf[..2 * f * d], &format!("mei.l{li}.w1"))?;
            rng.fill_uniform_sym(&mut init_buf[..d * f], s_down);
            let w2 = ctx.alloc_slice(&init_buf[..d * f], &format!("mei.l{li}.w2"))?;

            let dwq = ctx.alloc_zeros((d * d * 4) as u64, &format!("mei.l{li}.dwq"))?;
            let dwk = ctx.alloc_zeros((kv_dim * d * 4) as u64, &format!("mei.l{li}.dwk"))?;
            let dwv = ctx.alloc_zeros((kv_dim * d * 4) as u64, &format!("mei.l{li}.dwv"))?;
            let dwo = ctx.alloc_zeros((d * d * 4) as u64, &format!("mei.l{li}.dwo"))?;
            let dw1 = ctx.alloc_zeros((2 * f * d * 4) as u64, &format!("mei.l{li}.dw1"))?;
            let dw2 = ctx.alloc_zeros((d * f * 4) as u64, &format!("mei.l{li}.dw2"))?;

            specs.push(ParamSpec { name: format!("l{li}.wq"), len: (d * d) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wk"), len: (kv_dim * d) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wv"), len: (kv_dim * d) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.wo"), len: (d * d) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.w1"), len: (2 * f * d) as u32, decay: true });
            specs.push(ParamSpec { name: format!("l{li}.w2"), len: (d * f) as u32, decay: true });

            layers.push(LayerBufs {
                wq, wk, wv, wo, w1, w2,
                dwq, dwk, dwv, dwo, dw1, dw2,
            });
        }
        drop(init_buf);

        // Slim 8-bit 1-moment Lion optimizer (~1.03125 B/param)
        let optim = DeviceSlimOptim::new(ctx, specs, 0.01, 0.9, 0.99)?;

        // Single shared QAT shadow layer on GPU
        let wq_q = ctx.alloc_zeros((d * d * 4) as u64, "mei.wq_q")?;
        let wk_q = ctx.alloc_zeros((kv_dim * d * 4) as u64, "mei.wk_q")?;
        let wv_q = ctx.alloc_zeros((kv_dim * d * 4) as u64, "mei.wv_q")?;
        let wo_q = ctx.alloc_zeros((d * d * 4) as u64, "mei.wo_q")?;
        let w1_q = ctx.alloc_zeros((2 * f * d * 4) as u64, "mei.w1_q")?;
        let w2_q = ctx.alloc_zeros((d * f * 4) as u64, "mei.w2_q")?;

        let mut xs = Vec::with_capacity(eff_layers + 1);
        for l in 0..=eff_layers {
            xs.push(ctx.alloc_zeros((m * d * 4) as u64, &format!("mei.xs.{l}"))?);
        }
        let mut xa = Vec::with_capacity(eff_layers);
        for l in 0..eff_layers {
            xa.push(ctx.alloc_zeros((m * d * 4) as u64, &format!("mei.xa.{l}"))?);
        }
        let mut x_pre_loop = Vec::with_capacity(cfg.n_loops.saturating_sub(1));
        for lp in 1..cfg.n_loops {
            x_pre_loop.push(ctx.alloc_zeros((m * d * 4) as u64, &format!("mei.xpre.{lp}"))?);
        }

        let dummy = ctx.alloc_zeros(64, "mei.dummy")?;
        let xn_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.xn")?;
        let q_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.q")?;
        let k_buf = ctx.alloc_zeros((m * kv_dim * 4) as u64, "mei.k")?;
        let v_buf = ctx.alloc_zeros((m * kv_dim * 4) as u64, "mei.v")?;
        let ctx_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.ctx")?;
        let attn_out_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.attn_out")?;
        let gu_buf = ctx.alloc_zeros((m * 2 * f * 4) as u64, "mei.gu")?;
        let act_buf = ctx.alloc_zeros((m * f * 4) as u64, "mei.act")?;
        let mlp_out_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.mlp_out")?;
        let logits_buf = ctx.alloc_zeros((m * v * 4) as u64, "mei.logits")?;

        let dlogits_buf = ctx.alloc_zeros((m * v * 4) as u64, "mei.dlogits")?;
        let dx_cur = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_cur")?;
        let dx_tmp = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_tmp")?;
        let dx_orig = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_orig")?;
        let dact_buf = ctx.alloc_zeros((m * f * 4) as u64, "mei.dact")?;
        let dgu_buf = ctx.alloc_zeros((m * 2 * f * 4) as u64, "mei.dgu")?;
        let dq_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dq")?;
        let dk_buf = ctx.alloc_zeros((m * kv_dim * 4) as u64, "mei.dk")?;
        let dv_buf = ctx.alloc_zeros((m * kv_dim * 4) as u64, "mei.dv")?;
        let dctx_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dctx")?;

        Ok(Self {
            cfg,
            ctx,
            shaders,
            optim,
            dummy,
            embed,
            dembed,
            layers,
            wq_q,
            wk_q,
            wv_q,
            wo_q,
            w1_q,
            w2_q,
            xs,
            xa,
            x_pre_loop,
            xn_buf,
            q_buf,
            k_buf,
            v_buf,
            ctx_buf,
            attn_out_buf,
            gu_buf,
            act_buf,
            mlp_out_buf,
            logits_buf,
            dlogits_buf,
            dx_cur,
            dx_tmp,
            dx_orig,
            dact_buf,
            dgu_buf,
            dq_buf,
            dk_buf,
            dv_buf,
            dctx_buf,
            h_embed: vec![0.0; v * d],
            h_dembed: vec![0.0; v * d],
            h_x: vec![0.0; m * d],
            h_x_orig: vec![0.0; m * d],
            h_xn: vec![0.0; m * d],
            h_inv_rms: vec![0.0; m],
            h_q: vec![0.0; m * d],
            h_k: vec![0.0; m * kv_dim],
            h_v: vec![0.0; m * kv_dim],
            h_probs: vec![0.0; cfg.batch_size * cfg.n_heads * t * t],
            h_ctx: vec![0.0; m * d],
            h_logits: vec![0.0; m * v],
            h_dx: vec![0.0; m * d],
            h_dx_in: vec![0.0; m * d],
            h_dq: vec![0.0; m * d],
            h_dk: vec![0.0; m * kv_dim],
            h_dv: vec![0.0; m * kv_dim],
        })
    }

    pub fn optim_state_bytes(&self) -> u64 {
        self.optim.state_bytes
    }

    pub fn param_count(&self) -> usize {
        let v = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let kv_dim = self.cfg.kv_dim();
        let per_layer = 2 * d * d + 2 * kv_dim * d + 2 * f * d + d * f;
        v * d + self.cfg.total_layers() * per_layer
    }

    /// Returns the execution schedule: `(effective_idx, unique_layer_idx, loop_inject_idx)`.
    fn layer_schedule(&self) -> Vec<(usize, usize, Option<usize>)> {
        let mut sched = Vec::with_capacity(self.cfg.effective_layers());
        let mut eff = 0usize;
        for p in 0..self.cfg.n_prelude {
            sched.push((eff, p, None));
            eff += 1;
        }
        for lp in 0..self.cfg.n_loops {
            for c in 0..self.cfg.n_core {
                let inject = if lp > 0 && c == 0 { Some(lp - 1) } else { None };
                sched.push((eff, self.cfg.n_prelude + c, inject));
                eff += 1;
            }
        }
        for co in 0..self.cfg.n_coda {
            sched.push((eff, self.cfg.n_prelude + self.cfg.n_core + co, None));
            eff += 1;
        }
        sched
    }

    /// Quantize a single unique layer's weights into the shared QAT shadow buffers on GPU.
    fn quantize_layer_t2(&mut self, layer_idx: usize) -> Result<(), String> {
        let d = self.cfg.d_model as u32;
        let f = self.cfg.d_ff as u32;
        let kv_dim = self.cfg.kv_dim() as u32;
        let layer = &self.layers[layer_idx];
        let cmd = self.ctx.cmd()?;
        cmd.begin(false)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &layer.wq, &self.wq_q, d, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &layer.wk, &self.wk_q, kv_dim, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &layer.wv, &self.wv_q, kv_dim, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &layer.wo, &self.wo_q, d, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &layer.w1, &self.w1_q, 2 * f, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &layer.w2, &self.w2_q, d, f)?;
        cmd.end()?;
        cmd.submit(true)?;
        Ok(())
    }

    /// Runs forward pass (saves only per-layer boundary states `xs[eff]` and `xa[eff]`).
    fn forward_batch(&mut self, tokens: &[u16]) -> Result<(), String> {
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let kv_dim = self.cfg.kv_dim();
        let t = self.cfg.seq_len;
        let b = self.cfg.batch_size;
        let m = self.cfg.m();

        // Refresh host view of embed from device
        read_into(self.ctx, &self.embed, &mut self.h_embed)?;

        // Embed lookup (no separate pos table; matches mei-runtime)
        for i in 0..m {
            let tok = (tokens[i] as usize) % self.cfg.vocab_size;
            let e_off = tok * d;
            let o_off = i * d;
            self.h_x[o_off..o_off + d].copy_from_slice(&self.h_embed[e_off..e_off + d]);
        }
        self.xs[0].write_slice(0, &self.h_x)?;

        let sched = self.layer_schedule();
        for (eff, layer_idx, inject_idx) in sched {
            // Optional loop norm + x_orig residual injection at start of loop >= 1
            if let Some(inj) = inject_idx {
                read_into(self.ctx, &self.xs[eff], &mut self.h_x)?;
                self.x_pre_loop[inj].write_slice(0, &self.h_x)?;
                rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
                read_into(self.ctx, &self.xs[self.cfg.n_prelude], &mut self.h_x_orig)?;
                for i in 0..m * d {
                    self.h_x[i] = self.h_xn[i] + self.h_x_orig[i];
                }
                self.xs[eff].write_slice(0, &self.h_x)?;
            }

            // Quantize this layer's weights via t2_qat_quant.comp
            self.quantize_layer_t2(layer_idx)?;

            // 1. RMSNorm xs[eff] -> xn
            read_into(self.ctx, &self.xs[eff], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            // 2. Q, K, V projections on GPU
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wq_q, &self.xn_buf, &self.q_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wk_q, &self.xn_buf, &self.k_buf, &self.dummy, m as u32, kv_dim as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wv_q, &self.xn_buf, &self.v_buf, &self.dummy, m as u32, kv_dim as u32, d as u32)?;
            cmd.end()?;
            cmd.submit(true)?;

            read_into(self.ctx, &self.q_buf, &mut self.h_q)?;
            read_into(self.ctx, &self.k_buf, &mut self.h_k)?;
            read_into(self.ctx, &self.v_buf, &mut self.h_v)?;

            // 3. Causal GQA/MQA Self-Attention
            causal_attn_fwd(
                &self.h_q,
                &self.h_k,
                &self.h_v,
                &mut self.h_ctx,
                &mut self.h_probs,
                b,
                t,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim(),
            );
            self.ctx_buf.write_slice(0, &self.h_ctx)?;

            // 4. Output projection + residual: xa[eff] = xs[eff] + ctx @ Wo^T
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wo_q, &self.ctx_buf, &self.xa[eff], &self.dummy, m as u32, d as u32, d as u32)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.xs[eff], &self.xa[eff], (m * d) as u32, 1.0)?;
            cmd.end()?;
            cmd.submit(true)?;

            // 5. RMSNorm xa[eff] -> xn
            read_into(self.ctx, &self.xa[eff], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            // 6. SwiGLU MLP + residual on GPU: xs[eff+1] = xa[eff] + swiglu(xn @ W1^T) @ W2^T
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.w1_q, &self.xn_buf, &self.gu_buf, &self.dummy, m as u32, (2 * f) as u32, d as u32)?;
            cmd.barrier()?;
            record_swiglu(&cmd, &mut self.shaders, &self.gu_buf, &self.act_buf, m as u32, f as u32)?;
            cmd.barrier()?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.w2_q, &self.act_buf, &self.xs[eff + 1], &self.dummy, m as u32, d as u32, f as u32)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.xa[eff], &self.xs[eff + 1], (m * d) as u32, 1.0)?;
            cmd.end()?;
            cmd.submit(true)?;
        }

        // Final RMSNorm + Tied LM head on GPU
        let eff_end = self.cfg.effective_layers();
        read_into(self.ctx, &self.xs[eff_end], &mut self.h_x)?;
        rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
        self.xn_buf.write_slice(0, &self.h_xn)?;

        let cmd = self.ctx.cmd()?;
        cmd.begin(false)?;
        record_gemm_f32(
            &cmd,
            &mut self.shaders,
            &self.embed,
            &self.xn_buf,
            &self.logits_buf,
            &self.dummy,
            m as u32,
            self.cfg.vocab_size as u32,
            d as u32,
        )?;
        cmd.end()?;
        cmd.submit(true)?;
        read_into(self.ctx, &self.logits_buf, &mut self.h_logits)?;
        Ok(())
    }

    /// Evaluates loss & top-1 accuracy on an in-memory `PackedShard`.
    pub fn evaluate_shard(&mut self, shard: &PackedShard, max_batches: usize) -> Result<(f64, f64, usize), String> {
        let mut src = ShardSource::InMemory(shard.clone());
        self.evaluate_source(&mut src, max_batches)
    }

    /// Evaluates loss & top-1 accuracy on any `ShardSource` (in-memory or disk-streaming).
    pub fn evaluate_source(&mut self, shard: &mut ShardSource, max_batches: usize) -> Result<(f64, f64, usize), String> {
        let b = self.cfg.batch_size;
        let t = self.cfg.seq_len;
        let m = self.cfg.m();
        let n_batches = (shard.num_seqs() / b).min(max_batches).max(1);

        let mut toks = vec![0u16; m];
        let mut masks = vec![0u8; m];
        let mut sum_loss = 0.0f64;
        let mut sum_correct = 0.0f64;
        let mut total_active = 0usize;

        for bi in 0..n_batches {
            shard.read_batch(bi * b, b, t, &mut toks, &mut masks)?;
            self.forward_batch(&toks)?;
            let (loss, acc, active) = masked_softmax_ce_inplace(
                &mut self.h_logits,
                &toks,
                &masks,
                b,
                t,
                self.cfg.vocab_size,
            );
            sum_loss += loss * active as f64;
            sum_correct += acc * active as f64;
            total_active += active;
        }
        if total_active == 0 {
            return Ok((0.0, 0.0, 0));
        }
        Ok((
            sum_loss / total_active as f64,
            sum_correct / total_active as f64,
            total_active,
        ))
    }

    /// Runs one full forward + checkpointed backward + `DeviceSlimOptim` step on GPU.
    pub fn train_step(
        &mut self,
        tokens: &[u16],
        masks: &[u8],
        lr: f64,
        clip: f64,
    ) -> Result<StepMetrics, String> {
        let v = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let kv_dim = self.cfg.kv_dim();
        let t = self.cfg.seq_len;
        let b = self.cfg.batch_size;
        let m = self.cfg.m();

        // 1. Forward pass
        self.forward_batch(tokens)?;

        // 2. Masked Cross-Entropy + dlogits (in-place in h_logits)
        let (loss, acc, active) = masked_softmax_ce_inplace(
            &mut self.h_logits,
            tokens,
            masks,
            b,
            t,
            v,
        );
        self.dlogits_buf.write_slice(0, &self.h_logits)?;

        // 3. Tied LM head backward on GPU
        let cmd = self.ctx.cmd()?;
        cmd.begin(false)?;
        record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dlogits_buf, &self.xn_buf, &self.dembed, m as u32, v as u32, d as u32, false)?;
        record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dlogits_buf, &self.embed, &self.dx_tmp, m as u32, v as u32, d as u32)?;
        cmd.end()?;
        cmd.submit(true)?;

        // Final RMSNorm backward (h_x and h_inv_rms still hold xs[eff_end] from end of forward)
        read_into(self.ctx, &self.dx_tmp, &mut self.h_dx_in)?;
        rmsnorm_bwd(&self.h_x, &self.h_inv_rms, &self.h_dx_in, &mut self.h_dx, m, d, false);
        self.dx_cur.write_slice(0, &self.h_dx)?;

        // Zero dx_orig accumulator for loop injection gradients
        self.h_x_orig.fill(0.0);
        self.dx_orig.write_slice(0, &self.h_x_orig)?;
        let mut has_dx_orig = false;

        // 4. Checkpointed backward across all effective layers in reverse
        let sched = self.layer_schedule();
        let mut visited_layer = vec![false; self.cfg.total_layers()];

        for &(eff, layer_idx, inject_idx) in sched.iter().rev() {
            let accum = visited_layer[layer_idx];
            visited_layer[layer_idx] = true;

            // Re-quantize this layer's weights into shared QAT shadow
            self.quantize_layer_t2(layer_idx)?;

            // --- MLP backward (recompute xn, gu, act from saved boundary xa[eff]) ---
            read_into(self.ctx, &self.xa[eff], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.w1_q, &self.xn_buf, &self.gu_buf, &self.dummy, m as u32, (2 * f) as u32, d as u32)?;
            cmd.barrier()?;
            record_swiglu(&cmd, &mut self.shaders, &self.gu_buf, &self.act_buf, m as u32, f as u32)?;
            cmd.barrier()?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dx_cur, &self.act_buf, &self.layers[layer_idx].dw2, m as u32, d as u32, f as u32, accum)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dx_cur, &self.w2_q, &self.dact_buf, m as u32, d as u32, f as u32)?;
            cmd.barrier()?;
            record_swiglu_bw(&cmd, &mut self.shaders, &self.gu_buf, &self.dact_buf, &self.dgu_buf, m as u32, f as u32)?;
            cmd.barrier()?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dgu_buf, &self.xn_buf, &self.layers[layer_idx].dw1, m as u32, (2 * f) as u32, d as u32, accum)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dgu_buf, &self.w1_q, &self.dx_tmp, m as u32, (2 * f) as u32, d as u32)?;
            cmd.end()?;
            cmd.submit(true)?;

            // RMSNorm backward + residual add into dx_cur
            read_into(self.ctx, &self.dx_tmp, &mut self.h_dx_in)?;
            read_into(self.ctx, &self.dx_cur, &mut self.h_dx)?;
            rmsnorm_bwd(&self.h_x, &self.h_inv_rms, &self.h_dx_in, &mut self.h_dx, m, d, true);
            self.dx_cur.write_slice(0, &self.h_dx)?;

            // --- Attention backward (recompute xn, Q, K, V, probs, ctx from saved boundary xs[eff]) ---
            read_into(self.ctx, &self.xs[eff], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wq_q, &self.xn_buf, &self.q_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wk_q, &self.xn_buf, &self.k_buf, &self.dummy, m as u32, kv_dim as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wv_q, &self.xn_buf, &self.v_buf, &self.dummy, m as u32, kv_dim as u32, d as u32)?;
            cmd.end()?;
            cmd.submit(true)?;

            read_into(self.ctx, &self.q_buf, &mut self.h_q)?;
            read_into(self.ctx, &self.k_buf, &mut self.h_k)?;
            read_into(self.ctx, &self.v_buf, &mut self.h_v)?;
            causal_attn_fwd(
                &self.h_q,
                &self.h_k,
                &self.h_v,
                &mut self.h_ctx,
                &mut self.h_probs,
                b,
                t,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim(),
            );
            self.ctx_buf.write_slice(0, &self.h_ctx)?;

            // Wo backward on GPU
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dx_cur, &self.ctx_buf, &self.layers[layer_idx].dwo, m as u32, d as u32, d as u32, accum)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dx_cur, &self.wo_q, &self.dctx_buf, m as u32, d as u32, d as u32)?;
            cmd.end()?;
            cmd.submit(true)?;

            read_into(self.ctx, &self.dctx_buf, &mut self.h_dx_in)?;
            causal_attn_bwd(
                &self.h_q,
                &self.h_k,
                &self.h_v,
                &self.h_probs,
                &self.h_dx_in,
                &mut self.h_dq,
                &mut self.h_dk,
                &mut self.h_dv,
                b,
                t,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.head_dim(),
            );
            self.dq_buf.write_slice(0, &self.h_dq)?;
            self.dk_buf.write_slice(0, &self.h_dk)?;
            self.dv_buf.write_slice(0, &self.h_dv)?;

            // Q, K, V projection backward on GPU
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dq_buf, &self.xn_buf, &self.layers[layer_idx].dwq, m as u32, d as u32, d as u32, accum)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dk_buf, &self.xn_buf, &self.layers[layer_idx].dwk, m as u32, kv_dim as u32, d as u32, accum)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dv_buf, &self.xn_buf, &self.layers[layer_idx].dwv, m as u32, kv_dim as u32, d as u32, accum)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dq_buf, &self.wq_q, &self.dx_tmp, m as u32, d as u32, d as u32)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dk_buf, &self.wk_q, &self.attn_out_buf, m as u32, kv_dim as u32, d as u32)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dv_buf, &self.wv_q, &self.mlp_out_buf, m as u32, kv_dim as u32, d as u32)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.attn_out_buf, &self.dx_tmp, (m * d) as u32, 1.0)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.mlp_out_buf, &self.dx_tmp, (m * d) as u32, 1.0)?;
            cmd.end()?;
            cmd.submit(true)?;

            // RMSNorm backward + residual add into dx_cur
            read_into(self.ctx, &self.dx_tmp, &mut self.h_dx_in)?;
            read_into(self.ctx, &self.dx_cur, &mut self.h_dx)?;
            rmsnorm_bwd(&self.h_x, &self.h_inv_rms, &self.h_dx_in, &mut self.h_dx, m, d, true);

            // If this effective layer had loop injection: x_in = rmsnorm(x_pre_loop) + x_orig
            if let Some(inj) = inject_idx {
                // Accumulate gradient into dx_orig
                read_into(self.ctx, &self.dx_orig, &mut self.h_x_orig)?;
                for i in 0..m * d {
                    self.h_x_orig[i] += self.h_dx[i];
                }
                self.dx_orig.write_slice(0, &self.h_x_orig)?;
                has_dx_orig = true;

                // Backprop through loop RMSNorm
                read_into(self.ctx, &self.x_pre_loop[inj], &mut self.h_x)?;
                rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
                self.h_dx_in.copy_from_slice(&self.h_dx);
                rmsnorm_bwd(&self.h_x, &self.h_inv_rms, &self.h_dx_in, &mut self.h_dx, m, d, false);
            }

            // When stepping back to the end of prelude (eff == n_prelude), add accumulated dx_orig
            if has_dx_orig && eff == self.cfg.n_prelude {
                read_into(self.ctx, &self.dx_orig, &mut self.h_x_orig)?;
                for i in 0..m * d {
                    self.h_dx[i] += self.h_x_orig[i];
                }
            }

            self.dx_cur.write_slice(0, &self.h_dx)?;
        }

        // 5. Embed scatter-add gradient
        read_into(self.ctx, &self.dembed, &mut self.h_dembed)?;
        for i in 0..m {
            let tok = (tokens[i] as usize) % v;
            let e_off = tok * d;
            let g_off = i * d;
            for c in 0..d {
                self.h_dembed[e_off + c] += self.h_dx[g_off + c];
            }
        }
        self.dembed.write_slice(0, &self.h_dembed)?;

        // 6. DeviceSlimOptim (8-bit 1-moment Lion) in-place GPU parameter update
        let mut params: Vec<&VkBuf<'a>> = Vec::with_capacity(1 + self.layers.len() * 6);
        let mut grads: Vec<&VkBuf<'a>> = Vec::with_capacity(1 + self.layers.len() * 6);
        params.push(&self.embed);
        grads.push(&self.dembed);
        for layer in &self.layers {
            params.push(&layer.wq);
            params.push(&layer.wk);
            params.push(&layer.wv);
            params.push(&layer.wo);
            params.push(&layer.w1);
            params.push(&layer.w2);
            grads.push(&layer.dwq);
            grads.push(&layer.dwk);
            grads.push(&layer.dwv);
            grads.push(&layer.dwo);
            grads.push(&layer.dw1);
            grads.push(&layer.dw2);
        }
        let grad_norm = self.optim.step(&mut self.shaders, &params, &grads, lr, clip)?;

        Ok(StepMetrics {
            loss,
            acc,
            active_tokens: active,
            grad_norm,
        })
    }

    /// Streams trained weights into a 128-byte aligned `MEI1` cartridge directly to disk
    /// with O(1) extra host RAM, 100% compatible with `mei-runtime::MeiModel`.
    pub fn export_mei_cartridge_to_file(&self, trie: &CompactTrie, path: &Path) -> Result<u64, String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
        let file = File::create(path).map_err(|e| format!("create {}: {e}", path.display()))?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);
        let total = self.export_mei_to_writer(trie, &mut w)?;
        w.flush().map_err(|e| format!("flush: {e}"))?;
        Ok(total)
    }

    /// Exports trained weights into an in-memory `MEI1` byte vector (best for `micro` / tests).
    pub fn export_mei_cartridge(&self, trie: &CompactTrie) -> Result<Vec<u8>, String> {
        let mut cur = Cursor::new(Vec::new());
        self.export_mei_to_writer(trie, &mut cur)?;
        Ok(cur.into_inner())
    }

    fn export_mei_to_writer<W: Write + Seek>(&self, trie: &CompactTrie, w: &mut W) -> Result<u64, String> {
        let mei_cfg = self.cfg.to_mei_config();
        let v = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let kv_dim = self.cfg.kv_dim();
        let total_layers = self.cfg.total_layers();

        let trie_bytes = trie.to_bytes();

        let sec_ids = [
            SectionId::Trie,
            SectionId::TiedQ8Embed,
            SectionId::PreludeT2,
            SectionId::CoreT2,
            SectionId::CodaT2,
            SectionId::RmsNormF32,
        ];
        let table_raw_len = sec_ids.len() * SECTION_ENTRY_SIZE;
        let first_offset = align_up(HEADER_SIZE + table_raw_len, ALIGNMENT);

        w.write_all(&vec![0u8; first_offset])
            .map_err(|e| format!("reserve header: {e}"))?;

        let mut entries = Vec::with_capacity(sec_ids.len());
        let mut cur_offset = first_offset;

        let pad_section = |w: &mut W, written: usize| -> Result<usize, String> {
            let aligned = align_up(written, ALIGNMENT);
            if aligned > written {
                let zeros = [0u8; ALIGNMENT];
                w.write_all(&zeros[..aligned - written])
                    .map_err(|e| format!("pad section: {e}"))?;
            }
            Ok(aligned)
        };

        // Tiny reusable host buffer (<= 200 KB) for streaming weights from GPU in row chunks
        let max_k = d.max(f);
        let mut w_buf = vec![0.0f32; 16 * max_k];

        // Section 0: Trie
        {
            let mut h = Crc32Hasher::new();
            w.write_all(&trie_bytes).map_err(|e| format!("write trie: {e}"))?;
            h.update(&trie_bytes);
            entries.push(SectionEntry {
                section_id: SectionId::Trie as u32,
                offset: cur_offset as u64,
                byte_len: trie_bytes.len() as u64,
                checksum_crc32: h.finalize(),
            });
            cur_offset += pad_section(w, trie_bytes.len())?;
        }

        // Section 1: TiedQ8Embed (16-byte aligned wq + scales, matching mei-runtime::Q8MatrixView)
        {
            let kp = align_up(d, Q8_BLOCK);
            let nb = kp / Q8_BLOCK;
            let chunk_rows = (w_buf.len() / d).max(1);
            let mut sc_bytes = Vec::with_capacity(v * nb * 2);
            let mut h = Crc32Hasher::new();
            let mut eq_written = 0usize;
            let mut r0 = 0;
            while r0 < v {
                let rows = (v - r0).min(chunk_rows);
                let byte_off = (r0 * d * 4) as u64;
                read_into_offset(self.ctx, &self.embed, byte_off, &mut w_buf[..rows * d])?;
                let (eq, esc, _) = quant_q8(&w_buf[..rows * d], rows, d);
                let eq_u8: Vec<u8> = eq.iter().map(|&q| q as u8).collect();
                w.write_all(&eq_u8).map_err(|e| format!("write q8 embed: {e}"))?;
                h.update(&eq_u8);
                eq_written += eq_u8.len();
                for &s in &esc {
                    sc_bytes.extend_from_slice(&s.to_le_bytes());
                }
                r0 += rows;
            }
            let aligned_eq = align_up(eq_written, 16);
            if aligned_eq > eq_written {
                let zeros = [0u8; 16];
                let pad = &zeros[..aligned_eq - eq_written];
                w.write_all(pad).map_err(|e| format!("pad q8 embed: {e}"))?;
                h.update(pad);
            }
            let written = aligned_eq
                + write_aligned_16(w, &mut h, &sc_bytes)
                    .map_err(|e| format!("write q8 scales: {e}"))?;
            entries.push(SectionEntry {
                section_id: SectionId::TiedQ8Embed as u32,
                offset: cur_offset as u64,
                byte_len: written as u64,
                checksum_crc32: h.finalize(),
            });
            cur_offset += pad_section(w, written)?;
        }

        // Sections 2, 3, 4: PreludeT2, CoreT2, CodaT2
        let ranges = [
            (SectionId::PreludeT2, 0..self.cfg.n_prelude),
            (
                SectionId::CoreT2,
                self.cfg.n_prelude..self.cfg.n_prelude + self.cfg.n_core,
            ),
            (
                SectionId::CodaT2,
                self.cfg.n_prelude + self.cfg.n_core..total_layers,
            ),
        ];

        for (sec_id, range) in ranges {
            let mut h = Crc32Hasher::new();
            let mut written = 0usize;
            for li in range {
                let layer = &self.layers[li];

                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wq, 0, d, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wk, 0, kv_dim, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wv, 0, kv_dim, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wo, 0, d, d, &mut w_buf, w, &mut h,
                )?;
                // w1 is [2*F, D]: top F rows = wg, bottom F rows = wu
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.w1, 0, f, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.w1, f, f, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.w2, 0, d, f, &mut w_buf, w, &mut h,
                )?;
            }
            entries.push(SectionEntry {
                section_id: sec_id as u32,
                offset: cur_offset as u64,
                byte_len: written as u64,
                checksum_crc32: h.finalize(),
            });
            cur_offset += pad_section(w, written)?;
        }

        // Section 5: RmsNormF32 ((total_layers * 2 + 2) * d floats of 1.0f32)
        {
            let mut h = Crc32Hasher::new();
            let one = 1.0f32.to_le_bytes();
            let n_floats = (total_layers * 2 + 2) * d;
            let byte_len = n_floats * 4;
            let mut chunk = [0u8; 4096];
            for p in chunk.chunks_exact_mut(4) {
                p.copy_from_slice(&one);
            }
            let mut rem = byte_len;
            while rem > 0 {
                let take = rem.min(chunk.len());
                w.write_all(&chunk[..take])
                    .map_err(|e| format!("write rmsnorm: {e}"))?;
                h.update(&chunk[..take]);
                rem -= take;
            }
            entries.push(SectionEntry {
                section_id: SectionId::RmsNormF32 as u32,
                offset: cur_offset as u64,
                byte_len: byte_len as u64,
                checksum_crc32: h.finalize(),
            });
            cur_offset += pad_section(w, byte_len)?;
        }

        // Patch header & section table at offset 0
        w.seek(SeekFrom::Start(0))
            .map_err(|e| format!("seek header: {e}"))?;
        let header = MeiHeader {
            magic: MAGIC,
            version: FORMAT_VERSION,
            config: mei_cfg,
            section_count: entries.len() as u32,
            header_crc32: 0,
        };
        w.write_all(&header.to_bytes())
            .map_err(|e| format!("write header: {e}"))?;
        for e in &entries {
            w.write_all(&e.to_bytes())
                .map_err(|e| format!("write section entry: {e}"))?;
        }
        Ok(cur_offset as u64)
    }
}

/// Loads a `MEI1` cartridge exported by [`LoopedT2Trainer`] and runs greedy autoregressive
/// generation to verify round-trip fidelity (used for small `micro` cartridges in tests).
pub fn roundtrip_generate_from_mei(
    blob: &[u8],
    prompt_tokens: &[u16],
    max_new_tokens: usize,
) -> Result<Vec<u16>, String> {
    let cart = MeiCartridgeRef::parse(blob).map_err(|e| format!("MEI1 parse failed: {e}"))?;
    let cfg = cart.config();
    let v = cfg.vocab_size as usize;
    let d = cfg.d_model as usize;
    let f = cfg.d_ff as usize;
    let h = cfg.n_heads as usize;
    let kv_h = cfg.n_kv_heads as usize;
    let dh = cfg.head_dim as usize;
    let kv_dim = kv_h * dh;
    let n_loops = cfg.default_loops as usize;
    let max_t = cfg.context_window as usize;

    // Dequantize Q8 tied embedding (16-byte aligned wq + scales)
    let q8_sec = cart
        .section(SectionId::TiedQ8Embed)
        .ok_or("missing TiedQ8Embed section")?;
    let nb_q8 = d / Q8_BLOCK;
    let q_len = align_up(v * d, 16);
    let mut embed = vec![0.0f32; v * d];
    for r in 0..v {
        for b in 0..nb_q8 {
            let s_off = q_len + (r * nb_q8 + b) * 2;
            let s = f16_to_f32(u16::from_le_bytes([q8_sec[s_off], q8_sec[s_off + 1]]));
            for j in 0..Q8_BLOCK {
                let col = b * Q8_BLOCK + j;
                let qi = q8_sec[r * d + col] as i8;
                embed[r * d + col] = qi as f32 * s;
            }
        }
    }

    struct LayerF32 {
        wq: Vec<f32>,
        wk: Vec<f32>,
        wv: Vec<f32>,
        wo: Vec<f32>,
        wg: Vec<f32>,
        wu: Vec<f32>,
        wd: Vec<f32>,
    }

    let parse_sec = |sec_id: SectionId, count: usize| -> Result<Vec<LayerF32>, String> {
        let sec = cart
            .section(sec_id)
            .ok_or_else(|| format!("missing section {sec_id:?}"))?;
        let mut cursor = 0usize;
        let mut read_t2 = |n: usize, k: usize| -> Vec<f32> {
            let nb = k / T2_BLOCK;
            let p_len = n * nb * 32;
            let p_aligned = align_up(p_len, 16);
            let s_len = n * nb * 2;
            let s_aligned = align_up(s_len, 16);
            let packed = &sec[cursor..cursor + p_len];
            let sc_bytes = &sec[cursor + p_aligned..cursor + p_aligned + s_len];
            cursor += p_aligned + s_aligned;

            let mut out = vec![0.0f32; n * k];
            for r in 0..n {
                for blk in 0..nb {
                    let s_off = (r * nb + blk) * 2;
                    let scale =
                        f16_to_f32(u16::from_le_bytes([sc_bytes[s_off], sc_bytes[s_off + 1]]));
                    let p_off = (r * nb + blk) * 32;
                    for j in 0..32 {
                        let byte = packed[p_off + j];
                        for s in 0..4 {
                            let code = ((byte >> (2 * s)) & 3) as i32 - 1;
                            out[r * k + blk * T2_BLOCK + j + 32 * s] = code as f32 * scale;
                        }
                    }
                }
            }
            out
        };

        let mut layers = Vec::with_capacity(count);
        for _ in 0..count {
            layers.push(LayerF32 {
                wq: read_t2(d, d),
                wk: read_t2(kv_dim, d),
                wv: read_t2(kv_dim, d),
                wo: read_t2(d, d),
                wg: read_t2(f, d),
                wu: read_t2(f, d),
                wd: read_t2(d, f),
            });
        }
        Ok(layers)
    };

    let prelude = parse_sec(SectionId::PreludeT2, cfg.n_prelude as usize)?;
    let core = parse_sec(SectionId::CoreT2, cfg.n_core as usize)?;
    let coda = parse_sec(SectionId::CodaT2, cfg.n_coda as usize)?;

    let matmul = |x: &[f32], w: &[f32], rows: usize, n: usize, k: usize| -> Vec<f32> {
        let mut y = vec![0.0f32; rows * n];
        for r in 0..rows {
            for o in 0..n {
                let mut acc = 0.0f32;
                let x_off = r * k;
                let w_off = o * k;
                for c in 0..k {
                    acc += x[x_off + c] * w[w_off + c];
                }
                y[r * n + o] = acc;
            }
        }
        y
    };

    let run_layer = |layer: &LayerF32,
                     x: &mut [f32],
                     xn: &mut [f32],
                     inv: &mut [f32],
                     probs: &mut [f32],
                     ctx: &mut [f32],
                     t_cur: usize| {
        rmsnorm_fwd(x, xn, inv, t_cur, d);
        let q = matmul(xn, &layer.wq, t_cur, d, d);
        let k = matmul(xn, &layer.wk, t_cur, kv_dim, d);
        let vv = matmul(xn, &layer.wv, t_cur, kv_dim, d);
        causal_attn_fwd(&q, &k, &vv, ctx, probs, 1, t_cur, h, kv_h, dh);
        let ao = matmul(ctx, &layer.wo, t_cur, d, d);
        for i in 0..x.len() {
            x[i] += ao[i];
        }
        rmsnorm_fwd(x, xn, inv, t_cur, d);
        let g_out = matmul(xn, &layer.wg, t_cur, f, d);
        let u_out = matmul(xn, &layer.wu, t_cur, f, d);
        let mut act = vec![0.0f32; t_cur * f];
        for i in 0..t_cur * f {
            let g = g_out[i];
            let silu = g / (1.0 + (-g).exp());
            act[i] = silu * u_out[i];
        }
        let mo = matmul(&act, &layer.wd, t_cur, d, f);
        for i in 0..x.len() {
            x[i] += mo[i];
        }
    };

    let mut seq: Vec<u16> = prompt_tokens.to_vec();
    let mut generated = Vec::new();
    for _ in 0..max_new_tokens {
        if seq.len() >= max_t {
            break;
        }
        let t_cur = seq.len();
        let mut x = vec![0.0f32; t_cur * d];
        for ti in 0..t_cur {
            let tok = (seq[ti] as usize) % v;
            x[ti * d..(ti + 1) * d].copy_from_slice(&embed[tok * d..(tok + 1) * d]);
        }
        let mut xn = vec![0.0f32; t_cur * d];
        let mut inv = vec![0.0f32; t_cur];
        let mut probs = vec![0.0f32; h * t_cur * t_cur];
        let mut ctx = vec![0.0f32; t_cur * d];

        for layer in &prelude {
            run_layer(layer, &mut x, &mut xn, &mut inv, &mut probs, &mut ctx, t_cur);
        }
        let x_orig = x.clone();
        for lp in 0..n_loops {
            if lp > 0 {
                rmsnorm_fwd(&x, &mut xn, &mut inv, t_cur, d);
                for i in 0..x.len() {
                    x[i] = xn[i] + x_orig[i];
                }
            }
            for layer in &core {
                run_layer(layer, &mut x, &mut xn, &mut inv, &mut probs, &mut ctx, t_cur);
            }
        }
        for layer in &coda {
            run_layer(layer, &mut x, &mut xn, &mut inv, &mut probs, &mut ctx, t_cur);
        }

        rmsnorm_fwd(&x, &mut xn, &mut inv, t_cur, d);
        let last = &xn[(t_cur - 1) * d..t_cur * d];
        let mut best_tok = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for tok in 0..v {
            let mut dot = 0.0f32;
            let e_off = tok * d;
            for c in 0..d {
                dot += last[c] * embed[e_off + c];
            }
            if dot > best_val {
                best_val = dot;
                best_tok = tok;
            }
        }
        seq.push(best_tok as u16);
        generated.push(best_tok as u16);
        if best_tok as u16 == TOK_EOS {
            break;
        }
    }

    Ok(generated)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mei_core::DatasetGenerator;
    use std::path::PathBuf;

    fn vulkan_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("..")
            .join("little-infer")
            .join("vulkan")
    }

    #[test]
    fn arch_100m_param_count_and_config() {
        let cfg = TrainConfig::arch_100m();
        assert_eq!(cfg.vocab_size, 2048);
        assert_eq!(cfg.d_model, 1024);
        assert_eq!(cfg.d_ff, 3072);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv_heads, 1);
        assert_eq!(cfg.head_dim(), 64);
        assert_eq!(cfg.kv_dim(), 64);
        assert_eq!(cfg.total_layers(), 9);
        assert_eq!(cfg.effective_layers(), 16);
        let per_layer = 2 * 1024 * 1024 + 2 * 64 * 1024 + 2 * 3072 * 1024 + 1024 * 3072;
        let params = 2048 * 1024 + 9 * per_layer;
        assert_eq!(params, 107_085_824);
        let mei = cfg.to_mei_config();
        assert_eq!(mei.n_prelude, 1);
        assert_eq!(mei.n_core, 7);
        assert_eq!(mei.n_coda, 1);
        assert_eq!(mei.default_loops, 2);
    }

    #[test]
    fn trainer_smoke_loss_drops_and_mei_roundtrip() {
        let ctx = VkCtx::new(0, 0, true).expect("Vulkan context");
        let cfg = TrainConfig::micro();
        let trie = CompactTrie::p0_default();
        let mut gen = DatasetGenerator::new(&trie, 123);
        let samples = gen.gen_mixed_batch(64);
        let shard = PackedShard::pack(&samples, cfg.seq_len);

        let mut trainer =
            LoopedT2Trainer::new(&ctx, &vulkan_root(), cfg, 42).expect("init LoopedT2Trainer");
        let (init_loss, _, _) = trainer.evaluate_shard(&shard, 1).expect("init eval");

        let m = cfg.m();
        for _ in 0..25 {
            trainer
                .train_step(&shard.tokens[..m], &shard.masks[..m], 1.5e-3, 1.0)
                .expect("train step");
        }
        let (post_loss, _, _) = trainer.evaluate_shard(&shard, 1).expect("post eval");
        assert!(
            post_loss < init_loss - 1.0,
            "expected loss to drop significantly: init={init_loss:.4}, post={post_loss:.4}"
        );

        let blob = trainer.export_mei_cartridge(&trie).expect("export MEI1");
        let parsed = MeiCartridgeRef::parse(&blob).expect("parse exported MEI1");
        assert_eq!(parsed.config().vocab_size, VOCAB_SIZE as u32);
        assert_eq!(parsed.config().n_prelude, 1);
        assert_eq!(parsed.config().n_core, 1);
        assert_eq!(parsed.config().n_coda, 1);
        let gen_toks = roundtrip_generate_from_mei(&blob, &shard.tokens[..16], 8)
            .expect("roundtrip generate");
        assert!(!gen_toks.is_empty());
    }
}
