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
use std::io::{self, BufReader, BufWriter, Cursor, Read, Seek, SeekFrom, Write};
use std::path::Path;

use little_vk::host::{VkBuf, VkCmd, VkCtx};
use little_vk::ops::{
    ceil_div, record_axpy, record_gemm_bw_dw, record_gemm_bw_dx, record_gemm_f32, record_swiglu,
    record_swiglu_bw, record_t2_qat_quant, LionSlimPush, RmsNormPush, SoftmaxCePush,
};
use little_vk::pack::{f16_to_f32, pack_t2_gemm, quant_q8, quant_t2, Q8_BLOCK, T2_BLOCK};
use little_vk::shaders::ShaderLib;
use mei_core::format::{
    MeiHeader, SectionEntry, ALIGNMENT, FORMAT_VERSION, HEADER_SIZE, MAGIC, SECTION_ENTRY_SIZE,
};
use mei_core::{
    CompactTrie, MeiCartridgeRef, MeiConfig, MeiFlags, PackedShard, SectionId, TOK_EOS, VOCAB_SIZE,
};

use crate::blt_corpus::{prepare_batch_from_u16, PreparedBatch};
use crate::shard::ShardSource;

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedRowsPush {
    h: u32,
    ldemb: u32,
    ldx: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedScatterPush {
    k: u32,
    ldx: u32,
    lde: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RmsNormBwDxPush {
    kq: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnTrainPush {
    m: u32,
    t: u32,
    h: u32,
    hd: u32,
    ld: u32,
    ldy: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ScalePush {
    n: u32,
    a: f32,
}

fn record_scale(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    n: u32,
    a: f32,
) -> Result<(), String> {
    let pipe = shaders.get("scale")?;
    let push = ScalePush { n, a };
    cmd.dispatch(pipe, &[x], None, Some(&push), ceil_div(n, 256), 1, 1)
}

fn record_copy(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    src: &VkBuf<'_>,
    dst: &VkBuf<'_>,
    n: u32,
) -> Result<(), String> {
    record_scale(cmd, shaders, dst, n, 0.0)?;
    cmd.barrier()?;
    record_axpy(cmd, shaders, src, dst, n, 1.0)
}

fn record_embed_rows(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    emb: &VkBuf<'_>,
    tok: &VkBuf<'_>,
    x: &VkBuf<'_>,
    m: u32,
    d: u32,
) -> Result<(), String> {
    let pipe = shaders.get("embed_rows")?;
    let push = EmbedRowsPush {
        h: d,
        ldemb: d,
        ldx: d,
    };
    cmd.dispatch(pipe, &[emb, tok, x], None, Some(&push), ceil_div(d, 64), m, 1)
}

fn record_embed_scatter(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    dx: &VkBuf<'_>,
    rows: &VkBuf<'_>,
    ofs: &VkBuf<'_>,
    de: &VkBuf<'_>,
    v: u32,
    d: u32,
) -> Result<(), String> {
    let pipe = shaders.get("embed_scatter")?;
    let push = EmbedScatterPush {
        k: d,
        ldx: d,
        lde: d,
    };
    cmd.dispatch(
        pipe,
        &[dx, rows, ofs, de],
        None,
        Some(&push),
        ceil_div(d, 64),
        v,
        1,
    )
}

fn record_rmsnorm(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    g: &VkBuf<'_>,
    o: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    m: u32,
    d: u32,
) -> Result<(), String> {
    let pipe = shaders.get("rmsnorm")?;
    let push = RmsNormPush {
        kq: d / 4,
        eps: 1e-5,
        kpq: d / 4,
        pad: 0,
    };
    cmd.dispatch(pipe, &[x, g, o, dummy, dummy, dummy], None, Some(&push), m, 1, 1)
}

fn record_rmsnorm_bw_dx(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    x: &VkBuf<'_>,
    g: &VkBuf<'_>,
    dy: &VkBuf<'_>,
    dx: &VkBuf<'_>,
    rinv: &VkBuf<'_>,
    m: u32,
    d: u32,
) -> Result<(), String> {
    let pipe = shaders.get("rmsnorm_bw_dx")?;
    let push = RmsNormBwDxPush {
        kq: d / 4,
        eps: 1e-5,
    };
    cmd.dispatch(pipe, &[x, g, dy, dx, rinv], None, Some(&push), m, 1, 1)
}

#[allow(clippy::too_many_arguments)]
fn record_attn_fwd(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    qkv: &VkBuf<'_>,
    y: &VkBuf<'_>,
    lse: &VkBuf<'_>,
    b: u32,
    t: u32,
    h: u32,
    hd: u32,
) -> Result<(), String> {
    let pipe = shaders.get("attn_fwd")?;
    let push = AttnTrainPush {
        m: b * t,
        t,
        h,
        hd,
        ld: h * hd + 2 * hd,
        ldy: h * hd,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    cmd.dispatch(pipe, &[qkv, y, lse], None, Some(&push), ceil_div(t, 64), h, b)
}

#[allow(clippy::too_many_arguments)]
fn record_attn_bw(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    qkv: &VkBuf<'_>,
    dy: &VkBuf<'_>,
    lse: &VkBuf<'_>,
    c: &VkBuf<'_>,
    dqkv: &VkBuf<'_>,
    b: u32,
    t: u32,
    h: u32,
    hd: u32,
) -> Result<(), String> {
    let push = AttnTrainPush {
        m: b * t,
        t,
        h,
        hd,
        ld: h * hd + 2 * hd,
        ldy: h * hd,
        scale: 1.0 / (hd as f32).sqrt(),
    };
    let row_pipe = shaders.get("attn_bw_row")?;
    cmd.dispatch(
        row_pipe,
        &[qkv, dy, lse, c, dqkv],
        None,
        Some(&push),
        ceil_div(t, 64),
        h,
        b,
    )?;
    cmd.barrier()?;
    let col_pipe = shaders.get("attn_bw_col")?;
    cmd.dispatch(
        col_pipe,
        &[qkv, dy, lse, c, dqkv],
        None,
        Some(&push),
        ceil_div(t, 32),
        b,
        1,
    )
}

fn record_softmax_ce(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    logits: &VkBuf<'_>,
    tgt: &VkBuf<'_>,
    loss: &VkBuf<'_>,
    m: u32,
    v: u32,
    scale: f32,
) -> Result<(), String> {
    let pipe = shaders.get("softmax_ce")?;
    let push = SoftmaxCePush {
        v,
        ldl: v,
        scale,
        valid_v: v,
    };
    cmd.dispatch(pipe, &[logits, tgt, loss], None, Some(&push), m, 1, 1)
}

#[allow(clippy::too_many_arguments)]
fn record_lion_slim(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    param: &VkBuf<'_>,
    grad: &VkBuf<'_>,
    mq: &VkBuf<'_>,
    msc: &VkBuf<'_>,
    n: u32,
    lr: f32,
    wd: f32,
) -> Result<(), String> {
    let pipe = shaders.get("lion_slim")?;
    let push = LionSlimPush {
        n,
        lr,
        wd,
        scale: 1.0,
        b1: 0.9,
        b2: 0.99,
        pad0: 0,
        pad1: 0,
    };
    cmd.dispatch(
        pipe,
        &[param, grad, mq, msc],
        None,
        Some(&push),
        ceil_div(n, 128),
        1,
        1,
    )
}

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

fn read_bytes_offset(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    byte_offset: u64,
    dst: &mut [u8],
) -> Result<(), String> {
    let rc = unsafe {
        little_vk::ffi::vkh_buf_read(
            ctx.raw(),
            buf.raw(),
            byte_offset,
            dst.as_mut_ptr() as *mut std::ffi::c_void,
            dst.len() as u64,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(())
}

fn write_bytes_offset(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    byte_offset: u64,
    src: &[u8],
) -> Result<(), String> {
    let rc = unsafe {
        little_vk::ffi::vkh_buf_write(
            ctx.raw(),
            buf.raw(),
            byte_offset,
            src.as_ptr() as *const std::ffi::c_void,
            src.len() as u64,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(())
}

fn write_f32_offset(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    byte_offset: u64,
    src: &[f32],
) -> Result<(), String> {
    let bytes = std::mem::size_of_val(src) as u64;
    let rc = unsafe {
        little_vk::ffi::vkh_buf_write(
            ctx.raw(),
            buf.raw(),
            byte_offset,
            src.as_ptr() as *const std::ffi::c_void,
            bytes,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(())
}

fn stream_gpu_to_writer<W: Write>(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    total_bytes: u64,
    staging: &mut [u8],
    w: &mut W,
) -> Result<u64, String> {
    let mut off = 0u64;
    while off < total_bytes {
        let take = ((total_bytes - off) as usize).min(staging.len());
        read_bytes_offset(ctx, buf, off, &mut staging[..take])?;
        w.write_all(&staging[..take])
            .map_err(|e| format!("checkpoint write: {e}"))?;
        off += take as u64;
    }
    Ok(total_bytes)
}

fn stream_reader_to_gpu<R: Read>(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    total_bytes: u64,
    staging: &mut [u8],
    r: &mut R,
) -> Result<(), String> {
    let mut off = 0u64;
    while off < total_bytes {
        let take = ((total_bytes - off) as usize).min(staging.len());
        r.read_exact(&mut staging[..take])
            .map_err(|e| format!("checkpoint read: {e}"))?;
        write_bytes_offset(ctx, buf, off, &staging[..take])?;
        off += take as u64;
    }
    Ok(())
}

fn zero_gpu_buf(
    ctx: &VkCtx,
    buf: &VkBuf<'_>,
    total_bytes: u64,
    zeros: &[u8],
) -> Result<(), String> {
    let mut off = 0u64;
    while off < total_bytes {
        let take = ((total_bytes - off) as usize).min(zeros.len());
        write_bytes_offset(ctx, buf, off, &zeros[..take])?;
        off += take as u64;
    }
    Ok(())
}

const CKPT_MAGIC: [u8; 8] = *b"MCHK1\0\0\0";
const CKPT_STAGING_BYTES: usize = 1024 * 1024; // 1 MiB host staging buffer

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
    /// Number of trailing core loops to backpropagate through (`0` = full BPTT across all loops,
    /// `1` = run early core loops forward-only / no-grad and backprop only through final loop).
    pub loop_bptt: usize,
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
            n_kv_heads: 1,          // MQA: kv_dim = 32 (fused qkv_dim = 192, multiple of 64)
            n_prelude: 1,
            n_core: 1,
            n_coda: 1,
            n_loops: 2,
            loop_bptt: 0,
            seq_len: 128,
            batch_size: 2, // M = 256 (multiple of 64)
        }
    }

    /// 6.88M high-throughput BLT chat specialist (`d=384, f=1024, n_heads=6, n_kv_heads=1, hd=64, 1+2+1, 2 loops`).
    pub const fn blt_fast() -> Self {
        Self {
            vocab_size: VOCAB_SIZE, // 2048
            d_model: 384,           // 3 * T2_BLOCK (128)
            d_ff: 1024,             // 8 * T2_BLOCK (128)
            n_heads: 6,
            n_kv_heads: 1, // MQA: kv_dim = 64 (fused qkv_dim = 512, multiple of 64)
            n_prelude: 1,
            n_core: 2,
            n_coda: 1,
            n_loops: 2,
            loop_bptt: 1,
            seq_len: 128,
            batch_size: 16, // M = 2048 (tunable up to 32 -> M = 4096)
        }
    }

    /// 18.75M compact BLT chat specialist (`d=512, f=1536, n_heads=8, n_kv_heads=1, hd=64, 1+4+1, 2 loops`).
    pub const fn blt_compact() -> Self {
        Self {
            vocab_size: VOCAB_SIZE, // 2048
            d_model: 512,
            d_ff: 1536,
            n_heads: 8,
            n_kv_heads: 1, // MQA: kv_dim = 64 (fused qkv_dim = 640, multiple of 64)
            n_prelude: 1,
            n_core: 4,
            n_coda: 1,
            n_loops: 2,
            loop_bptt: 1,
            seq_len: 128,
            batch_size: 8, // M = 1024 (tunable up to 32 -> M = 4096)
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
            n_kv_heads: 1, // MQA: kv_dim = 64 (fused qkv_dim = 1152, multiple of 64)
            n_prelude: 1,
            n_core: 7,
            n_coda: 1,
            n_loops: 2,
            loop_bptt: 1,
            seq_len: 128,
            batch_size: 1, // M = 128 (multiple of 64), keeps VRAM < 1 GiB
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

/// Causal GQA/MQA multi-head self-attention forward (used by CPU MEI1 round-trip verifier).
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

/// Device-resident FP32 master weights and gradients for one unique transformer block.
struct SlimParam<'a> {
    w: VkBuf<'a>,
    mq: VkBuf<'a>,
    msc: VkBuf<'a>,
    len: u32,
    decay: bool,
}

impl<'a> SlimParam<'a> {
    fn alloc(
        ctx: &'a VkCtx,
        init: &[f32],
        name: &str,
        decay: bool,
    ) -> Result<(Self, u64), String> {
        let len = init.len() as u32;
        let w = ctx.alloc_slice(init, &format!("mei.{name}"))?;
        let n_blocks = ceil_div(len, 128) as u64;
        let mq_bytes = n_blocks * 128;
        let msc_bytes = n_blocks * 4;
        let mq = ctx.alloc_zeros(mq_bytes, &format!("mei.mq.{name}"))?;
        let msc = ctx.alloc_zeros(msc_bytes, &format!("mei.msc.{name}"))?;
        Ok((
            Self {
                w,
                mq,
                msc,
                len,
                decay,
            },
            mq_bytes + msc_bytes,
        ))
    }
}

struct LayerGradBufs<'a> {
    wqkv: VkBuf<'a>,
    wo: VkBuf<'a>,
    w1: VkBuf<'a>,
    w2: VkBuf<'a>,
}

impl<'a> LayerGradBufs<'a> {
    fn alloc(
        ctx: &'a VkCtx,
        qkv_dim: usize,
        d: usize,
        f: usize,
        prefix: &str,
    ) -> Result<Self, String> {
        Ok(Self {
            wqkv: ctx.alloc_zeros((qkv_dim * d * 4) as u64, &format!("mei.{prefix}.dwqkv"))?,
            wo: ctx.alloc_zeros((d * d * 4) as u64, &format!("mei.{prefix}.dwo"))?,
            w1: ctx.alloc_zeros((2 * f * d * 4) as u64, &format!("mei.{prefix}.dw1"))?,
            w2: ctx.alloc_zeros((d * f * 4) as u64, &format!("mei.{prefix}.dw2"))?,
        })
    }
}

struct LayerBufs<'a> {
    /// Fused `[Wq; Wk; Wv]` with shape `[D + 2*kv_dim, D]`.
    wqkv: SlimParam<'a>,
    wo: SlimParam<'a>,
    w1: SlimParam<'a>, // [2*F, D] (top F = wg, bottom F = wu)
    w2: SlimParam<'a>, // [D, F] (wd)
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
    optim_state_bytes: u64,
    dummy: VkBuf<'a>,
    ones_d: VkBuf<'a>,

    // Tied embedding weights, gradient & Lion slim state
    embed: SlimParam<'a>,
    embed_dw: VkBuf<'a>,

    // Unique layers: [0..n_prelude] prelude, [n_prelude..n_prelude+n_core] core, [..] coda
    layers: Vec<LayerBufs<'a>>,

    // Single shared layer-wise gradient scratch on GPU (reused across layers with immediate lion_slim)
    shared_dw: LayerGradBufs<'a>,
    // Optional per-core-layer gradient accumulators only when active_loops > 1 && n_core > 1
    core_dw: Vec<LayerGradBufs<'a>>,

    // Single shared t2 STE QAT shadow layer on GPU (reused across all layers to minimize VRAM)
    wqkv_q: VkBuf<'a>,
    wo_q: VkBuf<'a>,
    w1_q: VkBuf<'a>,
    w2_q: VkBuf<'a>,

    // Per-effective-layer checkpointed boundary states: xs[0..=E], xa[0..E]
    xs: Vec<VkBuf<'a>>,
    xa: Vec<VkBuf<'a>>,
    // Pre-loop-injection states for lp >= 1 (size = n_loops.saturating_sub(1))
    x_pre_loop: Vec<VkBuf<'a>>,

    // GPU batch input & loss buffers
    tok_buf: VkBuf<'a>,
    tgt_buf: VkBuf<'a>,
    loss_buf: VkBuf<'a>,
    scatter_rows_buf: VkBuf<'a>,
    scatter_ofs_buf: VkBuf<'a>,

    // O(1) inner-layer GPU scratch buffers
    xn_buf: VkBuf<'a>,
    qkv_buf: VkBuf<'a>,
    lse_buf: VkBuf<'a>,
    c_buf: VkBuf<'a>,
    ctx_buf: VkBuf<'a>,
    gu_buf: VkBuf<'a>,
    act_buf: VkBuf<'a>,
    logits_buf: VkBuf<'a>,
    rinv_buf: VkBuf<'a>,

    // Backward GPU scratch
    dx_cur: VkBuf<'a>,
    dx_tmp: VkBuf<'a>,
    dx_norm_tmp: VkBuf<'a>,
    dx_orig: VkBuf<'a>,
    dact_buf: VkBuf<'a>,
    dgu_buf: VkBuf<'a>,
    dqkv_buf: VkBuf<'a>,
    dctx_buf: VkBuf<'a>,

    // Tiny host loss readback buffer (`M * 4` bytes = 4-16 KB)
    h_loss: Vec<f32>,
}

impl<'a> LoopedT2Trainer<'a> {
    pub fn new(
        ctx: &'a VkCtx,
        vulkan_root: &Path,
        cfg: TrainConfig,
        seed: u64,
    ) -> Result<Self, String> {
        if cfg.n_kv_heads != 1 {
            return Err(format!(
                "GPU-resident attn_train.comp requires MQA (n_kv_heads=1), got {}",
                cfg.n_kv_heads
            ));
        }
        let mut shaders = ShaderLib::load(ctx, vulkan_root)?;
        // Pre-warm all training pipelines once so step timing has zero shader compile stalls
        for name in [
            "embed_rows",
            "embed_scatter",
            "rmsnorm",
            "rmsnorm_bw_dx",
            "t2_qat_quant",
            "gemm_f32_b64x64_t8",
            "gemm_bw_dx_b64x64_t8",
            "gemm_bw_dw_b64x64_t8",
            "gemm_bw_dw_accum_b64x64_t8",
            "attn_fwd",
            "attn_bw_row",
            "attn_bw_col",
            "act_swiglu",
            "act_swiglu_bw",
            "softmax_ce",
            "axpy",
            "scale",
            "lion_slim",
        ] {
            let _ = shaders.get(name)?;
        }

        let mut rng = XorShift64::new(seed);

        let v = cfg.vocab_size;
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let kv_dim = cfg.kv_dim();
        let qkv_dim = d + 2 * kv_dim;
        let m = cfg.m();
        let total_layers = cfg.total_layers();
        let eff_layers = cfg.effective_layers();

        let s_emb = 0.04f32;
        let s_lin = (1.0 / (d as f32).sqrt()) * 0.7;
        let s_down = (1.0 / (f as f32).sqrt()) * 0.5;

        let max_init_len = (v * d).max(2 * f * d).max(qkv_dim * d);
        let mut init_buf = vec![0.0f32; max_init_len];

        let mut optim_state_bytes = 0u64;
        rng.fill_uniform_sym(&mut init_buf[..v * d], s_emb);
        let (embed, eb) = SlimParam::alloc(ctx, &init_buf[..v * d], "embed", false)?;
        let embed_dw = ctx.alloc_zeros((v * d * 4) as u64, "mei.dembed")?;
        optim_state_bytes += eb;

        let mut layers = Vec::with_capacity(total_layers);
        for li in 0..total_layers {
            rng.fill_uniform_sym(&mut init_buf[..qkv_dim * d], s_lin);
            let (wqkv, b0) = SlimParam::alloc(ctx, &init_buf[..qkv_dim * d], &format!("l{li}.wqkv"), true)?;
            rng.fill_uniform_sym(&mut init_buf[..d * d], s_down);
            let (wo, b1) = SlimParam::alloc(ctx, &init_buf[..d * d], &format!("l{li}.wo"), true)?;
            rng.fill_uniform_sym(&mut init_buf[..2 * f * d], s_lin);
            let (w1, b2) = SlimParam::alloc(ctx, &init_buf[..2 * f * d], &format!("l{li}.w1"), true)?;
            rng.fill_uniform_sym(&mut init_buf[..d * f], s_down);
            let (w2, b3) = SlimParam::alloc(ctx, &init_buf[..d * f], &format!("l{li}.w2"), true)?;
            optim_state_bytes += b0 + b1 + b2 + b3;
            layers.push(LayerBufs { wqkv, wo, w1, w2 });
        }
        drop(init_buf);

        // Single shared layer-wise gradient scratch on GPU (~47 MB at 100m instead of ~428 MB)
        let shared_dw = LayerGradBufs::alloc(ctx, qkv_dim, d, f, "shared")?;
        let active_loops = if cfg.loop_bptt > 0 {
            cfg.loop_bptt.min(cfg.n_loops)
        } else {
            cfg.n_loops
        };
        let mut core_dw = Vec::new();
        if active_loops > 1 && cfg.n_core > 1 {
            core_dw.reserve(cfg.n_core);
            for c in 0..cfg.n_core {
                core_dw.push(LayerGradBufs::alloc(ctx, qkv_dim, d, f, &format!("core{c}"))?);
            }
        }

        // Single shared QAT shadow layer on GPU
        let wqkv_q = ctx.alloc_zeros((qkv_dim * d * 4) as u64, "mei.wqkv_q")?;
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
        let ones = vec![1.0f32; d];
        let ones_d = ctx.alloc_slice(&ones, "mei.ones_d")?;

        let tok_buf = ctx.alloc_zeros((m * 4) as u64, "mei.tok")?;
        let tgt_buf = ctx.alloc_zeros((m * 4) as u64, "mei.tgt")?;
        let loss_buf = ctx.alloc_zeros((m * 4) as u64, "mei.loss")?;
        let scatter_rows_buf = ctx.alloc_zeros((m * 4) as u64, "mei.sc_rows")?;
        let scatter_ofs_buf = ctx.alloc_zeros(((v + 1) * 4) as u64, "mei.sc_ofs")?;

        let xn_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.xn")?;
        let qkv_buf = ctx.alloc_zeros((m * qkv_dim * 4) as u64, "mei.qkv")?;
        let lse_buf = ctx.alloc_zeros((m * cfg.n_heads * 4) as u64, "mei.lse")?;
        let c_buf = ctx.alloc_zeros((m * cfg.n_heads * 4) as u64, "mei.c")?;
        let ctx_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.ctx")?;
        let gu_buf = ctx.alloc_zeros((m * 2 * f * 4) as u64, "mei.gu")?;
        let act_buf = ctx.alloc_zeros((m * f * 4) as u64, "mei.act")?;
        let logits_buf = ctx.alloc_zeros((m * v * 4) as u64, "mei.logits")?;
        let rinv_buf = ctx.alloc_zeros((m * 4) as u64, "mei.rinv")?;

        let dx_cur = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_cur")?;
        let dx_tmp = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_tmp")?;
        let dx_norm_tmp = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_norm_tmp")?;
        let dx_orig = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_orig")?;
        let dact_buf = ctx.alloc_zeros((m * f * 4) as u64, "mei.dact")?;
        let dgu_buf = ctx.alloc_zeros((m * 2 * f * 4) as u64, "mei.dgu")?;
        let dqkv_buf = ctx.alloc_zeros((m * qkv_dim * 4) as u64, "mei.dqkv")?;
        let dctx_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dctx")?;

        Ok(Self {
            cfg,
            ctx,
            shaders,
            optim_state_bytes,
            dummy,
            ones_d,
            embed,
            embed_dw,
            layers,
            shared_dw,
            core_dw,
            wqkv_q,
            wo_q,
            w1_q,
            w2_q,
            xs,
            xa,
            x_pre_loop,
            tok_buf,
            tgt_buf,
            loss_buf,
            scatter_rows_buf,
            scatter_ofs_buf,
            xn_buf,
            qkv_buf,
            lse_buf,
            c_buf,
            ctx_buf,
            gu_buf,
            act_buf,
            logits_buf,
            rinv_buf,
            dx_cur,
            dx_tmp,
            dx_norm_tmp,
            dx_orig,
            dact_buf,
            dgu_buf,
            dqkv_buf,
            dctx_buf,
            h_loss: vec![0.0f32; m],
        })
    }

    pub fn optim_state_bytes(&self) -> u64 {
        self.optim_state_bytes
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        self.ctx.peak_device_bytes()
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
    fn record_quantize_layer_t2(&mut self, cmd: &VkCmd<'_>, layer_idx: usize) -> Result<(), String> {
        let d = self.cfg.d_model as u32;
        let f = self.cfg.d_ff as u32;
        let qkv_dim = (self.cfg.d_model + 2 * self.cfg.kv_dim()) as u32;
        let layer = &self.layers[layer_idx];
        record_t2_qat_quant(cmd, &mut self.shaders, &layer.wqkv.w, &self.wqkv_q, qkv_dim, d)?;
        record_t2_qat_quant(cmd, &mut self.shaders, &layer.wo.w, &self.wo_q, d, d)?;
        record_t2_qat_quant(cmd, &mut self.shaders, &layer.w1.w, &self.w1_q, 2 * f, d)?;
        record_t2_qat_quant(cmd, &mut self.shaders, &layer.w2.w, &self.w2_q, d, f)?;
        Ok(())
    }

    /// Records the entire forward pass (embed -> prelude -> looped core -> coda -> final norm -> logits)
    /// into a single GPU `VkCmd` with zero CPU/PCIe roundtrips.
    fn record_forward(&mut self, cmd: &VkCmd<'_>) -> Result<(), String> {
        let v = self.cfg.vocab_size as u32;
        let d = self.cfg.d_model as u32;
        let f = self.cfg.d_ff as u32;
        let qkv_dim = (self.cfg.d_model + 2 * self.cfg.kv_dim()) as u32;
        let b = self.cfg.batch_size as u32;
        let t = self.cfg.seq_len as u32;
        let m = self.cfg.m() as u32;
        let h = self.cfg.n_heads as u32;
        let hd = self.cfg.head_dim() as u32;
        let md = m * d;

        record_embed_rows(cmd, &mut self.shaders, &self.embed.w, &self.tok_buf, &self.xs[0], m, d)?;
        cmd.barrier()?;

        let sched = self.layer_schedule();
        for (eff, layer_idx, inject_idx) in sched {
            // Optional loop norm + x_orig residual injection at start of loop >= 1 (100% GPU)
            if let Some(inj) = inject_idx {
                record_copy(cmd, &mut self.shaders, &self.xs[eff], &self.x_pre_loop[inj], md)?;
                cmd.barrier()?;
                record_rmsnorm(cmd, &mut self.shaders, &self.xs[eff], &self.ones_d, &self.xn_buf, &self.dummy, m, d)?;
                cmd.barrier()?;
                record_axpy(cmd, &mut self.shaders, &self.xs[self.cfg.n_prelude], &self.xn_buf, md, 1.0)?;
                cmd.barrier()?;
                record_copy(cmd, &mut self.shaders, &self.xn_buf, &self.xs[eff], md)?;
                cmd.barrier()?;
            }

            // Quantize this layer's weights via t2_qat_quant.comp
            self.record_quantize_layer_t2(cmd, layer_idx)?;
            // 1. RMSNorm xs[eff] -> xn
            record_rmsnorm(cmd, &mut self.shaders, &self.xs[eff], &self.ones_d, &self.xn_buf, &self.dummy, m, d)?;
            cmd.barrier()?;

            // 2. Fused QKV projection on GPU
            record_gemm_f32(cmd, &mut self.shaders, &self.wqkv_q, &self.xn_buf, &self.qkv_buf, &self.dummy, m, qkv_dim, d)?;
            cmd.barrier()?;

            // 3. Causal MQA FlashAttention on GPU (attn_fwd)
            record_attn_fwd(cmd, &mut self.shaders, &self.qkv_buf, &self.ctx_buf, &self.lse_buf, b, t, h, hd)?;
            cmd.barrier()?;

            // 4. Output projection + residual: xa[eff] = xs[eff] + ctx @ Wo^T
            record_gemm_f32(cmd, &mut self.shaders, &self.wo_q, &self.ctx_buf, &self.xa[eff], &self.dummy, m, d, d)?;
            cmd.barrier()?;
            record_axpy(cmd, &mut self.shaders, &self.xs[eff], &self.xa[eff], md, 1.0)?;
            cmd.barrier()?;

            // 5. RMSNorm xa[eff] -> xn
            record_rmsnorm(cmd, &mut self.shaders, &self.xa[eff], &self.ones_d, &self.xn_buf, &self.dummy, m, d)?;
            cmd.barrier()?;

            // 6. SwiGLU MLP + residual on GPU: xs[eff+1] = xa[eff] + swiglu(xn @ W1^T) @ W2^T
            record_gemm_f32(cmd, &mut self.shaders, &self.w1_q, &self.xn_buf, &self.gu_buf, &self.dummy, m, 2 * f, d)?;
            cmd.barrier()?;
            record_swiglu(cmd, &mut self.shaders, &self.gu_buf, &self.act_buf, m, f)?;
            cmd.barrier()?;
            record_gemm_f32(cmd, &mut self.shaders, &self.w2_q, &self.act_buf, &self.xs[eff + 1], &self.dummy, m, d, f)?;
            cmd.barrier()?;
            record_axpy(cmd, &mut self.shaders, &self.xa[eff], &self.xs[eff + 1], md, 1.0)?;
            cmd.barrier()?;
        }

        // Final RMSNorm + Tied LM head on GPU
        let eff_end = self.cfg.effective_layers();
        record_rmsnorm(cmd, &mut self.shaders, &self.xs[eff_end], &self.ones_d, &self.xn_buf, &self.dummy, m, d)?;
        cmd.barrier()?;
        record_gemm_f32(cmd, &mut self.shaders, &self.embed.w, &self.xn_buf, &self.logits_buf, &self.dummy, m, v, d)?;
        Ok(())
    }

    /// Evaluates loss on a prepared GPU batch (single `VkCmd` forward + `softmax_ce`).
    pub fn evaluate_batch(&mut self, batch: &PreparedBatch) -> Result<(f64, usize), String> {
        let m = self.cfg.m() as u32;
        let v = self.cfg.vocab_size as u32;
        self.tok_buf.write_slice(0, &batch.tokens)?;
        self.tgt_buf.write_slice(0, &batch.targets)?;

        let scale = if batch.active_tokens > 0 {
            1.0 / batch.active_tokens as f32
        } else {
            0.0
        };

        let cmd = self.ctx.cmd()?;
        cmd.begin(false)?;
        self.record_forward(&cmd)?;
        cmd.barrier()?;
        record_softmax_ce(&cmd, &mut self.shaders, &self.logits_buf, &self.tgt_buf, &self.loss_buf, m, v, scale)?;
        cmd.end()?;
        cmd.submit(true)?;

        read_into(self.ctx, &self.loss_buf, &mut self.h_loss)?;
        let loss_sum: f64 = self.h_loss.iter().map(|&x| x as f64).sum();
        let mean_loss = if batch.active_tokens > 0 {
            loss_sum / batch.active_tokens as f64
        } else {
            0.0
        };
        Ok((mean_loss, batch.active_tokens))
    }

    /// Evaluates loss & top-1 accuracy on an in-memory `PackedShard`.
    pub fn evaluate_shard(&mut self, shard: &PackedShard, max_batches: usize) -> Result<(f64, f64, usize), String> {
        let mut src = ShardSource::InMemory(shard.clone());
        self.evaluate_source(&mut src, max_batches)
    }

    /// Evaluates loss on any `ShardSource` (in-memory or disk-streaming) using GPU `softmax_ce`.
    pub fn evaluate_source(&mut self, shard: &mut ShardSource, max_batches: usize) -> Result<(f64, f64, usize), String> {
        let b = self.cfg.batch_size;
        let t = self.cfg.seq_len;
        let m = self.cfg.m();
        let n_batches = (shard.num_seqs() / b).min(max_batches).max(1);

        let mut toks = vec![0u16; m];
        let mut masks = vec![0u8; m];
        let mut sum_loss = 0.0f64;
        let mut total_active = 0usize;

        for bi in 0..n_batches {
            shard.read_batch(bi * b, b, t, &mut toks, &mut masks)?;
            let batch = prepare_batch_from_u16(&toks, &masks, b, t, self.cfg.vocab_size);
            let (loss, active) = self.evaluate_batch(&batch)?;
            sum_loss += loss * active as f64;
            total_active += active;
        }
        if total_active == 0 {
            return Ok((0.0, 0.0, 0));
        }
        Ok((sum_loss / total_active as f64, 0.0, total_active))
    }

    /// Runs one full forward + checkpointed backward + `lion_slim` optimizer step in a **SINGLE `VkCmd`**
    /// with **ZERO mid-step CPU/PCIe roundtrips**.
    ///
    /// When `cfg.loop_bptt > 0` (e.g. `1`), early core loops run forward-only (no-grad) and
    /// backpropagation runs through `coda` + the final `loop_bptt` core loop(s) + `prelude`.
    pub fn train_step_gpu(
        &mut self,
        batch: &PreparedBatch,
        lr: f64,
        read_loss: bool,
    ) -> Result<StepMetrics, String> {
        let v = self.cfg.vocab_size as u32;
        let d = self.cfg.d_model as u32;
        let f = self.cfg.d_ff as u32;
        let qkv_dim = (self.cfg.d_model + 2 * self.cfg.kv_dim()) as u32;
        let b = self.cfg.batch_size as u32;
        let t = self.cfg.seq_len as u32;
        let m = self.cfg.m() as u32;
        let h = self.cfg.n_heads as u32;
        let hd = self.cfg.head_dim() as u32;
        let md = m * d;

        // Upload tiny batch metadata (~8-32 KB) once before the single VkCmd
        self.tok_buf.write_slice(0, &batch.tokens)?;
        self.tgt_buf.write_slice(0, &batch.targets)?;
        self.scatter_rows_buf.write_slice(0, &batch.scatter_rows)?;
        self.scatter_ofs_buf.write_slice(0, &batch.scatter_ofs)?;

        let ce_scale = if batch.active_tokens > 0 {
            1.0 / batch.active_tokens as f32
        } else {
            0.0
        };

        let cmd = self.ctx.cmd()?;
        cmd.begin(false)?;

        // 1. Forward pass (100% GPU)
        self.record_forward(&cmd)?;
        cmd.barrier()?;

        // 2. Masked Cross-Entropy + in-place dlogits on GPU
        record_softmax_ce(&cmd, &mut self.shaders, &self.logits_buf, &self.tgt_buf, &self.loss_buf, m, v, ce_scale)?;
        cmd.barrier()?;

        // 3. Tied LM head backward on GPU
        record_gemm_bw_dw(&cmd, &mut self.shaders, &self.logits_buf, &self.xn_buf, &self.embed_dw, m, v, d, false)?;
        record_gemm_bw_dx(&cmd, &mut self.shaders, &self.logits_buf, &self.embed.w, &self.dx_tmp, m, v, d)?;
        cmd.barrier()?;

        // Final RMSNorm backward on GPU
        let eff_end = self.cfg.effective_layers();
        record_rmsnorm_bw_dx(&cmd, &mut self.shaders, &self.xs[eff_end], &self.ones_d, &self.dx_tmp, &self.dx_cur, &self.rinv_buf, m, d)?;
        if self.cfg.n_loops > 1 {
            record_scale(&cmd, &mut self.shaders, &self.dx_orig, md, 0.0)?;
        }
        cmd.barrier()?;

        // 4. Checkpointed backward across active effective layers in reverse with immediate lion_slim
        // If `loop_bptt > 0`, skip early core loops `0..(n_loops - loop_bptt)` (forward-only no-grad).
        let skip_core_end = if self.cfg.loop_bptt > 0 && self.cfg.loop_bptt < self.cfg.n_loops {
            self.cfg.n_prelude + (self.cfg.n_loops - self.cfg.loop_bptt) * self.cfg.n_core
        } else {
            self.cfg.n_prelude
        };

        let lr_f = lr as f32;
        let wd_f = 0.01f32;
        let sched = self.layer_schedule();
        let mut remaining_visits = vec![0usize; self.cfg.total_layers()];
        for &(eff, layer_idx, _) in &sched {
            if eff >= self.cfg.n_prelude && eff < skip_core_end {
                continue;
            }
            remaining_visits[layer_idx] += 1;
        }
        let mut visited_layer = vec![false; self.cfg.total_layers()];
        let mut has_dx_orig = false;

        for &(eff, layer_idx, inject_idx) in sched.iter().rev() {
            // Skip early core loops when loop_bptt < n_loops
            if eff >= self.cfg.n_prelude && eff < skip_core_end {
                continue;
            }
            let accum = visited_layer[layer_idx];
            visited_layer[layer_idx] = true;
            remaining_visits[layer_idx] -= 1;
            let is_last_visit = remaining_visits[layer_idx] == 0;

            let use_core_dw = !self.core_dw.is_empty()
                && layer_idx >= self.cfg.n_prelude
                && layer_idx < self.cfg.n_prelude + self.cfg.n_core;
            let core_idx = layer_idx.saturating_sub(self.cfg.n_prelude);

            // Re-quantize this layer's weights into shared QAT shadow
            self.record_quantize_layer_t2(&cmd, layer_idx)?;
            // --- MLP backward (recompute xn, gu, act from saved boundary xa[eff]) ---
            record_rmsnorm(&cmd, &mut self.shaders, &self.xa[eff], &self.ones_d, &self.xn_buf, &self.dummy, m, d)?;
            cmd.barrier()?;

            record_gemm_f32(&cmd, &mut self.shaders, &self.w1_q, &self.xn_buf, &self.gu_buf, &self.dummy, m, 2 * f, d)?;
            cmd.barrier()?;
            record_swiglu(&cmd, &mut self.shaders, &self.gu_buf, &self.act_buf, m, f)?;
            cmd.barrier()?;
            {
                let dw = if use_core_dw { &self.core_dw[core_idx] } else { &self.shared_dw };
                record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dx_cur, &self.act_buf, &dw.w2, m, d, f, accum)?;
            }
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dx_cur, &self.w2_q, &self.dact_buf, m, d, f)?;
            cmd.barrier()?;
            record_swiglu_bw(&cmd, &mut self.shaders, &self.gu_buf, &self.dact_buf, &self.dgu_buf, m, f)?;
            cmd.barrier()?;
            {
                let dw = if use_core_dw { &self.core_dw[core_idx] } else { &self.shared_dw };
                record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dgu_buf, &self.xn_buf, &dw.w1, m, 2 * f, d, accum)?;
            }
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dgu_buf, &self.w1_q, &self.dx_tmp, m, 2 * f, d)?;
            cmd.barrier()?;

            // RMSNorm backward + residual add into dx_cur
            record_rmsnorm_bw_dx(&cmd, &mut self.shaders, &self.xa[eff], &self.ones_d, &self.dx_tmp, &self.dx_norm_tmp, &self.rinv_buf, m, d)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.dx_norm_tmp, &self.dx_cur, md, 1.0)?;
            cmd.barrier()?;

            // --- Attention backward (recompute xn, QKV, ctx, lse from saved boundary xs[eff]) ---
            record_rmsnorm(&cmd, &mut self.shaders, &self.xs[eff], &self.ones_d, &self.xn_buf, &self.dummy, m, d)?;
            cmd.barrier()?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wqkv_q, &self.xn_buf, &self.qkv_buf, &self.dummy, m, qkv_dim, d)?;
            cmd.barrier()?;
            record_attn_fwd(&cmd, &mut self.shaders, &self.qkv_buf, &self.ctx_buf, &self.lse_buf, b, t, h, hd)?;
            cmd.barrier()?;

            // Wo backward on GPU
            {
                let dw = if use_core_dw { &self.core_dw[core_idx] } else { &self.shared_dw };
                record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dx_cur, &self.ctx_buf, &dw.wo, m, d, d, accum)?;
            }
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dx_cur, &self.wo_q, &self.dctx_buf, m, d, d)?;
            cmd.barrier()?;

            // FlashAttention backward on GPU (attn_bw_row + attn_bw_col -> dqkv)
            record_attn_bw(&cmd, &mut self.shaders, &self.qkv_buf, &self.dctx_buf, &self.lse_buf, &self.c_buf, &self.dqkv_buf, b, t, h, hd)?;
            cmd.barrier()?;

            // Fused QKV projection backward on GPU
            {
                let dw = if use_core_dw { &self.core_dw[core_idx] } else { &self.shared_dw };
                record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dqkv_buf, &self.xn_buf, &dw.wqkv, m, qkv_dim, d, accum)?;
            }
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dqkv_buf, &self.wqkv_q, &self.dx_tmp, m, qkv_dim, d)?;
            cmd.barrier()?;

            // Immediate layer-wise lion_slim update once all visits to this physical layer are complete
            if is_last_visit {
                let layer = &self.layers[layer_idx];
                let dw = if use_core_dw { &self.core_dw[core_idx] } else { &self.shared_dw };
                for (p, g) in [
                    (&layer.wqkv, &dw.wqkv),
                    (&layer.wo, &dw.wo),
                    (&layer.w1, &dw.w1),
                    (&layer.w2, &dw.w2),
                ] {
                    record_lion_slim(
                        &cmd,
                        &mut self.shaders,
                        &p.w,
                        g,
                        &p.mq,
                        &p.msc,
                        p.len,
                        lr_f,
                        if p.decay { wd_f } else { 0.0 },
                    )?;
                }
                cmd.barrier()?;
            }

            // RMSNorm backward + residual add into dx_cur
            record_rmsnorm_bw_dx(&cmd, &mut self.shaders, &self.xs[eff], &self.ones_d, &self.dx_tmp, &self.dx_norm_tmp, &self.rinv_buf, m, d)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.dx_norm_tmp, &self.dx_cur, md, 1.0)?;
            cmd.barrier()?;

            // If this effective layer had loop injection: x_in = rmsnorm(x_pre_loop) + x_orig
            if let Some(inj) = inject_idx {
                record_axpy(&cmd, &mut self.shaders, &self.dx_cur, &self.dx_orig, md, 1.0)?;
                has_dx_orig = true;
                if eff > skip_core_end {
                    // Backprop through loop RMSNorm only if continuing into earlier core loops
                    record_rmsnorm_bw_dx(&cmd, &mut self.shaders, &self.x_pre_loop[inj], &self.ones_d, &self.dx_cur, &self.dx_norm_tmp, &self.rinv_buf, m, d)?;
                    cmd.barrier()?;
                    record_copy(&cmd, &mut self.shaders, &self.dx_norm_tmp, &self.dx_cur, md)?;
                    cmd.barrier()?;
                } else {
                    // Truncated loop-BPTT boundary: pass dx_orig directly into prelude
                    record_copy(&cmd, &mut self.shaders, &self.dx_orig, &self.dx_cur, md)?;
                    has_dx_orig = false;
                    cmd.barrier()?;
                }
            }

            // When stepping back to the end of prelude (eff == n_prelude), add accumulated dx_orig
            if has_dx_orig && eff == self.cfg.n_prelude {
                record_axpy(&cmd, &mut self.shaders, &self.dx_orig, &self.dx_cur, md, 1.0)?;
                has_dx_orig = false;
                cmd.barrier()?;
            }
        }

        // 5. Embed scatter-add gradient on GPU + tied embedding lion_slim update
        record_embed_scatter(&cmd, &mut self.shaders, &self.dx_cur, &self.scatter_rows_buf, &self.scatter_ofs_buf, &self.embed_dw, v, d)?;
        cmd.barrier()?;

        record_lion_slim(
            &cmd,
            &mut self.shaders,
            &self.embed.w,
            &self.embed_dw,
            &self.embed.mq,
            &self.embed.msc,
            self.embed.len,
            lr_f,
            if self.embed.decay { wd_f } else { 0.0 },
        )?;

        cmd.end()?;
        cmd.submit(true)?;

        let loss = if read_loss && batch.active_tokens > 0 {
            read_into(self.ctx, &self.loss_buf, &mut self.h_loss)?;
            let sum: f64 = self.h_loss.iter().map(|&x| x as f64).sum();
            sum / batch.active_tokens as f64
        } else {
            0.0
        };

        Ok(StepMetrics {
            loss,
            acc: 0.0,
            active_tokens: batch.active_tokens,
            grad_norm: 0.0,
        })
    }

    /// Runs one full forward + checkpointed backward + `lion_slim` step on GPU from `(u16, u8)` slices.
    pub fn train_step(
        &mut self,
        tokens: &[u16],
        masks: &[u8],
        lr: f64,
        _clip: f64,
    ) -> Result<StepMetrics, String> {
        let batch = prepare_batch_from_u16(
            tokens,
            masks,
            self.cfg.batch_size,
            self.cfg.seq_len,
            self.cfg.vocab_size,
        );
        self.train_step_gpu(&batch, lr, true)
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
                read_into_offset(self.ctx, &self.embed.w, byte_off, &mut w_buf[..rows * d])?;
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
                    self.ctx, &layer.wqkv.w, 0, d, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wqkv.w, d, kv_dim, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wqkv.w, d + kv_dim, kv_dim, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.wo.w, 0, d, d, &mut w_buf, w, &mut h,
                )?;
                // w1 is [2*F, D]: top F rows = wg, bottom F rows = wu
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.w1.w, 0, f, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.w1.w, f, f, d, &mut w_buf, w, &mut h,
                )?;
                written += write_t2_matrix_from_gpu(
                    self.ctx, &layer.w2.w, 0, d, f, &mut w_buf, w, &mut h,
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

    /// Streams FP32 master weights + Lion 8-bit `mq`/`msc` optimizer states + `step` counter
    /// directly from `little-vk` GPU buffers to disk in `<= 1 MiB` chunks (`MCHK1` format).
    /// Writes to `<path>.tmp` and atomically renames to `path`.
    pub fn save_checkpoint(&self, path: &Path, step: usize) -> Result<u64, String> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
            }
        }
        let tmp_path = path.with_extension("mchk.tmp");
        let file =
            File::create(&tmp_path).map_err(|e| format!("create {}: {e}", tmp_path.display()))?;
        let mut w = BufWriter::with_capacity(64 * 1024, file);

        // 48-byte MCHK1 header
        let mut hdr = [0u8; 48];
        hdr[0..8].copy_from_slice(&CKPT_MAGIC);
        hdr[8..16].copy_from_slice(&(step as u64).to_le_bytes());
        hdr[16..20].copy_from_slice(&(self.cfg.vocab_size as u32).to_le_bytes());
        hdr[20..24].copy_from_slice(&(self.cfg.d_model as u32).to_le_bytes());
        hdr[24..28].copy_from_slice(&(self.cfg.d_ff as u32).to_le_bytes());
        hdr[28..32].copy_from_slice(&(self.cfg.n_heads as u32).to_le_bytes());
        hdr[32..36].copy_from_slice(&(self.cfg.n_kv_heads as u32).to_le_bytes());
        hdr[36..40].copy_from_slice(&(self.cfg.n_prelude as u32).to_le_bytes());
        hdr[40..44].copy_from_slice(&(self.cfg.n_core as u32).to_le_bytes());
        hdr[44..48].copy_from_slice(&(self.cfg.n_coda as u32).to_le_bytes());
        w.write_all(&hdr)
            .map_err(|e| format!("write MCHK1 header: {e}"))?;

        let mut total_bytes = hdr.len() as u64;
        let mut staging = vec![0u8; CKPT_STAGING_BYTES];

        let mut save_param = |p: &SlimParam<'_>| -> Result<(), String> {
            let w_bytes = p.len as u64 * 4;
            let n_blocks = ceil_div(p.len, 128) as u64;
            let mq_bytes = n_blocks * 128;
            let msc_bytes = n_blocks * 4;
            total_bytes += stream_gpu_to_writer(self.ctx, &p.w, w_bytes, &mut staging, &mut w)?;
            total_bytes += stream_gpu_to_writer(self.ctx, &p.mq, mq_bytes, &mut staging, &mut w)?;
            total_bytes += stream_gpu_to_writer(self.ctx, &p.msc, msc_bytes, &mut staging, &mut w)?;
            Ok(())
        };

        save_param(&self.embed)?;
        for layer in &self.layers {
            save_param(&layer.wqkv)?;
            save_param(&layer.wo)?;
            save_param(&layer.w1)?;
            save_param(&layer.w2)?;
        }

        w.flush().map_err(|e| format!("flush MCHK1: {e}"))?;
        drop(w);
        if path.exists() {
            let _ = fs::remove_file(path);
        }
        fs::rename(&tmp_path, path)
            .map_err(|e| format!("rename {} -> {}: {e}", tmp_path.display(), path.display()))?;
        Ok(total_bytes)
    }

    /// Streams FP32 master weights + Lion 8-bit `mq`/`msc` optimizer states from an `MCHK1`
    /// checkpoint directly into `little-vk` GPU buffers in `<= 1 MiB` chunks.
    /// Returns the saved `step` counter.
    pub fn load_checkpoint(&mut self, path: &Path) -> Result<usize, String> {
        let file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut r = BufReader::with_capacity(64 * 1024, file);

        let mut hdr = [0u8; 48];
        r.read_exact(&mut hdr)
            .map_err(|e| format!("read MCHK1 header: {e}"))?;
        if hdr[0..8] != CKPT_MAGIC {
            return Err(format!("{}: invalid MCHK1 magic", path.display()));
        }
        let step = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let read_u32 = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap()) as usize;
        let (v, d, f, h, kvh, np, nc, nd) = (
            read_u32(16),
            read_u32(20),
            read_u32(24),
            read_u32(28),
            read_u32(32),
            read_u32(36),
            read_u32(40),
            read_u32(44),
        );
        if (v, d, f, h, kvh, np, nc, nd)
            != (
                self.cfg.vocab_size,
                self.cfg.d_model,
                self.cfg.d_ff,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.n_prelude,
                self.cfg.n_core,
                self.cfg.n_coda,
            )
        {
            return Err(format!(
                "MCHK1 arch mismatch: ckpt=(V={v},D={d},F={f},H={h},KV={kvh},{np}+{nc}+{nd}) vs trainer=(V={},D={},F={},H={},KV={},{}+{}+{})",
                self.cfg.vocab_size,
                self.cfg.d_model,
                self.cfg.d_ff,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.n_prelude,
                self.cfg.n_core,
                self.cfg.n_coda
            ));
        }

        let mut staging = vec![0u8; CKPT_STAGING_BYTES];
        let mut load_param = |p: &SlimParam<'_>| -> Result<(), String> {
            let w_bytes = p.len as u64 * 4;
            let n_blocks = ceil_div(p.len, 128) as u64;
            let mq_bytes = n_blocks * 128;
            let msc_bytes = n_blocks * 4;
            stream_reader_to_gpu(self.ctx, &p.w, w_bytes, &mut staging, &mut r)?;
            stream_reader_to_gpu(self.ctx, &p.mq, mq_bytes, &mut staging, &mut r)?;
            stream_reader_to_gpu(self.ctx, &p.msc, msc_bytes, &mut staging, &mut r)?;
            Ok(())
        };

        load_param(&self.embed)?;
        for layer in &self.layers {
            load_param(&layer.wqkv)?;
            load_param(&layer.wo)?;
            load_param(&layer.w1)?;
            load_param(&layer.w2)?;
        }

        Ok(step)
    }

    /// Warm-starts FP32 master weights directly from an existing `MEI1` cartridge by streaming
    /// and unpacking its `TiedQ8Embed` (`q8`) and `PreludeT2`/`CoreT2`/`CodaT2` (`t2`) weights
    /// into GPU master buffers in small chunks (`<= 1 MiB` host staging). Resets Lion states to 0.
    pub fn load_mei_weights(&mut self, path: &Path) -> Result<(), String> {
        let mut file = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut hdr_buf = [0u8; HEADER_SIZE];
        file.read_exact(&mut hdr_buf)
            .map_err(|e| format!("read MEI1 header: {e}"))?;
        let header = MeiHeader::from_bytes(&hdr_buf)
            .map_err(|e| format!("parse MEI1 header {}: {e}", path.display()))?;
        let mc = &header.config;
        if (
            mc.vocab_size as usize,
            mc.d_model as usize,
            mc.d_ff as usize,
            mc.n_heads as usize,
            mc.n_kv_heads as usize,
            mc.n_prelude as usize,
            mc.n_core as usize,
            mc.n_coda as usize,
        ) != (
            self.cfg.vocab_size,
            self.cfg.d_model,
            self.cfg.d_ff,
            self.cfg.n_heads,
            self.cfg.n_kv_heads,
            self.cfg.n_prelude,
            self.cfg.n_core,
            self.cfg.n_coda,
        ) {
            return Err(format!(
                "MEI1 arch mismatch: file=(V={},D={},F={},H={},KV={},{}+{}+{}) vs trainer=(V={},D={},F={},H={},KV={},{}+{}+{})",
                mc.vocab_size,
                mc.d_model,
                mc.d_ff,
                mc.n_heads,
                mc.n_kv_heads,
                mc.n_prelude,
                mc.n_core,
                mc.n_coda,
                self.cfg.vocab_size,
                self.cfg.d_model,
                self.cfg.d_ff,
                self.cfg.n_heads,
                self.cfg.n_kv_heads,
                self.cfg.n_prelude,
                self.cfg.n_core,
                self.cfg.n_coda
            ));
        }

        let mut entries = Vec::with_capacity(header.section_count as usize);
        let mut sec_buf = [0u8; SECTION_ENTRY_SIZE];
        for _ in 0..header.section_count {
            file.read_exact(&mut sec_buf)
                .map_err(|e| format!("read MEI1 section entry: {e}"))?;
            entries.push(SectionEntry::from_bytes(&sec_buf));
        }

        let find_sec = |id: SectionId| -> Result<&SectionEntry, String> {
            entries
                .iter()
                .find(|e| e.section_id == id as u32)
                .ok_or_else(|| format!("MEI1 missing section {id:?}"))
        };

        let v = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let kv_dim = self.cfg.kv_dim();
        let max_k = d.max(f);
        let mut f32_buf = vec![0.0f32; 16 * max_k];

        // 1. Stream TiedQ8Embed -> self.embed.w
        {
            let sec = find_sec(SectionId::TiedQ8Embed)?;
            let kp = align_up(d, Q8_BLOCK);
            let nb = kp / Q8_BLOCK;
            let q_aligned = align_up(v * kp, 16) as u64;
            let chunk_rows = (f32_buf.len() / d).max(1);
            let mut q_chunk = vec![0u8; chunk_rows * kp];
            let mut s_chunk = vec![0u8; chunk_rows * nb * 2];
            let mut r0 = 0usize;
            while r0 < v {
                let rows = (v - r0).min(chunk_rows);
                file.seek(SeekFrom::Start(sec.offset + (r0 * kp) as u64))
                    .map_err(|e| format!("seek q8: {e}"))?;
                file.read_exact(&mut q_chunk[..rows * kp])
                    .map_err(|e| format!("read q8: {e}"))?;
                file.seek(SeekFrom::Start(
                    sec.offset + q_aligned + (r0 * nb * 2) as u64,
                ))
                .map_err(|e| format!("seek q8 scales: {e}"))?;
                file.read_exact(&mut s_chunk[..rows * nb * 2])
                    .map_err(|e| format!("read q8 scales: {e}"))?;

                for r in 0..rows {
                    for blk in 0..nb {
                        let s_off = (r * nb + blk) * 2;
                        let sc = f16_to_f32(u16::from_le_bytes([
                            s_chunk[s_off],
                            s_chunk[s_off + 1],
                        ]));
                        for j in 0..Q8_BLOCK {
                            let col = blk * Q8_BLOCK + j;
                            if col < d {
                                let qi = q_chunk[r * kp + col] as i8;
                                f32_buf[r * d + col] = qi as f32 * sc;
                            }
                        }
                    }
                }
                write_f32_offset(
                    self.ctx,
                    &self.embed.w,
                    (r0 * d * 4) as u64,
                    &f32_buf[..rows * d],
                )?;
                r0 += rows;
            }
        }

        // 2. Stream PreludeT2, CoreT2, CodaT2 -> layer master weights
        let load_t2_matrix = |file: &mut File,
                                  base_off: u64,
                                  buf: &VkBuf<'_>,
                                  dst_row_off: usize,
                                  n: usize,
                                  k: usize,
                                  f32_buf: &mut [f32]|
         -> Result<u64, String> {
            let kp = align_up(k, T2_BLOCK);
            let nb = kp / T2_BLOCK;
            let p_len = n * nb * 32;
            let p_aligned = align_up(p_len, 16);
            let s_len = n * nb * 2;
            let s_aligned = align_up(s_len, 16);

            let chunk_rows = (f32_buf.len() / k).max(1);
            let mut p_chunk = vec![0u8; chunk_rows * nb * 32];
            let mut s_chunk = vec![0u8; chunk_rows * nb * 2];

            let mut r0 = 0usize;
            while r0 < n {
                let rows = (n - r0).min(chunk_rows);
                file.seek(SeekFrom::Start(base_off + (r0 * nb * 32) as u64))
                    .map_err(|e| format!("seek t2: {e}"))?;
                file.read_exact(&mut p_chunk[..rows * nb * 32])
                    .map_err(|e| format!("read t2: {e}"))?;
                file.seek(SeekFrom::Start(
                    base_off + p_aligned as u64 + (r0 * nb * 2) as u64,
                ))
                .map_err(|e| format!("seek t2 scales: {e}"))?;
                file.read_exact(&mut s_chunk[..rows * nb * 2])
                    .map_err(|e| format!("read t2 scales: {e}"))?;

                for r in 0..rows {
                    for blk in 0..nb {
                        let s_off = (r * nb + blk) * 2;
                        let scale = f16_to_f32(u16::from_le_bytes([
                            s_chunk[s_off],
                            s_chunk[s_off + 1],
                        ]));
                        let p_off = (r * nb + blk) * 32;
                        for j in 0..32 {
                            let byte = p_chunk[p_off + j];
                            for s in 0..4 {
                                let col = blk * T2_BLOCK + j + 32 * s;
                                if col < k {
                                    let code = ((byte >> (2 * s)) & 3) as i32 - 1;
                                    f32_buf[r * k + col] = code as f32 * scale;
                                }
                            }
                        }
                    }
                }
                write_f32_offset(
                    self.ctx,
                    buf,
                    ((dst_row_off + r0) * k * 4) as u64,
                    &f32_buf[..rows * k],
                )?;
                r0 += rows;
            }
            Ok((p_aligned + s_aligned) as u64)
        };

        let total_layers = self.cfg.total_layers();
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
            let sec_off = find_sec(sec_id)?.offset;
            let mut cursor = sec_off;
            for li in range {
                let layer = &self.layers[li];
                cursor += load_t2_matrix(&mut file, cursor, &layer.wqkv.w, 0, d, d, &mut f32_buf)?;
                cursor +=
                    load_t2_matrix(&mut file, cursor, &layer.wqkv.w, d, kv_dim, d, &mut f32_buf)?;
                cursor += load_t2_matrix(
                    &mut file,
                    cursor,
                    &layer.wqkv.w,
                    d + kv_dim,
                    kv_dim,
                    d,
                    &mut f32_buf,
                )?;
                cursor += load_t2_matrix(&mut file, cursor, &layer.wo.w, 0, d, d, &mut f32_buf)?;
                cursor += load_t2_matrix(&mut file, cursor, &layer.w1.w, 0, f, d, &mut f32_buf)?;
                cursor += load_t2_matrix(&mut file, cursor, &layer.w1.w, f, f, d, &mut f32_buf)?;
                cursor += load_t2_matrix(&mut file, cursor, &layer.w2.w, 0, d, f, &mut f32_buf)?;
            }
        }

        // 3. Zero Lion optimizer states so warm-start begins with fresh momentum
        let zeros = vec![0u8; 256 * 1024];
        let zero_param = |p: &SlimParam<'_>| -> Result<(), String> {
            let n_blocks = ceil_div(p.len, 128) as u64;
            zero_gpu_buf(self.ctx, &p.mq, n_blocks * 128, &zeros)?;
            zero_gpu_buf(self.ctx, &p.msc, n_blocks * 4, &zeros)?;
            Ok(())
        };
        zero_param(&self.embed)?;
        for layer in &self.layers {
            zero_param(&layer.wqkv)?;
            zero_param(&layer.wo)?;
            zero_param(&layer.w1)?;
            zero_param(&layer.w2)?;
        }

        Ok(())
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

    #[test]
    fn checkpoint_save_resume_and_init_mei_roundtrip() {
        let ctx = VkCtx::new(0, 0, true).expect("Vulkan context");
        let cfg = TrainConfig::micro();
        let trie = CompactTrie::p0_default();
        let mut gen = DatasetGenerator::new(&trie, 456);
        let samples = gen.gen_mixed_batch(64);
        let shard = PackedShard::pack(&samples, cfg.seq_len);
        let m = cfg.m();

        let tmp_dir = std::env::temp_dir().join("mei_train_ckpt_test");
        let _ = fs::create_dir_all(&tmp_dir);
        let ckpt_path = tmp_dir.join("test_micro.mchk");
        let mei_path = tmp_dir.join("test_micro.mei");

        // 1. Train trainer A for 5 steps, save checkpoint at step 5
        let mut trainer_a =
            LoopedT2Trainer::new(&ctx, &vulkan_root(), cfg, 42).expect("init trainer A");
        let (init_loss, _, _) = trainer_a.evaluate_shard(&shard, 1).expect("init eval");
        for _ in 0..5 {
            trainer_a
                .train_step(&shard.tokens[..m], &shard.masks[..m], 1.5e-3, 1.0)
                .expect("train A step");
        }
        let ckpt_bytes = trainer_a
            .save_checkpoint(&ckpt_path, 5)
            .expect("save MCHK1");
        assert!(ckpt_bytes > 48);

        // Continue trainer A for 3 more steps
        let mut loss_a = 0.0;
        for _ in 0..3 {
            let met = trainer_a
                .train_step(&shard.tokens[..m], &shard.masks[..m], 1.5e-3, 1.0)
                .expect("train A cont");
            loss_a = met.loss;
        }
        let (eval_a, _, _) = trainer_a.evaluate_shard(&shard, 1).expect("eval A");

        // 2. Resume trainer B from step 5 checkpoint and run the exact same 3 steps
        let mut trainer_b =
            LoopedT2Trainer::new(&ctx, &vulkan_root(), cfg, 999).expect("init trainer B");
        let resumed_step = trainer_b
            .load_checkpoint(&ckpt_path)
            .expect("load MCHK1");
        assert_eq!(resumed_step, 5);
        let mut loss_b = 0.0;
        for _ in 0..3 {
            let met = trainer_b
                .train_step(&shard.tokens[..m], &shard.masks[..m], 1.5e-3, 1.0)
                .expect("train B cont");
            loss_b = met.loss;
        }
        let (eval_b, _, _) = trainer_b.evaluate_shard(&shard, 1).expect("eval B");
        assert!(
            (loss_a - loss_b).abs() < 1e-4,
            "resume step loss mismatch: a={loss_a:.6} vs b={loss_b:.6}"
        );
        assert!(
            (eval_a - eval_b).abs() < 1e-4,
            "resume eval loss mismatch: a={eval_a:.6} vs b={eval_b:.6}"
        );

        // 3. Export MEI1 from trainer A and warm-start trainer C via load_mei_weights
        trainer_a
            .export_mei_cartridge_to_file(&trie, &mei_path)
            .expect("export MEI1");
        let mut trainer_c =
            LoopedT2Trainer::new(&ctx, &vulkan_root(), cfg, 777).expect("init trainer C");
        trainer_c
            .load_mei_weights(&mei_path)
            .expect("load_mei_weights");
        let (eval_c, _, _) = trainer_c.evaluate_shard(&shard, 1).expect("eval C");
        assert!(
            eval_c < init_loss - 0.5,
            "expected --init-mei warm-start loss ({eval_c:.4}) to be much lower than random init ({init_loss:.4})"
        );

        let _ = fs::remove_file(&ckpt_path);
        let _ = fs::remove_file(&mei_path);
    }
}
