//! Vulkan GPU looped `t2` + `q8` runtime over `little-vk` (AMD Radeon RX 6600).
//!
//! - **Single-stream (`B = 1`) decode**: 100% GPU-resident, **1 `VkCmd` submit per token**
//!   with zero mid-layer PCIe syncs (`embed_gather` -> `rmsnorm_q` -> `gemvq_t2_m1_rn4_l16`
//!   -> optional `QK_NORM` (`rmsnorm`) -> `rope` (`rope_theta`) -> `attn_gqa_decode_q8`
//!   (GPU Q8 KV cache) -> `quant_rows` -> `gemvq_t2_m1_rn4_l16_res` -> `rmsnorm_q`
//!   -> `gemvq_t2_m1_rn4_l16` (`Wgu`) -> `quant_rows_swiglu` -> `gemvq_t2_m1_rn4_l16_res`
//!   -> `UNTIED_LOOP_NORMS` + `LEARNED_LOOP_ALPHA` -> `rmsnorm_q` -> `gemvq_q8_m1_l8` -> `argmax`).
//! - **Batched (`B > 1`) decode**: Uses tiled `gemm_t2_b64x64_t8` / `gemm_q8_b64x64_t8` with
//!   full `640M+` (`flags=0x7b`) feature parity (`rope_theta`, `QK_NORM`, `UNTIED_LOOP_NORMS`,
//!   `LEARNED_LOOP_ALPHA`).

use std::path::Path;
use std::time::Instant;

use little_vk::host::{VkBuf, VkCmd, VkCtx};
use little_vk::ops::{self, ceil_div, RmsNormPush};
use little_vk::pack::{f16_to_f32, repack_t2_gemm_to_vk};
use little_vk::shaders::ShaderLib;

use crate::model::{q8_kp, t2_kp, LayerWeights, MeiModel, Q8MatrixView, T2MatrixView};

/// Guaranteed Vulkan `minStorageBufferOffsetAlignment`-safe row stride (bytes) for per-position RoPE tables.
const ROPE_ROW_ALIGN_BYTES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantRowsPush {
    kp: u32,
    kvalid: u32,
    lda: u32,
    up_off: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct GemvQPush {
    n: u32,
    m: u32,
    nb: u32,
    ldy: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedGatherPush {
    h: u32,
    ldemb: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RopePush {
    ld: u32,
    hd: u32,
    t: u32,
    pairs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnGqaDecodeQ8Push {
    pos: u32,
    max_ctx: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxPush {
    v: u32,
}

struct VkT2Weight<'a> {
    wt: VkBuf<'a>,
    wsc: VkBuf<'a>,
    n: u32,
    kp: u32,
}

struct VkQ8Weight<'a> {
    wq: VkBuf<'a>,
    wsc: VkBuf<'a>,
    n: u32,
    kp: u32,
}

struct VkLayer<'a> {
    wq: VkT2Weight<'a>,
    wk: VkT2Weight<'a>,
    wv: VkT2Weight<'a>,
    wo: VkT2Weight<'a>,
    /// Fused `[Gate; Up]` stacked as `[2*f, d]` so one T2 GEMV/GEMM + one `quant_rows_swiglu` runs the whole FFN up-path.
    wgu: VkT2Weight<'a>,
    wd: VkT2Weight<'a>,
    norm_attn: VkBuf<'a>,
    norm_ffn: VkBuf<'a>,
    norm_q: Option<VkBuf<'a>>,
    norm_k: Option<VkBuf<'a>>,
    norm_q_host: Option<Vec<f32>>,
    norm_k_host: Option<Vec<f32>>,
}

/// Per-stage GPU microsecond breakdown for one `B = 1` decode token (measured via Vulkan timestamps).
#[derive(Debug, Clone, Default)]
pub struct VkDecodeProfile {
    pub total_wall_us: f64,
    pub total_gpu_us: f64,
    pub embed_us: f64,
    pub rmsnorm_q_us: f64,
    pub qkv_gemv_us: f64,
    pub qk_norm_us: f64,
    pub rope_us: f64,
    pub attn_q8_us: f64,
    pub quant_attn_us: f64,
    pub wo_res_us: f64,
    pub ffn_norm_q_us: f64,
    pub ffn_gu_gemv_us: f64,
    pub swiglu_quant_us: f64,
    pub ffn_wd_res_us: f64,
    pub loop_inject_us: f64,
    pub lm_head_us: f64,
    pub dispatches_per_token: usize,
    pub submits_per_token: usize,
}

fn upload_t2<'a>(ctx: &'a VkCtx, w: &T2MatrixView<'_>, label: &str) -> Result<VkT2Weight<'a>, String> {
    let kp = t2_kp(w.k);
    let vk_words = repack_t2_gemm_to_vk(w.packed, w.n, kp);
    let wt = ctx.alloc_slice(&vk_words, &format!("{label}_wt"))?;
    let wsc = ctx.alloc_slice(w.scales, &format!("{label}_wsc"))?;
    Ok(VkT2Weight {
        wt,
        wsc,
        n: w.n as u32,
        kp: kp as u32,
    })
}

fn upload_t2_stacked<'a>(
    ctx: &'a VkCtx,
    top: &T2MatrixView<'_>,
    bot: &T2MatrixView<'_>,
    label: &str,
) -> Result<VkT2Weight<'a>, String> {
    debug_assert_eq!(top.k, bot.k);
    let kp = t2_kp(top.k);
    let mut vk_words = repack_t2_gemm_to_vk(top.packed, top.n, kp);
    vk_words.extend_from_slice(&repack_t2_gemm_to_vk(bot.packed, bot.n, kp));
    let mut scales = Vec::with_capacity(top.scales.len() + bot.scales.len());
    scales.extend_from_slice(top.scales);
    scales.extend_from_slice(bot.scales);
    let wt = ctx.alloc_slice(&vk_words, &format!("{label}_wt"))?;
    let wsc = ctx.alloc_slice(&scales, &format!("{label}_wsc"))?;
    Ok(VkT2Weight {
        wt,
        wsc,
        n: (top.n + bot.n) as u32,
        kp: kp as u32,
    })
}

fn upload_layer<'a>(ctx: &'a VkCtx, l: &LayerWeights<'_>, tag: &str) -> Result<VkLayer<'a>, String> {
    let norm_q = match l.norm_q {
        Some(s) => Some(ctx.alloc_slice(s, &format!("{tag}_nq"))?),
        None => None,
    };
    let norm_k = match l.norm_k {
        Some(s) => Some(ctx.alloc_slice(s, &format!("{tag}_nk"))?),
        None => None,
    };
    Ok(VkLayer {
        wq: upload_t2(ctx, &l.wq, &format!("{tag}_wq"))?,
        wk: upload_t2(ctx, &l.wk, &format!("{tag}_wk"))?,
        wv: upload_t2(ctx, &l.wv, &format!("{tag}_wv"))?,
        wo: upload_t2(ctx, &l.wo, &format!("{tag}_wo"))?,
        wgu: upload_t2_stacked(ctx, &l.wg, &l.wu, &format!("{tag}_wgu"))?,
        wd: upload_t2(ctx, &l.wd, &format!("{tag}_wd"))?,
        norm_attn: ctx.alloc_slice(l.norm_attn, &format!("{tag}_na"))?,
        norm_ffn: ctx.alloc_slice(l.norm_ffn, &format!("{tag}_nf"))?,
        norm_q,
        norm_k,
        norm_q_host: l.norm_q.map(|s| s.to_vec()),
        norm_k_host: l.norm_k.map(|s| s.to_vec()),
    })
}

/// Streams dequantized Q8 embeddings into a device-local `f32` table in 64-row chunks
/// so host RAM never spikes during initialization.
fn upload_embed_f32<'a>(ctx: &'a VkCtx, embed: &Q8MatrixView<'_>) -> Result<VkBuf<'a>, String> {
    let vocab = embed.n;
    let d = embed.k;
    let kp = q8_kp(d);
    let nb = kp / 32;
    let buf = ctx.alloc((vocab * d * 4) as u64, false, "embed_f32")?;
    let chunk_rows = 64usize;
    let mut tmp = vec![0.0f32; chunk_rows * d];
    let mut row = 0usize;
    while row < vocab {
        let take = (vocab - row).min(chunk_rows);
        for r in 0..take {
            let src_row = row + r;
            let q_row = &embed.wq[src_row * kp..src_row * kp + d];
            let s_row = &embed.scales[src_row * nb..(src_row + 1) * nb];
            let dst = &mut tmp[r * d..(r + 1) * d];
            for blk in 0..nb {
                let s = f16_to_f32(s_row[blk]);
                let start = blk * 32;
                let end = (start + 32).min(d);
                for i in start..end {
                    dst[i] = (q_row[i] as f32) * s;
                }
            }
        }
        buf.write_slice((row * d * 4) as u64, &tmp[..take * d])?;
        row += take;
    }
    Ok(buf)
}

#[inline]
fn apply_rope_inplace(
    buf: &mut [f32],
    n_heads: usize,
    head_dim: usize,
    pos: usize,
    rope_theta: f32,
) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    let hd_f = head_dim as f32;
    for i in 0..half {
        let freq = 1.0f32 / rope_theta.powf((2 * i) as f32 / hd_f);
        let angle = pos_f * freq;
        let (s, c) = angle.sin_cos();
        for h in 0..n_heads {
            let base = h * head_dim;
            let x1 = buf[base + i];
            let x2 = buf[base + i + half];
            buf[base + i] = x1 * c - x2 * s;
            buf[base + i + half] = x1 * s + x2 * c;
        }
    }
}

#[inline]
fn rmsnorm_heads_inplace(buf: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize) {
    let eps = 1e-5f32;
    for h in 0..n_heads {
        let slice = &mut buf[h * head_dim..(h + 1) * head_dim];
        let mut ss = 0.0f32;
        for &v in slice.iter() {
            ss += v * v;
        }
        let inv = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for i in 0..head_dim {
            slice[i] = slice[i] * inv * w[i];
        }
    }
}

/// Per-effective-layer ring-buffer Q8 KV cache (used only for batched `B > 1` decode).
struct VkKvCache {
    max_batch: usize,
    window: usize,
    kv_dim: usize,
    k_q: Vec<i8>,
    k_s: Vec<f32>,
    v_q: Vec<i8>,
    v_s: Vec<f32>,
    pos: Vec<usize>,
}

impl VkKvCache {
    fn new(n_layers: usize, max_batch: usize, window: usize, kv_dim: usize) -> Self {
        let total_slots = n_layers * max_batch * window;
        Self {
            max_batch,
            window,
            kv_dim,
            k_q: vec![0i8; total_slots * kv_dim],
            k_s: vec![0.0f32; total_slots],
            v_q: vec![0i8; total_slots * kv_dim],
            v_s: vec![0.0f32; total_slots],
            pos: vec![0usize; max_batch],
        }
    }

    fn reset(&mut self) {
        self.pos.fill(0);
    }

    #[inline]
    fn slot_index(&self, layer: usize, b: usize, slot: usize) -> usize {
        ((layer * self.max_batch + b) * self.window) + slot
    }

    #[inline]
    fn write_kv(&mut self, layer: usize, b: usize, k_row: &[f32], v_row: &[f32]) {
        let slot = self.pos[b] % self.window;
        let idx = self.slot_index(layer, b, slot);
        let base = idx * self.kv_dim;

        let mut k_amax = 0.0f32;
        let mut v_amax = 0.0f32;
        for i in 0..self.kv_dim {
            k_amax = k_amax.max(k_row[i].abs());
            v_amax = v_amax.max(v_row[i].abs());
        }
        let ks = if k_amax > 0.0 { k_amax / 127.0 } else { 1.0 };
        let vs = if v_amax > 0.0 { v_amax / 127.0 } else { 1.0 };
        let inv_ks = 1.0 / ks;
        let inv_vs = 1.0 / vs;
        self.k_s[idx] = ks;
        self.v_s[idx] = vs;
        for i in 0..self.kv_dim {
            self.k_q[base + i] = (k_row[i] * inv_ks).round().clamp(-127.0, 127.0) as i8;
            self.v_q[base + i] = (v_row[i] * inv_vs).round().clamp(-127.0, 127.0) as i8;
        }
    }

    fn advance(&mut self, batch: usize) {
        for b in 0..batch {
            self.pos[b] += 1;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_gqa_attention(
    kv: &mut VkKvCache,
    scores: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &[f32],
    attn_out: &mut [f32],
    eff_idx: usize,
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    rope_theta: f32,
    norm_q: Option<&[f32]>,
    norm_k: Option<&[f32]>,
) {
    let d = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();

    for b in 0..batch {
        let pos = kv.pos[b];
        if let Some(nq) = norm_q {
            rmsnorm_heads_inplace(&mut q[b * d..(b + 1) * d], nq, n_heads, head_dim);
        }
        if let Some(nk) = norm_k {
            rmsnorm_heads_inplace(&mut k[b * kv_dim..(b + 1) * kv_dim], nk, n_kv_heads, head_dim);
        }
        apply_rope_inplace(&mut q[b * d..(b + 1) * d], n_heads, head_dim, pos, rope_theta);
        apply_rope_inplace(&mut k[b * kv_dim..(b + 1) * kv_dim], n_kv_heads, head_dim, pos, rope_theta);

        let k_row = &k[b * kv_dim..(b + 1) * kv_dim];
        let v_row = &v[b * kv_dim..(b + 1) * kv_dim];
        kv.write_kv(eff_idx, b, k_row, v_row);

        let valid_len = (pos + 1).min(kv.window);
        let q_b = &q[b * d..(b + 1) * d];
        let out_b = &mut attn_out[b * d..(b + 1) * d];
        out_b.fill(0.0);

        for h_idx in 0..n_heads {
            let kv_h = h_idx * n_kv_heads / n_heads;
            let q_head = &q_b[h_idx * head_dim..(h_idx + 1) * head_dim];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..valid_len {
                let slot = t % kv.window;
                let idx = kv.slot_index(eff_idx, b, slot);
                let ks = kv.k_s[idx];
                let k_base = idx * kv_dim + kv_h * head_dim;
                let mut dot = 0.0f32;
                for j in 0..head_dim {
                    dot += q_head[j] * (kv.k_q[k_base + j] as f32);
                }
                let s = dot * ks * inv_sqrt_hd;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..valid_len {
                let e = (scores[t] - max_s).exp();
                scores[t] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            let out_head = &mut out_b[h_idx * head_dim..(h_idx + 1) * head_dim];
            for t in 0..valid_len {
                let w = scores[t] * inv_sum;
                let slot = t % kv.window;
                let idx = kv.slot_index(eff_idx, b, slot);
                let vs = kv.v_s[idx] * w;
                let v_base = idx * kv_dim + kv_h * head_dim;
                for j in 0..head_dim {
                    out_head[j] += (kv.v_q[v_base + j] as f32) * vs;
                }
            }
        }
    }
}

pub struct VkRuntime<'a> {
    ctx: &'a VkCtx,
    shaders: ShaderLib<'a>,
    cmd: VkCmd<'a>,
    d: u32,
    f: u32,
    vocab: u32,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    max_ctx: usize,
    max_batch: u32,
    loops: usize,
    rope_theta: f32,
    rope_row_bytes: u64,
    // GPU-resident B=1 decode state
    gpu_pos: usize,
    k_cache: VkBuf<'a>,
    v_cache: VkBuf<'a>,
    k_scale: VkBuf<'a>,
    v_scale: VkBuf<'a>,
    rope_cos: VkBuf<'a>,
    rope_sin: VkBuf<'a>,
    // Optional host KV cache for B > 1 batched decode
    kv_host: Option<VkKvCache>,
    scores: Vec<f32>,
    attn_out_host: Vec<f32>,
    logits_host: Vec<f32>,
    last_gpu_us: f64,
    // Model weights on GPU
    embed_f32: VkBuf<'a>,
    embed_q8: VkQ8Weight<'a>,
    prelude: Vec<VkLayer<'a>>,
    core: Vec<VkLayer<'a>>,
    coda: Vec<VkLayer<'a>>,
    norm_loops: Vec<VkBuf<'a>>,
    loop_alphas: Vec<f32>,
    norm_final: VkBuf<'a>,
    // Preallocated device scratch buffers
    x: VkBuf<'a>,
    x_alt: VkBuf<'a>,
    x_orig: VkBuf<'a>,
    q: VkBuf<'a>,
    q_norm: VkBuf<'a>,
    k: VkBuf<'a>,
    k_norm: VkBuf<'a>,
    v: VkBuf<'a>,
    proj: VkBuf<'a>,
    gu: VkBuf<'a>,
    logits: VkBuf<'a>,
    xq: VkBuf<'a>,
    xs: VkBuf<'a>,
    xsum: VkBuf<'a>,
    dummy: VkBuf<'a>,
    tok_dev: VkBuf<'a>,
    // Host-visible coherent staging buffers (0 extra queue submits per token!)
    tok_in_host: VkBuf<'a>,
    tok_out_host: VkBuf<'a>,
    logits_host_buf: VkBuf<'a>,
}

impl<'a> VkRuntime<'a> {
    pub fn new(
        ctx: &'a VkCtx,
        vk_repo_root: &Path,
        model: &MeiModel<'_>,
        max_batch: usize,
        loops: usize,
    ) -> Result<Self, String> {
        let mut shaders = ShaderLib::load(ctx, vk_repo_root)?;
        for name in [
            "embed_gather",
            "rmsnorm",
            "rmsnorm_q",
            "quant_rows",
            "quant_rows_swiglu",
            "gemvq_t2_m1_rn4_l16",
            "gemvq_t2_m1_rn4_l16_res",
            "gemvq_q8_m1_l8",
            "gemm_t2_b64x64_t8",
            "gemm_q8_b64x64_t8",
            "rope",
            "attn_gqa_decode_q8",
            "axpy",
            "argmax",
        ] {
            let _ = shaders.get(name)?;
        }

        let cmd = ctx.cmd()?;
        let cfg = &model.config;
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let vocab = cfg.vocab_size;
        let n_heads = cfg.n_heads as usize;
        let n_kv_heads = cfg.n_kv_heads as usize;
        let head_dim = cfg.head_dim as usize;
        let kv_dim = n_kv_heads * head_dim;
        let max_ctx = cfg.context_window as usize;
        let eff_layers = model.effective_layers(loops);
        let rope_theta = cfg.rope_theta();
        let mb = max_batch as u32;

        // Upload tied Q8 embed (for LM head) and dequantized f32 embed (for GPU embed_gather)
        let wq_u8 = unsafe {
            std::slice::from_raw_parts(
                model.embed_q8.wq.as_ptr() as *const u8,
                model.embed_q8.wq.len(),
            )
        };
        let embed_q8 = VkQ8Weight {
            wq: ctx.alloc_slice(wq_u8, "embed_wq")?,
            wsc: ctx.alloc_slice(model.embed_q8.scales, "embed_wsc")?,
            n: vocab,
            kp: q8_kp(d as usize) as u32,
        };
        let embed_f32 = upload_embed_f32(ctx, &model.embed_q8)?;

        let mut prelude = Vec::with_capacity(model.prelude.len());
        for (i, l) in model.prelude.iter().enumerate() {
            prelude.push(upload_layer(ctx, l, &format!("pre{i}"))?);
        }
        let mut core = Vec::with_capacity(model.core.len());
        for (i, l) in model.core.iter().enumerate() {
            core.push(upload_layer(ctx, l, &format!("core{i}"))?);
        }
        let mut coda = Vec::with_capacity(model.coda.len());
        for (i, l) in model.coda.iter().enumerate() {
            coda.push(upload_layer(ctx, l, &format!("coda{i}"))?);
        }

        // Upload per-loop norms (supports UNTIED_LOOP_NORMS and legacy single norm_loop) & alphas
        let n_loop_entries = loops.max(1);
        let mut norm_loops = Vec::with_capacity(n_loop_entries);
        let mut loop_alphas = Vec::with_capacity(n_loop_entries);
        for lp in 0..n_loop_entries {
            norm_loops.push(ctx.alloc_slice(model.loop_norm(lp), &format!("norm_loop_{lp}"))?);
            loop_alphas.push(model.loop_alpha_val(lp));
        }

        let norm_final = ctx.alloc_slice(model.norm_final, "norm_final")?;

        // Precompute RoPE cos/sin table on GPU with 256-byte row alignment so per-pos offsets
        // satisfy every Vulkan device's minStorageBufferOffsetAlignment.
        let half = head_dim / 2;
        let row_floats = ((half * 4 + ROPE_ROW_ALIGN_BYTES - 1) / ROPE_ROW_ALIGN_BYTES)
            * (ROPE_ROW_ALIGN_BYTES / 4);
        let rope_row_bytes = (row_floats * 4) as u64;
        let mut cos_tab = vec![0.0f32; max_ctx * row_floats];
        let mut sin_tab = vec![0.0f32; max_ctx * row_floats];
        let hd_f = head_dim as f32;
        let freqs: Vec<f32> = (0..half)
            .map(|i| 1.0f32 / rope_theta.powf((2 * i) as f32 / hd_f))
            .collect();
        for pos in 0..max_ctx {
            let pos_f = pos as f32;
            let row = pos * row_floats;
            for i in 0..half {
                let (s, c) = (pos_f * freqs[i]).sin_cos();
                cos_tab[row + i] = c;
                sin_tab[row + i] = s;
            }
        }
        let rope_cos = ctx.alloc_slice(&cos_tab, "rope_cos")?;
        let rope_sin = ctx.alloc_slice(&sin_tab, "rope_sin")?;

        // GPU Q8 KV cache for B=1 GPU-resident decode
        let kv_elems = (eff_layers as u64) * (max_ctx as u64) * (kv_dim as u64);
        let kv_scales = (eff_layers as u64) * (max_ctx as u64) * (n_kv_heads as u64) * 2;
        let k_cache = ctx.alloc_zeros(kv_elems, "k_cache_q8")?;
        let v_cache = ctx.alloc_zeros(kv_elems, "v_cache_q8")?;
        let k_scale = ctx.alloc_zeros(kv_scales, "k_scale_f16")?;
        let v_scale = ctx.alloc_zeros(kv_scales, "v_scale_f16")?;

        let max_k = t2_kp((d as usize).max(f as usize)) as u64;
        let b64 = mb as u64;
        let x = ctx.alloc_zeros(b64 * d as u64 * 4, "x")?;
        let x_alt = ctx.alloc_zeros(b64 * d as u64 * 4, "x_alt")?;
        let x_orig = ctx.alloc_zeros(b64 * d as u64 * 4, "x_orig")?;
        let q = ctx.alloc_zeros(b64 * d as u64 * 4, "q")?;
        let q_norm = ctx.alloc_zeros(b64 * d as u64 * 4, "q_norm")?;
        let k = ctx.alloc_zeros(b64 * kv_dim as u64 * 4, "k")?;
        let k_norm = ctx.alloc_zeros(b64 * kv_dim as u64 * 4, "k_norm")?;
        let v = ctx.alloc_zeros(b64 * kv_dim as u64 * 4, "v")?;
        let proj = ctx.alloc_zeros(b64 * d as u64 * 4, "proj")?;
        let gu = ctx.alloc_zeros(b64 * (2 * f as u64) * 4, "gu")?;
        let logits = ctx.alloc_zeros(b64 * vocab as u64 * 4, "logits")?;
        let xq = ctx.alloc_zeros(b64 * max_k, "xq")?;
        let xs = ctx.alloc_zeros(b64 * 4, "xs")?;
        let xsum = ctx.alloc_zeros(b64 * (max_k / 128) * 4, "xsum")?;
        let dummy = ctx.alloc_zeros(64, "dummy")?;
        let tok_dev = ctx.alloc_zeros(4, "tok_dev")?;

        let tok_in_host = ctx.alloc(4096, true, "tok_in_host")?;
        let tok_out_host = ctx.alloc(4, true, "tok_out_host")?;
        let logits_host_buf = ctx.alloc(vocab as u64 * 4, true, "logits_host_buf")?;

        // Initialize x for synthetic batch benchmark compatibility
        let init_x = vec![0.125f32; (b64 * d as u64) as usize];
        x.write_slice(0, &init_x)?;

        let kv_host = if max_batch > 1 {
            Some(VkKvCache::new(eff_layers, max_batch, max_ctx, kv_dim))
        } else {
            None
        };
        let attn_out_host = if max_batch > 1 {
            vec![0.0f32; max_batch * d as usize]
        } else {
            Vec::new()
        };
        let scores = if max_batch > 1 {
            vec![0.0f32; max_ctx]
        } else {
            Vec::new()
        };

        Ok(Self {
            ctx,
            shaders,
            cmd,
            d,
            f,
            vocab,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim,
            max_ctx,
            max_batch: mb,
            loops,
            rope_theta,
            rope_row_bytes,
            gpu_pos: 0,
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            rope_cos,
            rope_sin,
            kv_host,
            scores,
            attn_out_host,
            logits_host: vec![0.0f32; vocab as usize],
            last_gpu_us: 0.0,
            embed_f32,
            embed_q8,
            prelude,
            core,
            coda,
            norm_loops,
            loop_alphas,
            norm_final,
            x,
            x_alt,
            x_orig,
            q,
            q_norm,
            k,
            k_norm,
            v,
            proj,
            gu,
            logits,
            xq,
            xs,
            xsum,
            dummy,
            tok_dev,
            tok_in_host,
            tok_out_host,
            logits_host_buf,
        })
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        self.ctx.peak_device_bytes()
    }

    pub fn last_gpu_us(&self) -> f64 {
        self.last_gpu_us
    }

    pub fn pos(&self) -> usize {
        self.gpu_pos
    }

    pub fn last_logits(&self) -> &[f32] {
        &self.logits_host
    }

    pub fn reset_kv(&mut self) {
        self.gpu_pos = 0;
        if let Some(kv) = &mut self.kv_host {
            kv.reset();
        }
    }

    fn record_embed_gather(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        embed_f32: &VkBuf<'a>,
        tok_buf: &VkBuf<'a>,
        x: &VkBuf<'a>,
        d: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("embed_gather")?;
        let push = EmbedGatherPush { h: d, ldemb: d };
        cmd.dispatch(pipe, &[embed_f32, tok_buf, x], None, Some(&push), ceil_div(d, 64), 1, 1)
    }

    fn record_rmsnorm(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        x: &VkBuf<'a>,
        g: &VkBuf<'a>,
        o: &VkBuf<'a>,
        dummy: &VkBuf<'a>,
        rows: u32,
        k: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("rmsnorm")?;
        let push = RmsNormPush {
            kq: k / 4,
            eps: 1e-5,
            kpq: k / 4,
            pad: 0,
        };
        cmd.dispatch(pipe, &[x, g, o, dummy, dummy, dummy], None, Some(&push), rows, 1, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rmsnorm_q(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        x: &VkBuf<'a>,
        g: &VkBuf<'a>,
        dummy: &VkBuf<'a>,
        xq: &VkBuf<'a>,
        xs: &VkBuf<'a>,
        xsum: &VkBuf<'a>,
        batch: u32,
        k: u32,
        kp: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("rmsnorm_q")?;
        let push = RmsNormPush {
            kq: k / 4,
            eps: 1e-5,
            kpq: kp / 4,
            pad: 0,
        };
        cmd.dispatch(pipe, &[x, g, dummy, xq, xs, xsum], None, Some(&push), batch, 1, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_quant_rows(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        a: &VkBuf<'a>,
        dummy: &VkBuf<'a>,
        xq: &VkBuf<'a>,
        xs: &VkBuf<'a>,
        xsum: &VkBuf<'a>,
        batch: u32,
        k: u32,
        kp: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("quant_rows")?;
        let push = QuantRowsPush {
            kp,
            kvalid: k,
            lda: k,
            up_off: 0,
        };
        cmd.dispatch(pipe, &[a, dummy, xq, xs, xsum], None, Some(&push), batch, 1, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_quant_rows_swiglu(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        gu: &VkBuf<'a>,
        dummy: &VkBuf<'a>,
        xq: &VkBuf<'a>,
        xs: &VkBuf<'a>,
        xsum: &VkBuf<'a>,
        batch: u32,
        f: u32,
        kp_f: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("quant_rows_swiglu")?;
        let push = QuantRowsPush {
            kp: kp_f,
            kvalid: f,
            lda: 2 * f,
            up_off: f,
        };
        cmd.dispatch(pipe, &[gu, dummy, xq, xs, xsum], None, Some(&push), batch, 1, 1)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gemv_t2_m1(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        w: &VkT2Weight<'a>,
        xq: &VkBuf<'a>,
        xs: &VkBuf<'a>,
        xsum: &VkBuf<'a>,
        y: &VkBuf<'a>,
        res: Option<&VkBuf<'a>>,
        dummy: &VkBuf<'a>,
    ) -> Result<(), String> {
        let pipe = if res.is_some() {
            shaders.get("gemvq_t2_m1_rn4_l16_res")?
        } else {
            shaders.get("gemvq_t2_m1_rn4_l16")?
        };
        let push = GemvQPush {
            n: w.n,
            m: 1,
            nb: w.kp / 128,
            ldy: w.n,
        };
        // RN=4, LPR=16 -> ROWS_PER_WG = (64/16)*4 = 16
        cmd.dispatch(
            pipe,
            &[&w.wt, &w.wsc, xq, xs, xsum, y, res.unwrap_or(dummy)],
            None,
            Some(&push),
            ceil_div(w.n, 16),
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gemv_q8_m1(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        w: &VkQ8Weight<'a>,
        xq: &VkBuf<'a>,
        xs: &VkBuf<'a>,
        y: &VkBuf<'a>,
        dummy: &VkBuf<'a>,
    ) -> Result<(), String> {
        let pipe = shaders.get("gemvq_q8_m1_l8")?;
        let push = GemvQPush {
            n: w.n,
            m: 1,
            nb: w.kp / 32,
            ldy: w.n,
        };
        // LPR=8 -> ROWS = 64/8 = 8
        cmd.dispatch(
            pipe,
            &[&w.wq, &w.wsc, xq, xs, dummy, y, dummy],
            None,
            Some(&push),
            ceil_div(w.n, 8),
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_rope_m1(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        buf: &VkBuf<'a>,
        rope_cos: &VkBuf<'a>,
        rope_sin: &VkBuf<'a>,
        pos_off: u64,
        n_heads: u32,
        head_dim: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("rope")?;
        let pairs = n_heads * (head_dim / 2);
        let push = RopePush {
            ld: n_heads * head_dim,
            hd: head_dim,
            t: 1,
            pairs,
        };
        cmd.dispatch(
            pipe,
            &[buf, rope_cos, rope_sin],
            Some(&[0, pos_off, pos_off]),
            Some(&push),
            ceil_div(pairs, 64),
            1,
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_attn_gqa_decode_q8(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        q: &VkBuf<'a>,
        k: &VkBuf<'a>,
        v: &VkBuf<'a>,
        k_cache: &VkBuf<'a>,
        v_cache: &VkBuf<'a>,
        k_scale: &VkBuf<'a>,
        v_scale: &VkBuf<'a>,
        out: &VkBuf<'a>,
        pos: u32,
        max_ctx: u32,
        n_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        eff_idx: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("attn_gqa_decode_q8")?;
        let push = AttnGqaDecodeQ8Push {
            pos,
            max_ctx,
            n_heads,
            n_kv_heads,
            head_dim,
            layer_idx: eff_idx,
            scale: 1.0 / (head_dim as f32).sqrt(),
        };
        cmd.dispatch(
            pipe,
            &[q, k, v, k_cache, v_cache, k_scale, v_scale, out],
            None,
            Some(&push),
            n_heads,
            1,
            1,
        )
    }

    fn record_argmax(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        logits: &VkBuf<'a>,
        tok_out: &VkBuf<'a>,
        vocab: u32,
    ) -> Result<(), String> {
        let pipe = shaders.get("argmax")?;
        let push = ArgmaxPush { v: vocab };
        cmd.dispatch(pipe, &[logits, tok_out], None, Some(&push), 1, 1, 1)
    }

    /// Records one complete transformer block for `B = 1` into `self.cmd` (zero PCIe syncs).
    /// Reads residual from `self.x`, writes updated residual back to `self.x` via ping-pong `self.x_alt`.
    fn record_layer_m1(
        &mut self,
        layer_group: usize,
        layer_idx: usize,
        eff_idx: usize,
        pos: usize,
    ) -> Result<(), String> {
        let d = self.d;
        let f = self.f;
        let kp_d = t2_kp(d as usize) as u32;
        let kp_f = t2_kp(f as usize) as u32;
        let n_heads = self.n_heads as u32;
        let n_kv_heads = self.n_kv_heads as u32;
        let head_dim = self.head_dim as u32;
        let pos_off = (pos as u64) * self.rope_row_bytes;

        let l = match layer_group {
            0 => &self.prelude[layer_idx],
            1 => &self.core[layer_idx],
            _ => &self.coda[layer_idx],
        };

        // 1. Attn RMSNorm + int8 quant -> Q, K, V projections (all 3 concurrently!)
        Self::record_rmsnorm_q(
            &self.cmd, &mut self.shaders, &self.x, &l.norm_attn, &self.dummy,
            &self.xq, &self.xs, &self.xsum, 1, d, kp_d,
        )?;
        self.cmd.barrier()?;
        Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wq, &self.xq, &self.xs, &self.xsum, &self.q, None, &self.dummy)?;
        Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wk, &self.xq, &self.xs, &self.xsum, &self.k, None, &self.dummy)?;
        Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wv, &self.xq, &self.xs, &self.xsum, &self.v, None, &self.dummy)?;
        self.cmd.barrier()?;

        // 2. Optional QK-Norm + RoPE + GPU Q8 GQA Attention (strictly disjoint input/output buffers)
        let (q_for_attn, k_for_attn, attn_out_buf) = if let (Some(nq), Some(nk)) = (&l.norm_q, &l.norm_k) {
            Self::record_rmsnorm(&self.cmd, &mut self.shaders, &self.q, nq, &self.q_norm, &self.dummy, n_heads, head_dim)?;
            Self::record_rmsnorm(&self.cmd, &mut self.shaders, &self.k, nk, &self.k_norm, &self.dummy, n_kv_heads, head_dim)?;
            self.cmd.barrier()?;
            (&self.q_norm, &self.k_norm, &self.q)
        } else {
            (&self.q, &self.k, &self.q_norm)
        };

        Self::record_rope_m1(&self.cmd, &mut self.shaders, q_for_attn, &self.rope_cos, &self.rope_sin, pos_off, n_heads, head_dim)?;
        Self::record_rope_m1(&self.cmd, &mut self.shaders, k_for_attn, &self.rope_cos, &self.rope_sin, pos_off, n_kv_heads, head_dim)?;
        self.cmd.barrier()?;

        Self::record_attn_gqa_decode_q8(
            &self.cmd,
            &mut self.shaders,
            q_for_attn,
            k_for_attn,
            &self.v,
            &self.k_cache,
            &self.v_cache,
            &self.k_scale,
            &self.v_scale,
            attn_out_buf,
            pos as u32,
            self.max_ctx as u32,
            n_heads,
            n_kv_heads,
            head_dim,
            eff_idx as u32,
        )?;
        self.cmd.barrier()?;

        // 3. Quantize attn_out -> Wo + fused residual add (`x_alt = x + Wo(attn_out)`)
        Self::record_quant_rows(&self.cmd, &mut self.shaders, attn_out_buf, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, d, kp_d)?;
        self.cmd.barrier()?;
        Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wo, &self.xq, &self.xs, &self.xsum, &self.x_alt, Some(&self.x), &self.dummy)?;
        self.cmd.barrier()?;

        // 4. FFN RMSNorm + stacked [Gate; Up] -> SwiGLU quant -> Wd + fused residual (`x = x_alt + Wd(swiglu)`)
        Self::record_rmsnorm_q(&self.cmd, &mut self.shaders, &self.x_alt, &l.norm_ffn, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, d, kp_d)?;
        self.cmd.barrier()?;
        Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wgu, &self.xq, &self.xs, &self.xsum, &self.gu, None, &self.dummy)?;
        self.cmd.barrier()?;

        Self::record_quant_rows_swiglu(&self.cmd, &mut self.shaders, &self.gu, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, f, kp_f)?;
        self.cmd.barrier()?;
        Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wd, &self.xq, &self.xs, &self.xsum, &self.x, Some(&self.x_alt), &self.dummy)?;
        self.cmd.barrier()?;
        Ok(())
    }

    /// Records the complete forward pass for 1 token at `pos` into `self.cmd` (already begun).
    fn record_token_m1(
        &mut self,
        pos: usize,
        tok_buf_from_host: bool,
        run_lm_head: bool,
        copy_logits_to_host: bool,
    ) -> Result<(), String> {
        let d = self.d;
        let kp_d = t2_kp(d as usize) as u32;
        let n_pre = self.prelude.len();
        let n_core = self.core.len();
        let n_coda = self.coda.len();

        // Embedding lookup into self.x
        let tok_src = if tok_buf_from_host { &self.tok_in_host } else { &self.tok_dev };
        Self::record_embed_gather(&self.cmd, &mut self.shaders, &self.embed_f32, tok_src, &self.x, d)?;
        self.cmd.barrier()?;

        let mut eff_idx = 0usize;
        for i in 0..n_pre {
            self.record_layer_m1(0, i, eff_idx, pos)?;
            eff_idx += 1;
        }

        // Snapshot prelude output into x_orig entirely on GPU
        self.cmd.transfer_barrier(false)?;
        self.cmd.copy_buf(&self.x, 0, &self.x_orig, 0, (d as u64) * 4)?;
        self.cmd.transfer_barrier(true)?;

        for lp in 0..self.loops {
            if lp > 0 {
                // Loop norm (supports UNTIED_LOOP_NORMS) + scaled residual injection (supports LEARNED_LOOP_ALPHA)
                let alpha = self.loop_alphas[lp];
                Self::record_rmsnorm(
                    &self.cmd,
                    &mut self.shaders,
                    &self.x,
                    &self.norm_loops[lp],
                    &self.x_alt,
                    &self.dummy,
                    1,
                    d,
                )?;
                self.cmd.barrier()?;
                ops::record_axpy(&self.cmd, &mut self.shaders, &self.x_orig, &self.x_alt, d, alpha)?;
                self.cmd.transfer_barrier(false)?;
                self.cmd.copy_buf(&self.x_alt, 0, &self.x, 0, (d as u64) * 4)?;
                self.cmd.transfer_barrier(true)?;
            }
            for i in 0..n_core {
                self.record_layer_m1(1, i, eff_idx, pos)?;
                eff_idx += 1;
            }
        }

        for i in 0..n_coda {
            self.record_layer_m1(2, i, eff_idx, pos)?;
            eff_idx += 1;
        }

        if run_lm_head {
            let kp_q8 = q8_kp(d as usize) as u32;
            debug_assert!(kp_d >= kp_q8);
            Self::record_rmsnorm_q(
                &self.cmd,
                &mut self.shaders,
                &self.x,
                &self.norm_final,
                &self.dummy,
                &self.xq,
                &self.xs,
                &self.xsum,
                1,
                d,
                kp_d,
            )?;
            self.cmd.barrier()?;
            Self::record_gemv_q8_m1(
                &self.cmd,
                &mut self.shaders,
                &self.embed_q8,
                &self.xq,
                &self.xs,
                &self.logits,
                &self.dummy,
            )?;
            self.cmd.barrier()?;
            Self::record_argmax(&self.cmd, &mut self.shaders, &self.logits, &self.tok_dev, self.vocab)?;
            if copy_logits_to_host {
                self.cmd.copy_to_host(&self.logits, 0, &self.logits_host_buf, 0, (self.vocab as u64) * 4)?;
            }
            self.cmd.copy_to_host(&self.tok_dev, 0, &self.tok_out_host, 0, 4)?;
        }
        Ok(())
    }

    /// Runs one single-stream (`B = 1`) GPU-resident decode step in **1 `VkCmd` submit**.
    /// Populates `self.last_logits()` and returns the argmax next token.
    pub fn decode_step_single(&mut self, token: u32, read_logits: bool) -> Result<u32, String> {
        if self.gpu_pos >= self.max_ctx {
            return Err(format!(
                "VkRuntime GPU Q8 KV cache reached context_window={} (circular wraparound requires ring-buffer attn shader in little-vk)",
                self.max_ctx
            ));
        }
        let pos = self.gpu_pos;
        let tok_i32 = [(token % self.vocab) as i32];
        self.tok_in_host.write_slice(0, &tok_i32)?;

        self.cmd.begin(false)?;
        self.record_token_m1(pos, true, true, read_logits)?;
        self.cmd.end()?;
        self.cmd.submit(true)?;
        self.last_gpu_us = self.cmd.gpu_us();
        self.gpu_pos += 1;

        if read_logits {
            self.logits_host = self.logits_host_buf.read_vec(0, self.vocab as usize)?;
        }
        let out_tok: Vec<i32> = self.tok_out_host.read_vec(0, 1)?;
        Ok(out_tok[0] as u32)
    }

    /// Runs `decode_step` matching `CpuRuntime::decode_step` semantics for `B = 1`.
    pub fn decode_step(&mut self, tokens: &[u32], out_tokens: &mut [u32]) -> Result<(), String> {
        assert_eq!(tokens.len(), out_tokens.len());
        if tokens.len() == 1 {
            out_tokens[0] = self.decode_step_single(tokens[0], true)?;
            return Ok(());
        }
        Err("VkRuntime::decode_step currently supports B=1 (use run_decode_steps for batched B>1 benchmarks)".into())
    }

    /// Runs GPU-resident prompt prefill in chunked single-`VkCmd` submits (skipping LM head on non-final prompt tokens).
    /// Populates `self.last_logits()` and returns the argmax next token.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<u32, String> {
        if prompt.is_empty() {
            return Ok(0);
        }
        if prompt.len() == 1 {
            return self.decode_step_single(prompt[0], true);
        }
        if self.gpu_pos + prompt.len() > self.max_ctx {
            return Err(format!(
                "VkRuntime prefill ({} + {}) exceeds context_window={}",
                self.gpu_pos,
                prompt.len(),
                self.max_ctx
            ));
        }

        const CHUNK: usize = 8;
        let mut offset = 0usize;
        while offset < prompt.len() {
            let take = (prompt.len() - offset).min(CHUNK);
            let is_last_chunk = offset + take == prompt.len();
            let toks_i32: Vec<i32> = prompt[offset..offset + take]
                .iter()
                .map(|&t| (t % self.vocab) as i32)
                .collect();
            self.tok_in_host.write_slice(0, &toks_i32)?;

            self.cmd.begin(false)?;
            for i in 0..take {
                let pos = self.gpu_pos + i;
                let is_final_tok = is_last_chunk && i + 1 == take;
                self.cmd.transfer_barrier(false)?;
                self.cmd.copy_buf(&self.tok_in_host, (i * 4) as u64, &self.tok_dev, 0, 4)?;
                self.cmd.transfer_barrier(true)?;
                self.record_token_m1(pos, false, is_final_tok, is_final_tok)?;
            }
            self.cmd.end()?;
            self.cmd.submit(true)?;
            self.last_gpu_us = self.cmd.gpu_us();
            self.gpu_pos += take;
            offset += take;
        }

        self.logits_host = self.logits_host_buf.read_vec(0, self.vocab as usize)?;
        let out_tok: Vec<i32> = self.tok_out_host.read_vec(0, 1)?;
        Ok(out_tok[0] as u32)
    }

    /// Profiles one `B = 1` decode token at current `pos` by timing each dispatch stage via Vulkan GPU timestamps,
    /// plus the fused 1-submit wall & GPU time.
    pub fn profile_decode_step(&mut self, token: u32) -> Result<VkDecodeProfile, String> {
        let mut p = VkDecodeProfile {
            submits_per_token: 1,
            ..Default::default()
        };

        // 1. Measure fused 1-submit wall & GPU time
        let saved_pos = self.gpu_pos;
        let t0 = Instant::now();
        let _ = self.decode_step_single(token, false)?;
        p.total_wall_us = t0.elapsed().as_secs_f64() * 1e6;
        p.total_gpu_us = self.last_gpu_us;

        // 2. Measure per-stage GPU timestamp breakdown on one layer + loop inject + LM head at `saved_pos`
        let pos = saved_pos.min(self.max_ctx - 1);
        let pos_off = (pos as u64) * self.rope_row_bytes;
        let d = self.d;
        let f = self.f;
        let kp_d = t2_kp(d as usize) as u32;
        let kp_f = t2_kp(f as usize) as u32;
        let n_heads = self.n_heads as u32;
        let n_kv_heads = self.n_kv_heads as u32;
        let head_dim = self.head_dim as u32;
        let eff_layers = self.prelude.len() + self.core.len() * self.loops + self.coda.len();
        let n_loop_injects = self.loops.saturating_sub(1);
        let has_qk = self.prelude.first().or_else(|| self.core.first()).and_then(|l| l.norm_q.as_ref()).is_some();

        // Dispatches per token:
        // 1 embed + eff_layers * (rmsnorm_q + 3 qkv + [2 qk_norm] + 2 rope + 1 attn + 1 quant + 1 wo + 1 rmsnorm_q + 1 wgu + 1 swiglu_q + 1 wd) + loop_injects * 2 + 3 lm_head
        let per_layer_disp = 13 + if has_qk { 2 } else { 0 };
        p.dispatches_per_token = 1 + eff_layers * per_layer_disp + n_loop_injects * 2 + 3;

        macro_rules! time_gpu {
            ($body:block) => {{
                self.cmd.begin(false)?;
                $body
                self.cmd.end()?;
                self.cmd.submit(true)?;
                self.cmd.gpu_us()
            }};
        }

        p.embed_us = time_gpu!({
            Self::record_embed_gather(&self.cmd, &mut self.shaders, &self.embed_f32, &self.tok_in_host, &self.x, d)?;
        });

        let (lg, li) = if !self.core.is_empty() { (1, 0) } else { (0, 0) };
        let scale_layers = eff_layers as f64;

        p.rmsnorm_q_us = scale_layers * time_gpu!({
            let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
            Self::record_rmsnorm_q(&self.cmd, &mut self.shaders, &self.x, &l.norm_attn, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, d, kp_d)?;
        });

        p.qkv_gemv_us = scale_layers * time_gpu!({
            let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
            Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wq, &self.xq, &self.xs, &self.xsum, &self.q, None, &self.dummy)?;
            Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wk, &self.xq, &self.xs, &self.xsum, &self.k, None, &self.dummy)?;
            Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wv, &self.xq, &self.xs, &self.xsum, &self.v, None, &self.dummy)?;
        });

        if has_qk {
            p.qk_norm_us = scale_layers * time_gpu!({
                let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
                Self::record_rmsnorm(&self.cmd, &mut self.shaders, &self.q, l.norm_q.as_ref().unwrap(), &self.q_norm, &self.dummy, n_heads, head_dim)?;
                Self::record_rmsnorm(&self.cmd, &mut self.shaders, &self.k, l.norm_k.as_ref().unwrap(), &self.k_norm, &self.dummy, n_kv_heads, head_dim)?;
            });
        }

        p.rope_us = scale_layers * time_gpu!({
            Self::record_rope_m1(&self.cmd, &mut self.shaders, &self.q_norm, &self.rope_cos, &self.rope_sin, pos_off, n_heads, head_dim)?;
            Self::record_rope_m1(&self.cmd, &mut self.shaders, &self.k_norm, &self.rope_cos, &self.rope_sin, pos_off, n_kv_heads, head_dim)?;
        });

        p.attn_q8_us = scale_layers * time_gpu!({
            Self::record_attn_gqa_decode_q8(
                &self.cmd, &mut self.shaders, &self.q_norm, &self.k_norm, &self.v,
                &self.k_cache, &self.v_cache, &self.k_scale, &self.v_scale, &self.q,
                pos as u32, self.max_ctx as u32, n_heads, n_kv_heads, head_dim, 0,
            )?;
        });

        p.quant_attn_us = scale_layers * time_gpu!({
            Self::record_quant_rows(&self.cmd, &mut self.shaders, &self.q, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, d, kp_d)?;
        });

        p.wo_res_us = scale_layers * time_gpu!({
            let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
            Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wo, &self.xq, &self.xs, &self.xsum, &self.x_alt, Some(&self.x), &self.dummy)?;
        });

        p.ffn_norm_q_us = scale_layers * time_gpu!({
            let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
            Self::record_rmsnorm_q(&self.cmd, &mut self.shaders, &self.x_alt, &l.norm_ffn, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, d, kp_d)?;
        });

        p.ffn_gu_gemv_us = scale_layers * time_gpu!({
            let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
            Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wgu, &self.xq, &self.xs, &self.xsum, &self.gu, None, &self.dummy)?;
        });

        p.swiglu_quant_us = scale_layers * time_gpu!({
            Self::record_quant_rows_swiglu(&self.cmd, &mut self.shaders, &self.gu, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, f, kp_f)?;
        });

        p.ffn_wd_res_us = scale_layers * time_gpu!({
            let l = if lg == 1 { &self.core[li] } else { &self.prelude[li] };
            Self::record_gemv_t2_m1(&self.cmd, &mut self.shaders, &l.wd, &self.xq, &self.xs, &self.xsum, &self.x, Some(&self.x_alt), &self.dummy)?;
        });

        if n_loop_injects > 0 {
            p.loop_inject_us = (n_loop_injects as f64) * time_gpu!({
                Self::record_rmsnorm(&self.cmd, &mut self.shaders, &self.x, &self.norm_loops[1], &self.x_alt, &self.dummy, 1, d)?;
                self.cmd.barrier()?;
                ops::record_axpy(&self.cmd, &mut self.shaders, &self.x_orig, &self.x_alt, d, self.loop_alphas[1])?;
            });
        }

        p.lm_head_us = time_gpu!({
            Self::record_rmsnorm_q(&self.cmd, &mut self.shaders, &self.x, &self.norm_final, &self.dummy, &self.xq, &self.xs, &self.xsum, 1, d, kp_d)?;
            self.cmd.barrier()?;
            Self::record_gemv_q8_m1(&self.cmd, &mut self.shaders, &self.embed_q8, &self.xq, &self.xs, &self.logits, &self.dummy)?;
            self.cmd.barrier()?;
            Self::record_argmax(&self.cmd, &mut self.shaders, &self.logits, &self.tok_dev, self.vocab)?;
        });

        Ok(p)
    }

    fn run_layer_with_attn_batched(
        &mut self,
        layer_group: usize,
        layer_idx: usize,
        eff_idx: usize,
        batch: u32,
    ) -> Result<(), String> {
        let d = self.d;
        let f = self.f;
        let kp_d = t2_kp(d as usize) as u32;
        let kp_f = t2_kp(f as usize) as u32;
        let b_usize = batch as usize;

        let l = match layer_group {
            0 => &self.prelude[layer_idx],
            1 => &self.core[layer_idx],
            _ => &self.coda[layer_idx],
        };

        // Phase A (GPU): Attn RMSNorm + Q, K, V projections
        self.cmd.begin(false)?;
        Self::record_rmsnorm_q(
            &self.cmd, &mut self.shaders, &self.x, &l.norm_attn, &self.dummy,
            &self.xq, &self.xs, &self.xsum, batch, d, kp_d,
        )?;
        self.cmd.barrier()?;
        ops::record_gemm_t2(&self.cmd, &mut self.shaders, &l.wq.wt, &l.wq.wsc, &self.xq, &self.xs, &self.q, &self.dummy, &self.xsum, batch, l.wq.n, l.wq.kp)?;
        ops::record_gemm_t2(&self.cmd, &mut self.shaders, &l.wk.wt, &l.wk.wsc, &self.xq, &self.xs, &self.k, &self.dummy, &self.xsum, batch, l.wk.n, l.wk.kp)?;
        ops::record_gemm_t2(&self.cmd, &mut self.shaders, &l.wv.wt, &l.wv.wsc, &self.xq, &self.xs, &self.v, &self.dummy, &self.xsum, batch, l.wv.n, l.wv.kp)?;
        self.cmd.end()?;
        self.cmd.submit(true)?;

        // Phase B (Host): Optional QK-Norm + Half-split RoPE (rope_theta) + per-effective-layer KV cache + causal GQA attention
        let mut q_host: Vec<f32> = self.q.read_vec(0, b_usize * d as usize)?;
        let mut k_host: Vec<f32> = self.k.read_vec(0, b_usize * self.kv_dim)?;
        let v_host: Vec<f32> = self.v.read_vec(0, b_usize * self.kv_dim)?;
        let (nq_opt, nk_opt) = {
            let l = match layer_group {
                0 => &self.prelude[layer_idx],
                1 => &self.core[layer_idx],
                _ => &self.coda[layer_idx],
            };
            (l.norm_q_host.as_deref(), l.norm_k_host.as_deref())
        };
        let kv = self.kv_host.as_mut().ok_or("host KV cache not initialized for B > 1")?;
        causal_gqa_attention(
            kv,
            &mut self.scores,
            &mut q_host,
            &mut k_host,
            &v_host,
            &mut self.attn_out_host[..b_usize * d as usize],
            eff_idx,
            b_usize,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.rope_theta,
            nq_opt,
            nk_opt,
        );
        self.q.write_slice(0, &self.attn_out_host[..b_usize * d as usize])?;

        // Phase C (GPU): Quantize attn_out -> Wo -> residual -> FFN -> residual
        let l = match layer_group {
            0 => &self.prelude[layer_idx],
            1 => &self.core[layer_idx],
            _ => &self.coda[layer_idx],
        };
        self.cmd.begin(false)?;
        Self::record_quant_rows(&self.cmd, &mut self.shaders, &self.q, &self.dummy, &self.xq, &self.xs, &self.xsum, batch, d, kp_d)?;
        self.cmd.barrier()?;
        ops::record_gemm_t2(&self.cmd, &mut self.shaders, &l.wo.wt, &l.wo.wsc, &self.xq, &self.xs, &self.proj, &self.dummy, &self.xsum, batch, l.wo.n, l.wo.kp)?;
        self.cmd.barrier()?;
        ops::record_axpy(&self.cmd, &mut self.shaders, &self.proj, &self.x, batch * d, 1.0)?;
        self.cmd.barrier()?;

        Self::record_rmsnorm_q(&self.cmd, &mut self.shaders, &self.x, &l.norm_ffn, &self.dummy, &self.xq, &self.xs, &self.xsum, batch, d, kp_d)?;
        self.cmd.barrier()?;
        ops::record_gemm_t2(&self.cmd, &mut self.shaders, &l.wgu.wt, &l.wgu.wsc, &self.xq, &self.xs, &self.gu, &self.dummy, &self.xsum, batch, l.wgu.n, l.wgu.kp)?;
        self.cmd.barrier()?;

        Self::record_quant_rows_swiglu(&self.cmd, &mut self.shaders, &self.gu, &self.dummy, &self.xq, &self.xs, &self.xsum, batch, f, kp_f)?;
        self.cmd.barrier()?;
        ops::record_gemm_t2(&self.cmd, &mut self.shaders, &l.wd.wt, &l.wd.wsc, &self.xq, &self.xs, &self.proj, &self.dummy, &self.xsum, batch, l.wd.n, l.wd.kp)?;
        self.cmd.barrier()?;
        ops::record_axpy(&self.cmd, &mut self.shaders, &self.proj, &self.x, batch * d, 1.0)?;
        self.cmd.end()?;
        self.cmd.submit(true)?;
        Ok(())
    }

    /// Executes `steps` full looped decode steps.
    /// - For `batch == 1`: uses the 1-submit-per-token GPU-resident path (`gemvq_t2_m1_rn4_l16` + `attn_gqa_decode_q8`).
    /// - For `batch > 1`: uses the tiled GEMM batched path with full `640M` parity.
    pub fn run_decode_steps(&mut self, batch: usize, steps: usize) -> Result<f64, String> {
        let b = batch as u32;
        assert!(b <= self.max_batch);

        if batch == 1 {
            let t0 = Instant::now();
            let mut cur_tok = 1u32;
            for _ in 0..steps {
                cur_tok = self.decode_step_single(cur_tok, false)?;
            }
            let dt = t0.elapsed().as_secs_f64();
            return Ok(steps as f64 / dt);
        }

        let kp_d = t2_kp(self.d as usize) as u32;
        let n_pre = self.prelude.len();
        let n_core = self.core.len();
        let n_coda = self.coda.len();

        let t0 = Instant::now();
        for _ in 0..steps {
            let mut eff_idx = 0usize;
            for i in 0..n_pre {
                self.run_layer_with_attn_batched(0, i, eff_idx, b)?;
                eff_idx += 1;
            }

            // Snapshot prelude output as loop anchor x_orig on GPU
            self.cmd.begin(false)?;
            self.cmd.transfer_barrier(false)?;
            self.cmd.copy_buf(&self.x, 0, &self.x_orig, 0, (b as u64) * (self.d as u64) * 4)?;
            self.cmd.transfer_barrier(true)?;
            self.cmd.end()?;
            self.cmd.submit(true)?;

            for lp in 0..self.loops {
                if lp > 0 {
                    let alpha = self.loop_alphas[lp];
                    self.cmd.begin(false)?;
                    Self::record_rmsnorm(
                        &self.cmd,
                        &mut self.shaders,
                        &self.x,
                        &self.norm_loops[lp],
                        &self.x_alt,
                        &self.dummy,
                        b,
                        self.d,
                    )?;
                    self.cmd.barrier()?;
                    ops::record_axpy(&self.cmd, &mut self.shaders, &self.x_orig, &self.x_alt, b * self.d, alpha)?;
                    self.cmd.transfer_barrier(false)?;
                    self.cmd.copy_buf(&self.x_alt, 0, &self.x, 0, (b as u64) * (self.d as u64) * 4)?;
                    self.cmd.transfer_barrier(true)?;
                    self.cmd.end()?;
                    self.cmd.submit(true)?;
                }
                for i in 0..n_core {
                    self.run_layer_with_attn_batched(1, i, eff_idx, b)?;
                    eff_idx += 1;
                }
            }

            for i in 0..n_coda {
                self.run_layer_with_attn_batched(2, i, eff_idx, b)?;
                eff_idx += 1;
            }

            // Final RMSNorm + tied Q8 LM head
            self.cmd.begin(false)?;
            Self::record_rmsnorm_q(
                &self.cmd,
                &mut self.shaders,
                &self.x,
                &self.norm_final,
                &self.dummy,
                &self.xq,
                &self.xs,
                &self.xsum,
                b,
                self.d,
                kp_d,
            )?;
            self.cmd.barrier()?;
            ops::record_gemm_q8(
                &self.cmd,
                &mut self.shaders,
                &self.embed_q8.wq,
                &self.embed_q8.wsc,
                &self.xq,
                &self.xs,
                &self.logits,
                &self.dummy,
                b,
                self.embed_q8.n,
                self.embed_q8.kp,
            )?;
            self.cmd.end()?;
            self.cmd.submit(true)?;
            if let Some(kv) = &mut self.kv_host {
                kv.advance(batch);
            }
        }
        let dt = t0.elapsed().as_secs_f64();
        let total_tokens = (batch * steps) as f64;
        Ok(total_tokens / dt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rope_half_split_identity_at_pos_zero_and_rotates_at_pos_one() {
        let mut v = vec![1.0f32, 2.0, 3.0, 4.0];
        apply_rope_inplace(&mut v, 1, 4, 0, 10000.0);
        assert!((v[0] - 1.0).abs() < 1e-6);
        assert!((v[2] - 3.0).abs() < 1e-6);

        let mut v1 = vec![1.0f32, 0.0, 0.0, 0.0];
        apply_rope_inplace(&mut v1, 1, 4, 1, 50000.0);
        assert!((v1[0] - 1.0f32.cos()).abs() < 1e-5);
        assert!((v1[2] - 1.0f32.sin()).abs() < 1e-5);
    }

    #[test]
    fn causal_gqa_attention_attends_over_kv_cache() {
        let n_heads = 2;
        let n_kv_heads = 1;
        let head_dim = 4;
        let d = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        let mut kv = VkKvCache::new(1, 1, 8, kv_dim);
        let mut scores = vec![0.0f32; 8];
        let mut attn_out = vec![0.0f32; d];

        let mut q0 = vec![0.0f32; d];
        let mut k0 = vec![1.0f32, 0.0, 0.0, 0.0];
        let v0 = vec![1.0f32, 2.0, 3.0, 4.0];
        causal_gqa_attention(
            &mut kv,
            &mut scores,
            &mut q0,
            &mut k0,
            &v0,
            &mut attn_out,
            0,
            1,
            n_heads,
            n_kv_heads,
            head_dim,
            10000.0,
            None,
            None,
        );
        kv.advance(1);
        for h in 0..n_heads {
            for j in 0..head_dim {
                assert!((attn_out[h * head_dim + j] - v0[j]).abs() < 0.05);
            }
        }
    }
}
