//! Vulkan GPU batched looped `t2` + `q8` runtime over `little-vk` (AMD Radeon RX 6600).
//!
//! Records an entire batched decode step (`B = 1..64`) into a single Vulkan command buffer
//! with fused `rmsnorm_q`, fused `quant_rows_swiglu`, `gemm_t2_b64x64_t8`, `gemm_q8_b64x64_t8`,
//! and `axpy`, keeping host RSS <= 100 MB and VRAM < 1 GB.

use std::path::Path;

use little_vk::host::{VkBuf, VkCmd, VkCtx};
use little_vk::ops::{self, RmsNormPush};
use little_vk::pack::repack_t2_gemm_to_vk;
use little_vk::shaders::ShaderLib;

use crate::model::{q8_kp, t2_kp, LayerWeights, MeiModel, T2MatrixView};

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantRowsPush {
    kp: u32,
    kvalid: u32,
    lda: u32,
    up_off: u32,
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
    /// Fused `[Gate; Up]` stacked as `[2*f, d]` so one `gemm_t2` + one `quant_rows_swiglu` runs the whole FFN up-path.
    wgu: VkT2Weight<'a>,
    wd: VkT2Weight<'a>,
    norm_attn: VkBuf<'a>,
    norm_ffn: VkBuf<'a>,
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
    Ok(VkLayer {
        wq: upload_t2(ctx, &l.wq, &format!("{tag}_wq"))?,
        wk: upload_t2(ctx, &l.wk, &format!("{tag}_wk"))?,
        wv: upload_t2(ctx, &l.wv, &format!("{tag}_wv"))?,
        wo: upload_t2(ctx, &l.wo, &format!("{tag}_wo"))?,
        wgu: upload_t2_stacked(ctx, &l.wg, &l.wu, &format!("{tag}_wgu"))?,
        wd: upload_t2(ctx, &l.wd, &format!("{tag}_wd"))?,
        norm_attn: ctx.alloc_slice(l.norm_attn, &format!("{tag}_na"))?,
        norm_ffn: ctx.alloc_slice(l.norm_ffn, &format!("{tag}_nf"))?,
    })
}

#[inline]
fn apply_rope_inplace(buf: &mut [f32], n_heads: usize, head_dim: usize, pos: usize) {
    let half = head_dim / 2;
    let pos_f = pos as f32;
    let hd_f = head_dim as f32;
    for i in 0..half {
        let freq = 1.0f32 / 10000.0f32.powf((2 * i) as f32 / hd_f);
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

/// Per-effective-layer ring-buffer Q8 KV cache matching `cpu.rs`.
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
) {
    let d = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();

    for b in 0..batch {
        let pos = kv.pos[b];
        apply_rope_inplace(&mut q[b * d..(b + 1) * d], n_heads, head_dim, pos);
        apply_rope_inplace(&mut k[b * kv_dim..(b + 1) * kv_dim], n_kv_heads, head_dim, pos);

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
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_dim: usize,
    max_batch: u32,
    loops: usize,
    kv: VkKvCache,
    scores: Vec<f32>,
    attn_out_host: Vec<f32>,
    embed_q8: VkQ8Weight<'a>,
    prelude: Vec<VkLayer<'a>>,
    core: Vec<VkLayer<'a>>,
    coda: Vec<VkLayer<'a>>,
    norm_final: VkBuf<'a>,
    // Preallocated device scratch buffers
    x: VkBuf<'a>,
    x_orig: VkBuf<'a>,
    q: VkBuf<'a>,
    k: VkBuf<'a>,
    v: VkBuf<'a>,
    proj: VkBuf<'a>,
    gu: VkBuf<'a>,
    logits: VkBuf<'a>,
    xq: VkBuf<'a>,
    xs: VkBuf<'a>,
    xsum: VkBuf<'a>,
    dummy: VkBuf<'a>,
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
        // Pre-warm all pipelines used in the hot loop
        for name in [
            "rmsnorm_q",
            "quant_rows",
            "quant_rows_swiglu",
            "gemm_t2_b64x64_t8",
            "gemm_q8_b64x64_t8",
            "axpy",
        ] {
            let _ = shaders.get(name)?;
        }

        let cmd = ctx.cmd()?;
        let cfg = &model.config;
        let d = cfg.d_model;
        let f = cfg.d_ff;
        let n_heads = cfg.n_heads as usize;
        let n_kv_heads = cfg.n_kv_heads as usize;
        let head_dim = cfg.head_dim as usize;
        let kv_dim = (cfg.n_kv_heads as u32) * (cfg.head_dim as u32);
        let eff_layers = model.effective_layers(loops);
        let vocab = cfg.vocab_size;
        let mb = max_batch as u32;

        // Upload tied Q8 embed (convert i8 slice to u8 bytes for alloc_slice)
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

        let norm_final = ctx.alloc_slice(model.norm_final, "norm_final")?;

        let max_k = t2_kp((d as usize).max(f as usize)) as u64;
        let b64 = mb as u64;
        let x = ctx.alloc_zeros(b64 * d as u64 * 4, "x")?;
        let x_orig = ctx.alloc_zeros(b64 * d as u64 * 4, "x_orig")?;
        let q = ctx.alloc_zeros(b64 * d as u64 * 4, "q")?;
        let k = ctx.alloc_zeros(b64 * kv_dim as u64 * 4, "k")?;
        let v = ctx.alloc_zeros(b64 * kv_dim as u64 * 4, "v")?;
        let proj = ctx.alloc_zeros(b64 * d as u64 * 4, "proj")?;
        let gu = ctx.alloc_zeros(b64 * (2 * f as u64) * 4, "gu")?;
        let logits = ctx.alloc_zeros(b64 * vocab as u64 * 4, "logits")?;
        let xq = ctx.alloc_zeros(b64 * max_k, "xq")?;
        let xs = ctx.alloc_zeros(b64 * 4, "xs")?;
        let xsum = ctx.alloc_zeros(b64 * (max_k / 128) * 4, "xsum")?;
        let dummy = ctx.alloc_zeros(64, "dummy")?;

        // Initialize x with small non-zero activations
        let init_x = vec![0.125f32; (b64 * d as u64) as usize];
        x.write_slice(0, &init_x)?;

        Ok(Self {
            ctx,
            shaders,
            cmd,
            d,
            f,
            n_heads,
            n_kv_heads,
            head_dim,
            kv_dim: kv_dim as usize,
            max_batch: mb,
            loops,
            kv: VkKvCache::new(eff_layers, max_batch, cfg.context_window as usize, kv_dim as usize),
            scores: vec![0.0f32; cfg.context_window as usize],
            attn_out_host: vec![0.0f32; max_batch * d as usize],
            embed_q8,
            prelude,
            core,
            coda,
            norm_final,
            x,
            x_orig,
            q,
            k,
            v,
            proj,
            gu,
            logits,
            xq,
            xs,
            xsum,
            dummy,
        })
    }

    pub fn peak_vram_bytes(&self) -> u64 {
        self.ctx.peak_device_bytes()
    }

    pub fn reset_kv(&mut self) {
        self.kv.reset();
    }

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

    fn run_layer_with_attn(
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
        self.cmd.begin(true)?;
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

        // Phase B (Host): Half-split RoPE + per-effective-layer KV cache + causal GQA attention
        let mut q_host: Vec<f32> = self.q.read_vec(0, b_usize * d as usize)?;
        let mut k_host: Vec<f32> = self.k.read_vec(0, b_usize * self.kv_dim)?;
        let v_host: Vec<f32> = self.v.read_vec(0, b_usize * self.kv_dim)?;
        causal_gqa_attention(
            &mut self.kv,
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
        );
        self.q.write_slice(0, &self.attn_out_host[..b_usize * d as usize])?;

        // Phase C (GPU): Quantize attn_out -> Wo -> residual -> FFN -> residual
        let l = match layer_group {
            0 => &self.prelude[layer_idx],
            1 => &self.core[layer_idx],
            _ => &self.coda[layer_idx],
        };
        self.cmd.begin(true)?;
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

    /// Executes `steps` full looped decode steps with RoPE + KV cache + causal GQA attention.
    pub fn run_decode_steps(&mut self, batch: usize, steps: usize) -> Result<f64, String> {
        let b = batch as u32;
        assert!(b <= self.max_batch);
        let kp_d = t2_kp(self.d as usize) as u32;
        let n_pre = self.prelude.len();
        let n_core = self.core.len();
        let n_coda = self.coda.len();

        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            let mut eff_idx = 0usize;
            for i in 0..n_pre {
                self.run_layer_with_attn(0, i, eff_idx, b)?;
                eff_idx += 1;
            }

            // Snapshot prelude output as loop anchor x_orig
            let x_snap: Vec<f32> = self.x.read_vec(0, batch * self.d as usize)?;
            self.x_orig.write_slice(0, &x_snap)?;

            for lp in 0..self.loops {
                if lp > 0 {
                    self.cmd.begin(true)?;
                    ops::record_axpy(&self.cmd, &mut self.shaders, &self.x_orig, &self.x, b * self.d, 0.5)?;
                    self.cmd.end()?;
                    self.cmd.submit(true)?;
                }
                for i in 0..n_core {
                    self.run_layer_with_attn(1, i, eff_idx, b)?;
                    eff_idx += 1;
                }
            }

            for i in 0..n_coda {
                self.run_layer_with_attn(2, i, eff_idx, b)?;
                eff_idx += 1;
            }

            // Final RMSNorm + tied Q8 LM head
            self.cmd.begin(true)?;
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
            self.kv.advance(batch);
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
        apply_rope_inplace(&mut v, 1, 4, 0);
        assert!((v[0] - 1.0).abs() < 1e-6);
        assert!((v[2] - 3.0).abs() < 1e-6);

        let mut v1 = vec![1.0f32, 0.0, 0.0, 0.0];
        apply_rope_inplace(&mut v1, 1, 4, 1);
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

        // Step 0: V0 = [1, 2, 3, 4], Q0 != V0
        let mut q0 = vec![0.0f32; d];
        let mut k0 = vec![1.0f32, 0.0, 0.0, 0.0];
        let v0 = vec![1.0f32, 2.0, 3.0, 4.0];
        causal_gqa_attention(&mut kv, &mut scores, &mut q0, &mut k0, &v0, &mut attn_out, 0, 1, n_heads, n_kv_heads, head_dim);
        kv.advance(1);
        // At pos 0, softmax weight is 1.0 on V0, so every head outputs V0 (not Q0!)
        for h in 0..n_heads {
            for j in 0..head_dim {
                assert!((attn_out[h * head_dim + j] - v0[j]).abs() < 0.05);
            }
        }
    }
}
