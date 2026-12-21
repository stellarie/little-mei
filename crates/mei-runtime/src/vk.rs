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

pub struct VkRuntime<'a> {
    ctx: &'a VkCtx,
    shaders: ShaderLib<'a>,
    cmd: VkCmd<'a>,
    d: u32,
    f: u32,
    max_batch: u32,
    loops: usize,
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
        let kv_dim = (cfg.n_kv_heads as u32) * (cfg.head_dim as u32);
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
            max_batch: mb,
            loops,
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

    fn record_layer(
        cmd: &VkCmd<'a>,
        shaders: &mut ShaderLib<'a>,
        l: &VkLayer<'a>,
        batch: u32,
        d: u32,
        f: u32,
        x: &VkBuf<'a>,
        q: &VkBuf<'a>,
        k: &VkBuf<'a>,
        v: &VkBuf<'a>,
        proj: &VkBuf<'a>,
        gu: &VkBuf<'a>,
        xq: &VkBuf<'a>,
        xs: &VkBuf<'a>,
        xsum: &VkBuf<'a>,
        dummy: &VkBuf<'a>,
    ) -> Result<(), String> {
        let kp_d = t2_kp(d as usize) as u32;
        let kp_f = t2_kp(f as usize) as u32;

        // 1. Attn RMSNorm + int8 quantize
        Self::record_rmsnorm_q(cmd, shaders, x, &l.norm_attn, dummy, xq, xs, xsum, batch, d, kp_d)?;
        cmd.barrier()?;

        // 2. Q, K, V projections (all read the same quantized xq/xs/xsum in parallel!)
        ops::record_gemm_t2(cmd, shaders, &l.wq.wt, &l.wq.wsc, xq, xs, q, dummy, xsum, batch, l.wq.n, l.wq.kp)?;
        ops::record_gemm_t2(cmd, shaders, &l.wk.wt, &l.wk.wsc, xq, xs, k, dummy, xsum, batch, l.wk.n, l.wk.kp)?;
        ops::record_gemm_t2(cmd, shaders, &l.wv.wt, &l.wv.wsc, xq, xs, v, dummy, xsum, batch, l.wv.n, l.wv.kp)?;
        cmd.barrier()?;

        // 3. Quantize Q/attn_out -> Wo projection -> residual add
        Self::record_quant_rows(cmd, shaders, q, dummy, xq, xs, xsum, batch, d, kp_d)?;
        cmd.barrier()?;
        ops::record_gemm_t2(cmd, shaders, &l.wo.wt, &l.wo.wsc, xq, xs, proj, dummy, xsum, batch, l.wo.n, l.wo.kp)?;
        cmd.barrier()?;
        ops::record_axpy(cmd, shaders, proj, x, batch * d, 1.0)?;
        cmd.barrier()?;

        // 4. FFN RMSNorm + int8 quantize -> fused [Gate; Up] projection
        Self::record_rmsnorm_q(cmd, shaders, x, &l.norm_ffn, dummy, xq, xs, xsum, batch, d, kp_d)?;
        cmd.barrier()?;
        ops::record_gemm_t2(cmd, shaders, &l.wgu.wt, &l.wgu.wsc, xq, xs, gu, dummy, xsum, batch, l.wgu.n, l.wgu.kp)?;
        cmd.barrier()?;

        // 5. Fused SwiGLU + int8 quantize -> Down projection -> residual add
        Self::record_quant_rows_swiglu(cmd, shaders, gu, dummy, xq, xs, xsum, batch, f, kp_f)?;
        cmd.barrier()?;
        ops::record_gemm_t2(cmd, shaders, &l.wd.wt, &l.wd.wsc, xq, xs, proj, dummy, xsum, batch, l.wd.n, l.wd.kp)?;
        cmd.barrier()?;
        ops::record_axpy(cmd, shaders, proj, x, batch * d, 1.0)?;
        cmd.barrier()?;
        Ok(())
    }

    /// Executes `steps` full looped decode steps for `batch` streams in batched GPU submissions.
    pub fn run_decode_steps(&mut self, batch: usize, steps: usize) -> Result<f64, String> {
        let b = batch as u32;
        assert!(b <= self.max_batch);
        let kp_d = t2_kp(self.d as usize) as u32;

        // Record the full looped decode step ONCE into the reusable command buffer
        self.cmd.begin(true)?;

        for l in &self.prelude {
            Self::record_layer(
                &self.cmd,
                &mut self.shaders,
                l,
                b,
                self.d,
                self.f,
                &self.x,
                &self.q,
                &self.k,
                &self.v,
                &self.proj,
                &self.gu,
                &self.xq,
                &self.xs,
                &self.xsum,
                &self.dummy,
            )?;
        }

        // Loop injection + core loops
        for lp in 0..self.loops {
            if lp > 0 {
                ops::record_axpy(&self.cmd, &mut self.shaders, &self.x_orig, &self.x, b * self.d, 0.5)?;
                self.cmd.barrier()?;
            }
            for l in &self.core {
                Self::record_layer(
                    &self.cmd,
                    &mut self.shaders,
                    l,
                    b,
                    self.d,
                    self.f,
                    &self.x,
                    &self.q,
                    &self.k,
                    &self.v,
                    &self.proj,
                    &self.gu,
                    &self.xq,
                    &self.xs,
                    &self.xsum,
                    &self.dummy,
                )?;
            }
        }

        for l in &self.coda {
            Self::record_layer(
                &self.cmd,
                &mut self.shaders,
                l,
                b,
                self.d,
                self.f,
                &self.x,
                &self.q,
                &self.k,
                &self.v,
                &self.proj,
                &self.gu,
                &self.xq,
                &self.xs,
                &self.xsum,
                &self.dummy,
            )?;
        }

        // Final RMSNorm + tied Q8 LM head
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

        let t0 = std::time::Instant::now();
        for _ in 0..steps {
            self.cmd.submit(true)?;
        }
        let dt = t0.elapsed().as_secs_f64();
        let total_tokens = (batch * steps) as f64;
        Ok(total_tokens / dt)
    }
}
