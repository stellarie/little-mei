//! Native Rust + `little-vk` Qwen3 36-layer batched runner for `Ternary-Bonsai-8B-PQ2_0.gguf`.

use std::path::Path;

use little_vk::host::{VkBuf, VkCmd, VkCtx};
use little_vk::ops::{ceil_div, record_axpy, GemmQPush, RmsNormPush};
use little_vk::shaders::ShaderLib;

use crate::gguf_stream::{
    repack_pq2_to_vk_t2, GgufStream, Pq2CodeMap, Pq2Inspection, Pq2Layout,
};

#[derive(Debug, Clone)]
pub struct BonsaiConfig {
    pub arch: String,
    pub n_layers: usize,
    pub d_model: usize,
    pub ffn: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub has_qk_norm: bool,
}

pub struct T2Weight<'a> {
    pub wt: VkBuf<'a>,
    pub wsc: VkBuf<'a>,
    pub n: u32,
    pub k: u32,
}

pub struct BonsaiLayer<'a> {
    pub attn_norm: VkBuf<'a>,
    pub attn_q_norm: Option<VkBuf<'a>>,
    pub attn_k_norm: Option<VkBuf<'a>>,
    pub ffn_norm: VkBuf<'a>,
    pub wq: T2Weight<'a>,
    pub wk: T2Weight<'a>,
    pub wv: T2Weight<'a>,
    pub wo: T2Weight<'a>,
    pub w_gate_up: T2Weight<'a>,
    pub w_down: T2Weight<'a>,
}

pub struct BonsaiModel<'a> {
    pub cfg: BonsaiConfig,
    pub layout: Pq2Layout,
    pub code_map: Pq2CodeMap,
    pub inspection_q: Pq2Inspection,
    pub inspection_emb: Pq2Inspection,
    pub layers: Vec<BonsaiLayer<'a>>,
    pub output_norm: VkBuf<'a>,
    pub lm_head: T2Weight<'a>,
}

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
struct RopePush {
    ld: u32,
    hd: u32,
    t: u32,
    pairs: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CopyColsPush {
    k: u32,
    lds: u32,
    ldd: u32,
}

#[derive(Debug, Clone, Copy)]
pub struct GemmT2Kernel {
    pub name: &'static str,
    pub bm: u32,
    pub bn: u32,
}

pub const KERNEL_B128X64_T8: GemmT2Kernel = GemmT2Kernel {
    name: "gemm_t2_b128x64_t8",
    bm: 128,
    bn: 64,
};

pub const KERNEL_B64X64_T8: GemmT2Kernel = GemmT2Kernel {
    name: "gemm_t2_b64x64_t8",
    bm: 64,
    bn: 64,
};

pub const KERNEL_B32X64_T4: GemmT2Kernel = GemmT2Kernel {
    name: "gemm_t2_b32x64_t4",
    bm: 32,
    bn: 64,
};

pub const KERNEL_B16X64_T4: GemmT2Kernel = GemmT2Kernel {
    name: "gemm_t2_b16x64_t4",
    bm: 16,
    bn: 64,
};

const STREAM_CHUNK_ROWS: usize = 4096;

fn stream_pq2_into_vk(
    gguf: &mut GgufStream,
    name: &str,
    n: usize,
    k: usize,
    dst_row_offset: usize,
    wt: &VkBuf<'_>,
    wsc: &VkBuf<'_>,
    layout: Pq2Layout,
    code_map: Pq2CodeMap,
) -> Result<(), String> {
    let nb = k / 128;
    let nw = k / 16;
    let row_raw_bytes = nb * 34;
    let max_chunk = n.min(STREAM_CHUNK_ROWS);
    let mut raw_buf = vec![0u8; max_chunk * row_raw_bytes];

    let mut r0 = 0usize;
    while r0 < n {
        let rc = (n - r0).min(STREAM_CHUNK_ROWS);
        let raw_slice = &mut raw_buf[..rc * row_raw_bytes];
        gguf.read_pq2_rows_into(name, r0, rc, k, raw_slice)?;
        let (words, scales) = repack_pq2_to_vk_t2(raw_slice, rc, k, layout, code_map);
        let dst_r = dst_row_offset + r0;
        let wt_off = (dst_r * nw * 4) as u64;
        let wsc_off = (dst_r * nb * 2) as u64;
        wt.write_slice(wt_off, &words)?;
        wsc.write_slice(wsc_off, &scales)?;
        r0 += rc;
    }
    Ok(())
}

fn upload_t2_tensor<'a>(
    ctx: &'a VkCtx,
    gguf: &mut GgufStream,
    name: &str,
    n: usize,
    k: usize,
    layout: Pq2Layout,
    code_map: Pq2CodeMap,
) -> Result<T2Weight<'a>, String> {
    let nb = k / 128;
    let nw = k / 16;
    let wt = ctx.alloc((n * nw * 4) as u64, false, &format!("{name}.wt"))?;
    let wsc = ctx.alloc((n * nb * 2) as u64, false, &format!("{name}.wsc"))?;
    stream_pq2_into_vk(gguf, name, n, k, 0, &wt, &wsc, layout, code_map)?;
    Ok(T2Weight {
        wt,
        wsc,
        n: n as u32,
        k: k as u32,
    })
}

fn upload_fused_gate_up<'a>(
    ctx: &'a VkCtx,
    gguf: &mut GgufStream,
    gate_name: &str,
    up_name: &str,
    f: usize,
    d: usize,
    layout: Pq2Layout,
    code_map: Pq2CodeMap,
) -> Result<T2Weight<'a>, String> {
    let nb = d / 128;
    let nw = d / 16;
    let wt = ctx.alloc((2 * f * nw * 4) as u64, false, &format!("{gate_name}+up.wt"))?;
    let wsc = ctx.alloc((2 * f * nb * 2) as u64, false, &format!("{gate_name}+up.wsc"))?;
    stream_pq2_into_vk(gguf, gate_name, f, d, 0, &wt, &wsc, layout, code_map)?;
    stream_pq2_into_vk(gguf, up_name, f, d, f, &wt, &wsc, layout, code_map)?;
    Ok(T2Weight {
        wt,
        wsc,
        n: (2 * f) as u32,
        k: d as u32,
    })
}

impl<'a> BonsaiModel<'a> {
    /// Streams `Ternary-Bonsai-8B-PQ2_0.gguf` one tensor at a time into `little-vk` VRAM.
    pub fn load_streaming(ctx: &'a VkCtx, gguf_path: &Path) -> Result<(Self, GgufStream), String> {
        let mut gguf = GgufStream::open(gguf_path).map_err(|e| format!("open GGUF: {e}"))?;

        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("qwen3")
            .to_string();
        let n_layers = gguf.get_u64(&format!("{arch}.block_count")) as usize;
        let d_model = gguf.get_u64(&format!("{arch}.embedding_length")) as usize;
        let ffn = gguf.get_u64(&format!("{arch}.feed_forward_length")) as usize;
        let n_heads = gguf.get_u64(&format!("{arch}.attention.head_count")) as usize;
        let n_kv_heads = {
            let v = gguf.get_u64(&format!("{arch}.attention.head_count_kv")) as usize;
            if v == 0 { n_heads } else { v }
        };
        let head_dim = {
            let v = gguf.get_u64(&format!("{arch}.attention.key_length")) as usize;
            if v == 0 { d_model / n_heads } else { v }
        };
        let vocab_size = gguf
            .tensors
            .get("token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .unwrap_or(151669) as usize;
        let rms_norm_eps = gguf
            .get_f64(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6) as f32;
        let rope_theta = gguf
            .get_f64(&format!("{arch}.rope.freq_base"))
            .unwrap_or(1_000_000.0) as f32;
        let has_qk_norm = gguf.tensors.contains_key("blk.0.attn_q_norm.weight");

        let cfg = BonsaiConfig {
            arch,
            n_layers,
            d_model,
            ffn,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            has_qk_norm,
        };

        // Verify exact TYPE_142 (PQ2_0) layout on real model tensors
        let inspection_q = gguf.inspect_pq2_tensor("blk.0.attn_q.weight", 4096)?;
        let inspection_emb = gguf.inspect_pq2_tensor("token_embd.weight", 4096)?;
        let layout = inspection_q.layout;
        let code_map = inspection_q.code_map;

        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let attn_norm_f32 = gguf.read_f32_tensor(&format!("blk.{l}.attn_norm.weight"))?;
            let attn_norm = ctx.alloc_slice(&attn_norm_f32, &format!("blk.{l}.attn_norm"))?;

            let attn_q_norm = if has_qk_norm {
                let v = gguf.read_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"))?;
                Some(ctx.alloc_slice(&v, &format!("blk.{l}.attn_q_norm"))?)
            } else {
                None
            };
            let attn_k_norm = if has_qk_norm {
                let v = gguf.read_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"))?;
                Some(ctx.alloc_slice(&v, &format!("blk.{l}.attn_k_norm"))?)
            } else {
                None
            };

            let ffn_norm_f32 = gguf.read_f32_tensor(&format!("blk.{l}.ffn_norm.weight"))?;
            let ffn_norm = ctx.alloc_slice(&ffn_norm_f32, &format!("blk.{l}.ffn_norm"))?;

            let wq = upload_t2_tensor(
                ctx,
                &mut gguf,
                &format!("blk.{l}.attn_q.weight"),
                q_dim,
                d_model,
                layout,
                code_map,
            )?;
            let wk = upload_t2_tensor(
                ctx,
                &mut gguf,
                &format!("blk.{l}.attn_k.weight"),
                kv_dim,
                d_model,
                layout,
                code_map,
            )?;
            let wv = upload_t2_tensor(
                ctx,
                &mut gguf,
                &format!("blk.{l}.attn_v.weight"),
                kv_dim,
                d_model,
                layout,
                code_map,
            )?;
            let wo = upload_t2_tensor(
                ctx,
                &mut gguf,
                &format!("blk.{l}.attn_output.weight"),
                d_model,
                q_dim,
                layout,
                code_map,
            )?;
            let w_gate_up = upload_fused_gate_up(
                ctx,
                &mut gguf,
                &format!("blk.{l}.ffn_gate.weight"),
                &format!("blk.{l}.ffn_up.weight"),
                ffn,
                d_model,
                layout,
                code_map,
            )?;
            let w_down = upload_t2_tensor(
                ctx,
                &mut gguf,
                &format!("blk.{l}.ffn_down.weight"),
                d_model,
                ffn,
                layout,
                code_map,
            )?;

            layers.push(BonsaiLayer {
                attn_norm,
                attn_q_norm,
                attn_k_norm,
                ffn_norm,
                wq,
                wk,
                wv,
                wo,
                w_gate_up,
                w_down,
            });
        }

        let out_norm_f32 = gguf.read_f32_tensor("output_norm.weight")?;
        let output_norm = ctx.alloc_slice(&out_norm_f32, "output_norm")?;

        let lm_head_name = if gguf.tensors.contains_key("output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let lm_head = upload_t2_tensor(
            ctx,
            &mut gguf,
            lm_head_name,
            vocab_size,
            d_model,
            layout,
            code_map,
        )?;

        Ok((
            Self {
                cfg,
                layout,
                code_map,
                inspection_q,
                inspection_emb,
                layers,
                output_norm,
                lm_head,
            },
            gguf,
        ))
    }

    /// Total `t2` weight bytes read per forward pass (36 layers + lm_head).
    pub fn weight_bytes_per_pass(&self) -> u64 {
        let mut total = 0u64;
        for l in &self.layers {
            total += l.wq.wt.nbytes() + l.wq.wsc.nbytes();
            total += l.wk.wt.nbytes() + l.wk.wsc.nbytes();
            total += l.wv.wt.nbytes() + l.wv.wsc.nbytes();
            total += l.wo.wt.nbytes() + l.wo.wsc.nbytes();
            total += l.w_gate_up.wt.nbytes() + l.w_gate_up.wsc.nbytes();
            total += l.w_down.wt.nbytes() + l.w_down.wsc.nbytes();
        }
        total += self.lm_head.wt.nbytes() + self.lm_head.wsc.nbytes();
        total
    }
}

/// Reusable GPU scratch workspace for batched forward pass of `batch` simultaneous streams.
pub struct BatchWorkspace<'a> {
    pub batch: usize,
    pub x: VkBuf<'a>,
    pub xq: VkBuf<'a>,
    pub xs: VkBuf<'a>,
    pub xsum: VkBuf<'a>,
    pub q: VkBuf<'a>,
    pub k: VkBuf<'a>,
    pub v: VkBuf<'a>,
    pub attn_out: VkBuf<'a>,
    pub proj: VkBuf<'a>,
    pub gu: VkBuf<'a>,
    pub ffn_xq: VkBuf<'a>,
    pub ffn_xs: VkBuf<'a>,
    pub ffn_xsum: VkBuf<'a>,
    pub logits: VkBuf<'a>,
    pub rope_cos: VkBuf<'a>,
    pub rope_sin: VkBuf<'a>,
    pub dummy: VkBuf<'a>,
}

impl<'a> BatchWorkspace<'a> {
    pub fn new(ctx: &'a VkCtx, cfg: &BonsaiConfig, batch: usize) -> Result<Self, String> {
        let d = cfg.d_model;
        let f = cfg.ffn;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let v = cfg.vocab_size;

        // Precompute RoPE cos/sin for pos=0 (1 row of hd/2)
        let h2 = cfg.head_dim / 2;
        let cos0 = vec![1.0f32; h2];
        let sin0 = vec![0.0f32; h2];

        Ok(Self {
            batch,
            x: ctx.alloc((batch * d * 4) as u64, false, "ws.x")?,
            xq: ctx.alloc((batch * d) as u64, false, "ws.xq")?,
            xs: ctx.alloc((batch * 4) as u64, false, "ws.xs")?,
            xsum: ctx.alloc((batch * (d / 128) * 4) as u64, false, "ws.xsum")?,
            q: ctx.alloc((batch * q_dim * 4) as u64, false, "ws.q")?,
            k: ctx.alloc((batch * kv_dim * 4) as u64, false, "ws.k")?,
            v: ctx.alloc((batch * kv_dim * 4) as u64, false, "ws.v")?,
            attn_out: ctx.alloc((batch * q_dim * 4) as u64, false, "ws.attn_out")?,
            proj: ctx.alloc((batch * d * 4) as u64, false, "ws.proj")?,
            gu: ctx.alloc((batch * 2 * f * 4) as u64, false, "ws.gu")?,
            ffn_xq: ctx.alloc((batch * f) as u64, false, "ws.ffn_xq")?,
            ffn_xs: ctx.alloc((batch * 4) as u64, false, "ws.ffn_xs")?,
            ffn_xsum: ctx.alloc((batch * (f / 128) * 4) as u64, false, "ws.ffn_xsum")?,
            logits: ctx.alloc((batch * v * 4) as u64, false, "ws.logits")?,
            rope_cos: ctx.alloc_slice(&cos0, "ws.rope_cos")?,
            rope_sin: ctx.alloc_slice(&sin0, "ws.rope_sin")?,
            dummy: ctx.alloc_zeros(16, "ws.dummy")?,
        })
    }

    pub fn upload_rope_pos(&self, cfg: &BonsaiConfig, pos: usize) -> Result<(), String> {
        let h2 = cfg.head_dim / 2;
        let mut cs = Vec::with_capacity(h2);
        let mut sn = Vec::with_capacity(h2);
        for i in 0..h2 {
            let freq = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32);
            let angle = (pos as f32) * freq;
            cs.push(angle.cos());
            sn.push(angle.sin());
        }
        self.rope_cos.write_slice(0, &cs)?;
        self.rope_sin.write_slice(0, &sn)?;
        Ok(())
    }
}

fn dispatch_gemm_t2(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    kernel: GemmT2Kernel,
    w: &T2Weight<'_>,
    xq: &VkBuf<'_>,
    xs: &VkBuf<'_>,
    y: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    xsum: &VkBuf<'_>,
    m: u32,
) -> Result<(), String> {
    let pipe = shaders.get(kernel.name)?;
    let push = GemmQPush {
        n: w.n,
        m,
        nb: w.k / 128,
        ldy: w.n,
        wstride: 0,
        pad0: 0,
        pad1: 0,
        pad2: 0,
    };
    cmd.dispatch(
        pipe,
        &[&w.wt, &w.wsc, xq, xs, y, dummy, dummy, dummy, xsum],
        None,
        Some(&push),
        ceil_div(w.n, kernel.bn),
        ceil_div(m, kernel.bm),
        1,
    )
}

/// Records the full 36-layer Qwen3 forward pass + `lm_head` for `B` simultaneous streams
/// into a single `VkCmd` (zero CPU round-trips).
pub fn record_forward_pass(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kernel: GemmT2Kernel,
) -> Result<(), String> {
    let b = ws.batch as u32;
    let d = model.cfg.d_model as u32;
    let f = model.cfg.ffn as u32;
    let hd = model.cfg.head_dim as u32;
    let n_heads = model.cfg.n_heads as u32;
    let n_kv_heads = model.cfg.n_kv_heads as u32;
    let gqa_group = n_heads / n_kv_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;

    let rms_q_push = RmsNormPush {
        kq: d / 4,
        eps: model.cfg.rms_norm_eps,
        kpq: d / 4,
        pad: 0,
    };
    let head_rms_push = RmsNormPush {
        kq: hd / 4,
        eps: model.cfg.rms_norm_eps,
        kpq: hd / 4,
        pad: 0,
    };
    let q_rope_push = RopePush {
        ld: q_dim,
        hd,
        t: 1,
        pairs: n_heads * (hd / 2),
    };
    let k_rope_push = RopePush {
        ld: kv_dim,
        hd,
        t: 1,
        pairs: n_kv_heads * (hd / 2),
    };
    let quant_o_push = QuantRowsPush {
        kp: q_dim,
        kvalid: q_dim,
        lda: q_dim,
        up_off: 0,
    };
    let quant_swiglu_push = QuantRowsPush {
        kp: f,
        kvalid: f,
        lda: 2 * f,
        up_off: f,
    };
    let copy_v_push = CopyColsPush {
        k: hd,
        lds: hd,
        ldd: gqa_group * hd,
    };

    for layer in &model.layers {
        // 1. Pre-attention RMSNorm + int8 quantize (fused)
        let p_rmsnorm_q = shaders.get("rmsnorm_q")?;
        cmd.dispatch(
            p_rmsnorm_q,
            &[&ws.x, &layer.attn_norm, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
            None,
            Some(&rms_q_push),
            b,
            1,
            1,
        )?;
        cmd.barrier()?;

        // 2. Q, K, V ternary projections
        dispatch_gemm_t2(cmd, shaders, kernel, &layer.wq, &ws.xq, &ws.xs, &ws.q, &ws.dummy, &ws.xsum, b)?;
        dispatch_gemm_t2(cmd, shaders, kernel, &layer.wk, &ws.xq, &ws.xs, &ws.k, &ws.dummy, &ws.xsum, b)?;
        dispatch_gemm_t2(cmd, shaders, kernel, &layer.wv, &ws.xq, &ws.xs, &ws.v, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;

        // 3. Qwen3 per-head Q/K RMSNorm (in-place)
        if let (Some(qn), Some(kn)) = (&layer.attn_q_norm, &layer.attn_k_norm) {
            let p_rmsnorm = shaders.get("rmsnorm")?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.q, qn, &ws.q, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                b * n_heads,
                1,
                1,
            )?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.k, kn, &ws.k, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                b * n_kv_heads,
                1,
                1,
            )?;
            cmd.barrier()?;
        }

        // 4. RoPE on Q and K
        let p_rope = shaders.get("rope")?;
        cmd.dispatch(
            p_rope,
            &[&ws.q, &ws.rope_cos, &ws.rope_sin],
            None,
            Some(&q_rope_push),
            ceil_div(q_rope_push.pairs, 64),
            b,
            1,
        )?;
        cmd.dispatch(
            p_rope,
            &[&ws.k, &ws.rope_cos, &ws.rope_sin],
            None,
            Some(&k_rope_push),
            ceil_div(k_rope_push.pairs, 64),
            b,
            1,
        )?;
        cmd.barrier()?;

        // 5. GQA 32Q/8KV attention (T=1 exact causal self-attention: O[b, g*4 + r, :] = V[b, g, :])
        let p_copy = shaders.get("copy_cols")?;
        for r in 0..gqa_group {
            let dst_off = (r * hd * 4) as u64; // 0, 512, 1024, 1536 bytes (512B aligned)
            cmd.dispatch(
                p_copy,
                &[&ws.v, &ws.attn_out],
                Some(&[0, dst_off]),
                Some(&copy_v_push),
                ceil_div(hd, 64),
                b * n_kv_heads,
                1,
            )?;
        }
        cmd.barrier()?;

        // 6. Quantize attention output + Wo projection + residual add
        let p_quant = shaders.get("quant_rows")?;
        cmd.dispatch(
            p_quant,
            &[&ws.attn_out, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
            None,
            Some(&quant_o_push),
            b,
            1,
            1,
        )?;
        cmd.barrier()?;

        dispatch_gemm_t2(cmd, shaders, kernel, &layer.wo, &ws.xq, &ws.xs, &ws.proj, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;

        record_axpy(cmd, shaders, &ws.proj, &ws.x, b * d, 1.0)?;
        cmd.barrier()?;

        // 7. Pre-FFN RMSNorm + int8 quantize (fused)
        let p_rmsnorm_q = shaders.get("rmsnorm_q")?;
        cmd.dispatch(
            p_rmsnorm_q,
            &[&ws.x, &layer.ffn_norm, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
            None,
            Some(&rms_q_push),
            b,
            1,
            1,
        )?;
        cmd.barrier()?;

        // 8. Fused Gate+Up ternary GEMM [B, 2*F]
        dispatch_gemm_t2(
            cmd,
            shaders,
            kernel,
            &layer.w_gate_up,
            &ws.xq,
            &ws.xs,
            &ws.gu,
            &ws.dummy,
            &ws.xsum,
            b,
        )?;
        cmd.barrier()?;

        // 9. Fused SwiGLU + int8 quantize [B, F]
        let p_swiglu_q = shaders.get("quant_rows_swiglu")?;
        cmd.dispatch(
            p_swiglu_q,
            &[&ws.gu, &ws.dummy, &ws.ffn_xq, &ws.ffn_xs, &ws.ffn_xsum],
            None,
            Some(&quant_swiglu_push),
            b,
            1,
            1,
        )?;
        cmd.barrier()?;

        // 10. Down ternary GEMM + residual add
        dispatch_gemm_t2(
            cmd,
            shaders,
            kernel,
            &layer.w_down,
            &ws.ffn_xq,
            &ws.ffn_xs,
            &ws.proj,
            &ws.dummy,
            &ws.ffn_xsum,
            b,
        )?;
        cmd.barrier()?;

        record_axpy(cmd, shaders, &ws.proj, &ws.x, b * d, 1.0)?;
        cmd.barrier()?;
    }

    // Final RMSNorm + int8 quantize + lm_head [B, V]
    let p_rmsnorm_q = shaders.get("rmsnorm_q")?;
    cmd.dispatch(
        p_rmsnorm_q,
        &[&ws.x, &model.output_norm, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
        None,
        Some(&rms_q_push),
        b,
        1,
        1,
    )?;
    cmd.barrier()?;

    dispatch_gemm_t2(
        cmd,
        shaders,
        kernel,
        &model.lm_head,
        &ws.xq,
        &ws.xs,
        &ws.logits,
        &ws.dummy,
        &ws.xsum,
        b,
    )?;
    cmd.barrier()?;

    Ok(())
}

/// Per-layer FP32 KV cache for autoregressive `B=1` multi-turn chat (`[n_layers][max_ctx, kv_dim]`).
pub struct KvCache {
    pub max_ctx: usize,
    pub kv_dim: usize,
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
}

impl KvCache {
    pub fn new(cfg: &BonsaiConfig, max_ctx: usize) -> Self {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let k = (0..cfg.n_layers).map(|_| vec![0.0f32; max_ctx * kv_dim]).collect();
        let v = (0..cfg.n_layers).map(|_| vec![0.0f32; max_ctx * kv_dim]).collect();
        Self { max_ctx, kv_dim, k, v }
    }

    /// Zeroes KV cache entries from `pos` through `max_ctx` for prefix reuse/truncation.
    pub fn clear_from(&mut self, pos: usize) {
        if pos >= self.max_ctx {
            return;
        }
        let start = pos * self.kv_dim;
        for layer_k in &mut self.k {
            layer_k[start..].fill(0.0);
        }
        for layer_v in &mut self.v {
            layer_v[start..].fill(0.0);
        }
    }

    /// Zeroes the entire KV cache.
    pub fn reset(&mut self) {
        self.clear_from(0);
    }
}

fn forward_token_kv_core(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache,
    pos: usize,
    logits_out: Option<&mut [f32]>,
) -> Result<(), String> {
    assert_eq!(ws.batch, 1);
    if pos >= kv.max_ctx {
        return Err(format!("KV cache overflow: pos={pos} >= max_ctx={}", kv.max_ctx));
    }
    if let Some(out) = logits_out.as_deref() {
        if out.len() != model.cfg.vocab_size {
            return Err(format!(
                "logits_out len {} != vocab_size {}",
                out.len(),
                model.cfg.vocab_size
            ));
        }
    }

    let d = model.cfg.d_model as u32;
    let f = model.cfg.ffn as u32;
    let hd = model.cfg.head_dim;
    let n_heads = model.cfg.n_heads;
    let n_kv_heads = model.cfg.n_kv_heads;
    let gqa_group = n_heads / n_kv_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let kernel = KERNEL_B16X64_T4;

    ws.upload_rope_pos(&model.cfg, pos)?;

    let rms_q_push = RmsNormPush {
        kq: d / 4,
        eps: model.cfg.rms_norm_eps,
        kpq: d / 4,
        pad: 0,
    };
    let head_rms_push = RmsNormPush {
        kq: (hd as u32) / 4,
        eps: model.cfg.rms_norm_eps,
        kpq: (hd as u32) / 4,
        pad: 0,
    };
    let q_rope_push = RopePush {
        ld: q_dim as u32,
        hd: hd as u32,
        t: 1,
        pairs: (n_heads * (hd / 2)) as u32,
    };
    let k_rope_push = RopePush {
        ld: kv_dim as u32,
        hd: hd as u32,
        t: 1,
        pairs: (n_kv_heads * (hd / 2)) as u32,
    };
    let quant_o_push = QuantRowsPush {
        kp: q_dim as u32,
        kvalid: q_dim as u32,
        lda: q_dim as u32,
        up_off: 0,
    };
    let quant_swiglu_push = QuantRowsPush {
        kp: f,
        kvalid: f,
        lda: 2 * f,
        up_off: f,
    };

    let cmd = ctx.cmd()?;
    let mut scores = vec![0.0f32; pos + 1];
    let mut attn_out_host = vec![0.0f32; q_dim];

    for (l_idx, layer) in model.layers.iter().enumerate() {
        // Part A: RMSNorm -> Q,K,V -> Q/K-norm -> RoPE
        cmd.begin(false)?;
        let p_rmsnorm_q = shaders.get("rmsnorm_q")?;
        cmd.dispatch(
            p_rmsnorm_q,
            &[&ws.x, &layer.attn_norm, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
            None,
            Some(&rms_q_push),
            1,
            1,
            1,
        )?;
        cmd.barrier()?;

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wq, &ws.xq, &ws.xs, &ws.q, &ws.dummy, &ws.xsum, 1)?;
        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wk, &ws.xq, &ws.xs, &ws.k, &ws.dummy, &ws.xsum, 1)?;
        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wv, &ws.xq, &ws.xs, &ws.v, &ws.dummy, &ws.xsum, 1)?;
        cmd.barrier()?;

        if let (Some(qn), Some(kn)) = (&layer.attn_q_norm, &layer.attn_k_norm) {
            let p_rmsnorm = shaders.get("rmsnorm")?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.q, qn, &ws.q, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                n_heads as u32,
                1,
                1,
            )?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.k, kn, &ws.k, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                n_kv_heads as u32,
                1,
                1,
            )?;
            cmd.barrier()?;
        }

        let p_rope = shaders.get("rope")?;
        cmd.dispatch(
            p_rope,
            &[&ws.q, &ws.rope_cos, &ws.rope_sin],
            None,
            Some(&q_rope_push),
            ceil_div(q_rope_push.pairs, 64),
            1,
            1,
        )?;
        cmd.dispatch(
            p_rope,
            &[&ws.k, &ws.rope_cos, &ws.rope_sin],
            None,
            Some(&k_rope_push),
            ceil_div(k_rope_push.pairs, 64),
            1,
            1,
        )?;
        cmd.barrier()?;
        cmd.end()?;
        cmd.submit(true)?;

        // Part B: Exact causal GQA attention with KV cache
        let q_vec: Vec<f32> = ws.q.read_vec(0, q_dim)?;
        let k_vec: Vec<f32> = ws.k.read_vec(0, kv_dim)?;
        let v_vec: Vec<f32> = ws.v.read_vec(0, kv_dim)?;

        let slot = pos * kv_dim;
        kv.k[l_idx][slot..slot + kv_dim].copy_from_slice(&k_vec);
        kv.v[l_idx][slot..slot + kv_dim].copy_from_slice(&v_vec);

        let k_layer = &kv.k[l_idx];
        let v_layer = &kv.v[l_idx];
        for h in 0..n_heads {
            let kv_h = h / gqa_group;
            let q_slice = &q_vec[h * hd..(h + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..=pos {
                let k_slice = &k_layer[t * kv_dim + kv_h * hd..t * kv_dim + (kv_h + 1) * hd];
                let mut dot = 0.0f32;
                for i in 0..hd {
                    dot += q_slice[i] * k_slice[i];
                }
                let s = dot * scale;
                scores[t] = s;
                if s > max_s {
                    max_s = s;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..=pos {
                let e = (scores[t] - max_s).exp();
                scores[t] = e;
                sum_exp += e;
            }
            let inv = 1.0f32 / sum_exp;
            let out_slice = &mut attn_out_host[h * hd..(h + 1) * hd];
            out_slice.fill(0.0);
            for t in 0..=pos {
                let w = scores[t] * inv;
                let v_slice = &v_layer[t * kv_dim + kv_h * hd..t * kv_dim + (kv_h + 1) * hd];
                for i in 0..hd {
                    out_slice[i] += w * v_slice[i];
                }
            }
        }
        ws.attn_out.write_slice(0, &attn_out_host)?;

        // Part C: Wo + residual + FFN + residual
        cmd.begin(false)?;
        let p_quant = shaders.get("quant_rows")?;
        cmd.dispatch(
            p_quant,
            &[&ws.attn_out, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
            None,
            Some(&quant_o_push),
            1,
            1,
            1,
        )?;
        cmd.barrier()?;

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wo, &ws.xq, &ws.xs, &ws.proj, &ws.dummy, &ws.xsum, 1)?;
        cmd.barrier()?;
        record_axpy(&cmd, shaders, &ws.proj, &ws.x, d, 1.0)?;
        cmd.barrier()?;

        let p_rmsnorm_q = shaders.get("rmsnorm_q")?;
        cmd.dispatch(
            p_rmsnorm_q,
            &[&ws.x, &layer.ffn_norm, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
            None,
            Some(&rms_q_push),
            1,
            1,
            1,
        )?;
        cmd.barrier()?;

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.w_gate_up, &ws.xq, &ws.xs, &ws.gu, &ws.dummy, &ws.xsum, 1)?;
        cmd.barrier()?;

        let p_swiglu_q = shaders.get("quant_rows_swiglu")?;
        cmd.dispatch(
            p_swiglu_q,
            &[&ws.gu, &ws.dummy, &ws.ffn_xq, &ws.ffn_xs, &ws.ffn_xsum],
            None,
            Some(&quant_swiglu_push),
            1,
            1,
            1,
        )?;
        cmd.barrier()?;

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.w_down, &ws.ffn_xq, &ws.ffn_xs, &ws.proj, &ws.dummy, &ws.ffn_xsum, 1)?;
        cmd.barrier()?;
        record_axpy(&cmd, shaders, &ws.proj, &ws.x, d, 1.0)?;
        cmd.barrier()?;
        cmd.end()?;
        cmd.submit(true)?;
    }

    let Some(out) = logits_out else {
        return Ok(());
    };

    cmd.begin(false)?;
    let p_rmsnorm_q = shaders.get("rmsnorm_q")?;
    cmd.dispatch(
        p_rmsnorm_q,
        &[&ws.x, &model.output_norm, &ws.dummy, &ws.xq, &ws.xs, &ws.xsum],
        None,
        Some(&rms_q_push),
        1,
        1,
        1,
    )?;
    cmd.barrier()?;
    dispatch_gemm_t2(&cmd, shaders, kernel, &model.lm_head, &ws.xq, &ws.xs, &ws.logits, &ws.dummy, &ws.xsum, 1)?;
    cmd.barrier()?;
    cmd.end()?;
    cmd.submit(true)?;

    let bytes = std::mem::size_of_val(out) as u64;
    let rc = unsafe {
        little_vk::ffi::vkh_buf_read(
            ctx.raw(),
            ws.logits.raw(),
            0,
            out.as_mut_ptr() as *mut std::ffi::c_void,
            bytes,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(())
}

/// Runs one exact autoregressive token step at sequence position `pos` using `KvCache`,
/// writing the resulting logits into preallocated `logits_out` (length `model.cfg.vocab_size`).
pub fn forward_token_kv_logits(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache,
    pos: usize,
    logits_out: &mut [f32],
) -> Result<(), String> {
    forward_token_kv_core(ctx, shaders, model, ws, kv, pos, Some(logits_out))
}

/// Runs one exact autoregressive token step at sequence position `pos` using `KvCache`.
/// If `compute_logits` is true, runs final RMSNorm + `lm_head` and returns greedy argmax token ID.
pub fn forward_token_kv(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache,
    pos: usize,
    compute_logits: bool,
) -> Result<Option<u32>, String> {
    if !compute_logits {
        forward_token_kv_core(ctx, shaders, model, ws, kv, pos, None)?;
        return Ok(None);
    }
    let mut logits = vec![0.0f32; model.cfg.vocab_size];
    forward_token_kv_core(ctx, shaders, model, ws, kv, pos, Some(&mut logits))?;
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i as u32;
        }
    }
    Ok(Some(best_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kv_cache_clear_from_and_reset() {
        let cfg = BonsaiConfig {
            arch: "qwen3".to_string(),
            n_layers: 2,
            d_model: 16,
            ffn: 32,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            vocab_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            has_qk_norm: true,
        };
        let mut kv = KvCache::new(&cfg, 4);
        for l in 0..2 {
            kv.k[l].fill(1.5);
            kv.v[l].fill(-2.5);
        }

        kv.clear_from(2);
        let split = 2 * kv.kv_dim;
        for l in 0..2 {
            assert!(kv.k[l][..split].iter().all(|&x| x == 1.5));
            assert!(kv.k[l][split..].iter().all(|&x| x == 0.0));
            assert!(kv.v[l][..split].iter().all(|&x| x == -2.5));
            assert!(kv.v[l][split..].iter().all(|&x| x == 0.0));
        }

        kv.clear_from(10); // out-of-range is a no-op
        assert!(kv.k[0][..split].iter().all(|&x| x == 1.5));

        kv.reset();
        for l in 0..2 {
            assert!(kv.k[l].iter().all(|&x| x == 0.0));
            assert!(kv.v[l].iter().all(|&x| x == 0.0));
        }
    }
}
