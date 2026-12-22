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
    pub rope_cos_table: Vec<f32>,
    pub rope_sin_table: Vec<f32>,
    pub rope_max_pos: usize,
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
struct AttnGqaDecodePush {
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
struct AttnGqaDecodeBatchPush {
    pos: u32,
    max_ctx: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    scale: f32,
    batch_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct AttnGqaPrefillPush {
    start_pos: u32,
    seq_len: u32,
    max_ctx: u32,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    layer_idx: u32,
    scale: f32,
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
        // Validate device subgroup size before loading: attn_gqa_decode.comp allocates
        // s_m[8]/s_l[8]/s_acc[8][256] for 256 invocations (256 / subgroup_size <= 8),
        // and quantization shaders require 32- or 64-lane subgroups.
        let dev_info = ctx.info()?;
        if dev_info.subgroup_size != 32 && dev_info.subgroup_size != 64 {
            return Err(format!(
                "unsupported Vulkan subgroup_size={} on {} (requires 32 or 64)",
                dev_info.subgroup_size, dev_info.name
            ));
        }

        let mut gguf = GgufStream::open(gguf_path).map_err(|e| format!("open GGUF: {e}"))?;

        let arch = gguf
            .get_str("general.architecture")
            .unwrap_or("qwen3")
            .to_string();
        let n_layers = gguf.get_u64(&format!("{arch}.block_count")) as usize;
        let d_model = gguf.get_u64(&format!("{arch}.embedding_length")) as usize;
        let ffn = gguf.get_u64(&format!("{arch}.feed_forward_length")) as usize;
        let n_heads = gguf.get_u64(&format!("{arch}.attention.head_count")) as usize;
        if n_heads == 0 {
            return Err("invalid model config: n_heads == 0".to_string());
        }
        let n_kv_heads = {
            let v = gguf.get_u64(&format!("{arch}.attention.head_count_kv")) as usize;
            if v == 0 { n_heads } else { v }
        };
        let head_dim = {
            let v = gguf.get_u64(&format!("{arch}.attention.key_length")) as usize;
            if v == 0 { d_model / n_heads } else { v }
        };
        if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
            return Err(format!(
                "invalid GQA config: n_heads={n_heads} must be a positive multiple of n_kv_heads={n_kv_heads}"
            ));
        }
        if head_dim == 0 || head_dim % 4 != 0 || head_dim > 256 {
            return Err(format!(
                "invalid attention head_dim={head_dim} (must be in 4..=256 and divisible by 4)"
            ));
        }
        if d_model == 0 || d_model % 128 != 0 || ffn == 0 || ffn % 128 != 0 {
            return Err(format!(
                "invalid PQ2 dims: d_model={d_model}, ffn={ffn} must be positive multiples of 128"
            ));
        }
        if (n_heads * head_dim) % 128 != 0 {
            return Err(format!(
                "invalid PQ2 q_dim={} (n_heads={n_heads} * head_dim={head_dim}) must be a multiple of 128",
                n_heads * head_dim
            ));
        }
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

        // Cache raw PQ2 token_embd bytes in RAM (<= 256 MiB) to eliminate per-token disk seeks.
        const MAX_EMB_CACHE_BYTES: usize = 256 * 1024 * 1024;
        let _ = gguf.cache_tensor("token_embd.weight", MAX_EMB_CACHE_BYTES)?;

        // Precompute RoPE cos/sin table for positions 0..rope_max_pos (zero per-token trig/alloc).
        let rope_max_pos = 16384usize;
        let h2 = cfg.head_dim / 2;
        let inv_freq: Vec<f32> = (0..h2)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32))
            .collect();
        let mut rope_cos_table = Vec::with_capacity(rope_max_pos * h2);
        let mut rope_sin_table = Vec::with_capacity(rope_max_pos * h2);
        for pos in 0..rope_max_pos {
            let p = pos as f32;
            for &freq in &inv_freq {
                let angle = p * freq;
                rope_cos_table.push(angle.cos());
                rope_sin_table.push(angle.sin());
            }
        }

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
                rope_cos_table,
                rope_sin_table,
                rope_max_pos,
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
    pub argmax_ids: VkBuf<'a>,
    pub argmax_host: VkBuf<'a>,
    pub rope_cos: VkBuf<'a>,
    pub rope_sin: VkBuf<'a>,
    pub dummy: VkBuf<'a>,
    pub cmd: VkCmd<'a>,
}

impl<'a> BatchWorkspace<'a> {
    pub fn new(ctx: &'a VkCtx, cfg: &BonsaiConfig, batch: usize) -> Result<Self, String> {
        let d = cfg.d_model;
        let f = cfg.ffn;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let v = cfg.vocab_size;

        // Precompute RoPE cos/sin buffer for up to `batch` positions ([batch, hd/2]).
        let h2 = cfg.head_dim / 2;
        let rope_elems = batch.max(1) * h2;
        let cos0 = vec![1.0f32; rope_elems];
        let sin0 = vec![0.0f32; rope_elems];
        let rope_cos = ctx.alloc((rope_elems * 4) as u64, true, "ws.rope_cos")?;
        rope_cos.write_slice(0, &cos0)?;
        let rope_sin = ctx.alloc((rope_elems * 4) as u64, true, "ws.rope_sin")?;
        rope_sin.write_slice(0, &sin0)?;

        let xq_dim = d.max(q_dim);
        Ok(Self {
            batch,
            x: ctx.alloc((batch * d * 4) as u64, true, "ws.x")?,
            xq: ctx.alloc((batch * xq_dim) as u64, false, "ws.xq")?,
            xs: ctx.alloc((batch * 4) as u64, false, "ws.xs")?,
            xsum: ctx.alloc((batch * (xq_dim / 128) * 4) as u64, false, "ws.xsum")?,
            q: ctx.alloc((batch * q_dim * 4) as u64, false, "ws.q")?,
            k: ctx.alloc((batch * kv_dim * 4) as u64, false, "ws.k")?,
            v: ctx.alloc((batch * kv_dim * 4) as u64, false, "ws.v")?,
            attn_out: ctx.alloc((batch * q_dim * 4) as u64, false, "ws.attn_out")?,
            proj: ctx.alloc((batch * d * 4) as u64, false, "ws.proj")?,
            gu: ctx.alloc((batch * 2 * f * 4) as u64, false, "ws.gu")?,
            ffn_xq: ctx.alloc((batch * f) as u64, false, "ws.ffn_xq")?,
            ffn_xs: ctx.alloc((batch * 4) as u64, false, "ws.ffn_xs")?,
            ffn_xsum: ctx.alloc((batch * (f / 128) * 4) as u64, false, "ws.ffn_xsum")?,
            logits: ctx.alloc((batch * v * 4) as u64, batch <= 1, "ws.logits")?,
            argmax_ids: ctx.alloc((batch * 4) as u64, false, "ws.argmax_ids")?,
            argmax_host: ctx.alloc((batch * 4) as u64, true, "ws.argmax_host")?,
            rope_cos,
            rope_sin,
            dummy: ctx.alloc_zeros(16, "ws.dummy")?,
            cmd: ctx.cmd()?,
        })
    }

    pub fn upload_rope_pos(&self, cfg: &BonsaiConfig, pos: usize) -> Result<(), String> {
        self.upload_rope_range(cfg, pos, 1)
    }

    pub fn upload_rope_pos_cached(&self, model: &BonsaiModel<'_>, pos: usize) -> Result<(), String> {
        self.upload_rope_range_cached(model, pos, 1)
    }

    pub fn upload_rope_range_cached(
        &self,
        model: &BonsaiModel<'_>,
        start_pos: usize,
        seq_len: usize,
    ) -> Result<(), String> {
        if seq_len == 0 || seq_len > self.batch.max(1) {
            return Err(format!(
                "upload_rope_range_cached: seq_len={seq_len} out of range 1..={}",
                self.batch.max(1)
            ));
        }
        if start_pos + seq_len <= model.rope_max_pos {
            let h2 = model.cfg.head_dim / 2;
            let off = start_pos * h2;
            let len = seq_len * h2;
            self.rope_cos
                .write_slice(0, &model.rope_cos_table[off..off + len])?;
            self.rope_sin
                .write_slice(0, &model.rope_sin_table[off..off + len])?;
            Ok(())
        } else {
            self.upload_rope_range(&model.cfg, start_pos, seq_len)
        }
    }

    pub fn upload_rope_range(
        &self,
        cfg: &BonsaiConfig,
        start_pos: usize,
        seq_len: usize,
    ) -> Result<(), String> {
        if seq_len == 0 || seq_len > self.batch.max(1) {
            return Err(format!(
                "upload_rope_range: seq_len={seq_len} out of range 1..={}",
                self.batch.max(1)
            ));
        }
        let h2 = cfg.head_dim / 2;
        let mut cs = Vec::with_capacity(seq_len * h2);
        let mut sn = Vec::with_capacity(seq_len * h2);
        for t in 0..seq_len {
            let pos = (start_pos + t) as f32;
            for i in 0..h2 {
                let freq = 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32);
                let angle = pos * freq;
                cs.push(angle.cos());
                sn.push(angle.sin());
            }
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

fn dispatch_gemvq_t2_m1(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    w: &T2Weight<'_>,
    xq: &VkBuf<'_>,
    xs: &VkBuf<'_>,
    xsum: &VkBuf<'_>,
    y: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
) -> Result<(), String> {
    let pipe = shaders.get("gemvq_t2_m1_rn4_l16")?;
    let push = GemvQPush {
        n: w.n,
        m: 1,
        nb: w.k / 128,
        ldy: w.n,
    };
    cmd.dispatch(
        pipe,
        &[&w.wt, &w.wsc, xq, xs, xsum, y, dummy],
        None,
        Some(&push),
        ceil_div(w.n, 16),
        1,
        1,
    )
}

fn dispatch_t2_proj(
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
    if m <= 8 {
        let (name, rows_per_wg) = if m <= 1 {
            ("gemvq_t2_m1_rn4_l16", 16)
        } else if m <= 2 {
            ("gemvq_t2_m2_l8", 8)
        } else if m <= 4 {
            ("gemvq_t2_m4_l8", 8)
        } else {
            ("gemvq_t2_m8_l8", 8)
        };
        let pipe = shaders.get(name)?;
        let push = GemvQPush {
            n: w.n,
            m,
            nb: w.k / 128,
            ldy: w.n,
        };
        cmd.dispatch(
            pipe,
            &[&w.wt, &w.wsc, xq, xs, xsum, y, dummy],
            None,
            Some(&push),
            ceil_div(w.n, rows_per_wg),
            1,
            1,
        )
    } else {
        dispatch_gemm_t2(cmd, shaders, kernel, w, xq, xs, y, dummy, xsum, m)
    }
}

fn dispatch_t2_proj_res(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    kernel: GemmT2Kernel,
    w: &T2Weight<'_>,
    xq: &VkBuf<'_>,
    xs: &VkBuf<'_>,
    y_and_res: &VkBuf<'_>,
    proj_scratch: &VkBuf<'_>,
    dummy: &VkBuf<'_>,
    xsum: &VkBuf<'_>,
    m: u32,
) -> Result<(), String> {
    if m <= 8 {
        let (name, rows_per_wg) = if m <= 1 {
            ("gemvq_t2_m1_rn4_l16_res", 16)
        } else if m <= 2 {
            ("gemvq_t2_m2_l8_res", 8)
        } else if m <= 4 {
            ("gemvq_t2_m4_l8_res", 8)
        } else {
            ("gemvq_t2_m8_l8_res", 8)
        };
        let pipe = shaders.get(name)?;
        let push = GemvQPush {
            n: w.n,
            m,
            nb: w.k / 128,
            ldy: w.n,
        };
        cmd.dispatch(
            pipe,
            &[&w.wt, &w.wsc, xq, xs, xsum, y_and_res, y_and_res],
            None,
            Some(&push),
            ceil_div(w.n, rows_per_wg),
            1,
            1,
        )?;
        cmd.barrier()
    } else {
        dispatch_gemm_t2(cmd, shaders, kernel, w, xq, xs, proj_scratch, dummy, xsum, m)?;
        cmd.barrier()?;
        record_axpy(cmd, shaders, proj_scratch, y_and_res, m * w.n, 1.0)?;
        cmd.barrier()
    }
}

fn dispatch_gemvq_t2_m1_res(
    cmd: &VkCmd<'_>,
    shaders: &mut ShaderLib<'_>,
    w: &T2Weight<'_>,
    xq: &VkBuf<'_>,
    xs: &VkBuf<'_>,
    xsum: &VkBuf<'_>,
    y_and_res: &VkBuf<'_>,
) -> Result<(), String> {
    let pipe = shaders.get("gemvq_t2_m1_rn4_l16_res")?;
    let push = GemvQPush {
        n: w.n,
        m: 1,
        nb: w.k / 128,
        ldy: w.n,
    };
    cmd.dispatch(
        pipe,
        &[&w.wt, &w.wsc, xq, xs, xsum, y_and_res, y_and_res],
        None,
        Some(&push),
        ceil_div(w.n, 16),
        1,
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

/// Converts an IEEE-754 `f32` to binary16 (`u16`) using round-to-nearest-even.
#[inline]
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;

    if exp == 0xff {
        return if frac == 0 {
            sign | 0x7c00
        } else {
            sign | 0x7e00 | ((frac >> 13) as u16)
        };
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7c00;
    }
    if unbiased < -14 {
        if unbiased < -24 {
            return sign;
        }
        let mant = frac | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let rounded = (mant + (half - 1) + ((mant >> shift) & 1)) >> shift;
        return sign | (rounded as u16);
    }

    let h_exp = ((unbiased + 15) as u32) << 10;
    let round_bit = 0x0000_1000u32;
    let lsb = (frac >> 13) & 1;
    let rounded = frac + (round_bit - 1) + lsb;
    if rounded >= 0x0080_0000 {
        let next_exp = (unbiased + 16) as u32;
        if next_exp >= 31 {
            return sign | 0x7c00;
        }
        return sign | ((next_exp << 10) as u16);
    }
    sign | (h_exp as u16) | ((rounded >> 13) as u16)
}

/// Converts an IEEE-754 binary16 (`u16`) to `f32`.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as u32;
    let frac = (h & 0x03ff) as u32;

    let bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1f {
        if frac == 0 {
            sign | 0x7f80_0000
        } else {
            sign | 0x7fc0_0000 | (frac << 13)
        }
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(bits)
}

/// Per-layer FP16 (`u16`) GPU KV cache for autoregressive decode (`[n_layers, batch, max_ctx, kv_dim]`).
pub struct KvCache<'a> {
    pub n_layers: usize,
    pub batch: usize,
    pub max_ctx: usize,
    pub kv_dim: usize,
    pub k: VkBuf<'a>,
    pub v: VkBuf<'a>,
}

impl<'a> KvCache<'a> {
    pub fn new(ctx: &'a VkCtx, cfg: &BonsaiConfig, max_ctx: usize) -> Result<Self, String> {
        Self::new_batched(ctx, cfg, 1, max_ctx)
    }

    pub fn new_batched(
        ctx: &'a VkCtx,
        cfg: &BonsaiConfig,
        batch: usize,
        max_ctx: usize,
    ) -> Result<Self, String> {
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let nbytes = (cfg.n_layers * batch * max_ctx * kv_dim * 2) as u64;
        let k = ctx.alloc(nbytes, false, "kv.k_cache")?;
        let v = ctx.alloc(nbytes, false, "kv.v_cache")?;
        Ok(Self {
            n_layers: cfg.n_layers,
            batch,
            max_ctx,
            kv_dim,
            k,
            v,
        })
    }

    /// Total GPU VRAM bytes allocated for K and V caches combined.
    pub fn vram_bytes(&self) -> u64 {
        (self.n_layers * self.batch * self.max_ctx * self.kv_dim * 2 * 2) as u64
    }

    /// No-op for GPU KV cache: causal decode at `pos` only reads `0..=pos` and overwrites `pos`.
    pub fn clear_from(&mut self, _pos: usize) {}

    /// No-op for GPU KV cache: resetting `pos = 0` overwrites slots from `0` onward.
    pub fn reset(&mut self) {}
}

enum TokenLogitsMode<'a> {
    None,
    Argmax,
    FullLogits(&'a mut [f32]),
}

fn forward_token_kv_core(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    pos: usize,
    mode: TokenLogitsMode<'_>,
) -> Result<Option<u32>, String> {
    assert_eq!(ws.batch, 1);
    if pos >= kv.max_ctx {
        return Err(format!("KV cache overflow: pos={pos} >= max_ctx={}", kv.max_ctx));
    }
    if let TokenLogitsMode::FullLogits(out) = &mode {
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
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();

    ws.upload_rope_pos_cached(model, pos)?;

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

    // Single command buffer submission for all 36 layers + optional lm_head (1 submit/token).
    let cmd = &ws.cmd;
    cmd.begin(false)?;

    for (l_idx, layer) in model.layers.iter().enumerate() {
        // 1. Pre-attention RMSNorm + int8 quantize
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

        // 2. Q, K, V ternary projections
        dispatch_gemvq_t2_m1(&cmd, shaders, &layer.wq, &ws.xq, &ws.xs, &ws.xsum, &ws.q, &ws.dummy)?;
        dispatch_gemvq_t2_m1(&cmd, shaders, &layer.wk, &ws.xq, &ws.xs, &ws.xsum, &ws.k, &ws.dummy)?;
        dispatch_gemvq_t2_m1(&cmd, shaders, &layer.wv, &ws.xq, &ws.xs, &ws.xsum, &ws.v, &ws.dummy)?;
        cmd.barrier()?;

        // 3. Qwen3 per-head Q/K RMSNorm (in-place)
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

        // 4. RoPE on Q and K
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

        // 5. GPU causal GQA decode attention with inline FP16 KV-cache append
        let p_attn = shaders.get("attn_gqa_decode")?;
        let attn_push = AttnGqaDecodePush {
            pos: pos as u32,
            max_ctx: kv.max_ctx as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            layer_idx: l_idx as u32,
            scale,
        };
        cmd.dispatch(
            p_attn,
            &[&ws.q, &ws.k, &ws.v, &kv.k, &kv.v, &ws.attn_out],
            None,
            Some(&attn_push),
            n_heads as u32,
            1,
            1,
        )?;
        cmd.barrier()?;

        // 6. Wo + residual + FFN + residual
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

        dispatch_gemvq_t2_m1_res(&cmd, shaders, &layer.wo, &ws.xq, &ws.xs, &ws.xsum, &ws.x)?;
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

        dispatch_gemvq_t2_m1(&cmd, shaders, &layer.w_gate_up, &ws.xq, &ws.xs, &ws.xsum, &ws.gu, &ws.dummy)?;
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

        dispatch_gemvq_t2_m1_res(&cmd, shaders, &layer.w_down, &ws.ffn_xq, &ws.ffn_xs, &ws.ffn_xsum, &ws.x)?;
        cmd.barrier()?;
    }

    let need_logits = !matches!(mode, TokenLogitsMode::None);
    if need_logits {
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
        dispatch_gemvq_t2_m1(&cmd, shaders, &model.lm_head, &ws.xq, &ws.xs, &ws.xsum, &ws.logits, &ws.dummy)?;
        cmd.barrier()?;
        if matches!(mode, TokenLogitsMode::Argmax) {
            let p_argmax = shaders.get("argmax_batch")?;
            let vocab_u32 = model.cfg.vocab_size as u32;
            cmd.dispatch(
                p_argmax,
                &[&ws.logits, &ws.argmax_ids],
                None,
                Some(&vocab_u32.to_le_bytes()),
                1,
                1,
                1,
            )?;
            cmd.copy_to_host(&ws.argmax_ids, 0, &ws.argmax_host, 0, 4)?;
        }
    }

    cmd.end()?;
    cmd.submit(true)?;

    match mode {
        TokenLogitsMode::None => Ok(None),
        TokenLogitsMode::Argmax => {
            let mut next_id = 0u32;
            let rc = unsafe {
                little_vk::ffi::vkh_buf_read(
                    ctx.raw(),
                    ws.argmax_host.raw(),
                    0,
                    (&mut next_id as *mut u32) as *mut std::ffi::c_void,
                    4,
                )
            };
            if rc != 0 {
                return Err(little_vk::host::last_error());
            }
            Ok(Some(next_id))
        }
        TokenLogitsMode::FullLogits(out) => {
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
            Ok(None)
        }
    }
}

/// Runs one exact autoregressive token step at sequence position `pos` using `KvCache`,
/// writing the resulting logits into preallocated `logits_out` (length `model.cfg.vocab_size`).
pub fn forward_token_kv_logits(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    pos: usize,
    logits_out: &mut [f32],
) -> Result<(), String> {
    let _ = forward_token_kv_core(ctx, shaders, model, ws, kv, pos, TokenLogitsMode::FullLogits(logits_out))?;
    Ok(())
}

/// Runs one exact autoregressive token step at sequence position `pos` using `KvCache`.
/// If `compute_logits` is true, runs final RMSNorm + `lm_head` + GPU `argmax_batch` and returns greedy argmax token ID.
pub fn forward_token_kv(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    pos: usize,
    compute_logits: bool,
) -> Result<Option<u32>, String> {
    if !compute_logits {
        return forward_token_kv_core(ctx, shaders, model, ws, kv, pos, TokenLogitsMode::None);
    }
    forward_token_kv_core(ctx, shaders, model, ws, kv, pos, TokenLogitsMode::Argmax)
}

/// Runs one exact lockstep batched autoregressive step for `B = ws.batch` streams at position `pos`
/// using `KvCache` (`kv.batch == ws.batch`), executing all 36 layers + optional `lm_head` in a single
/// `cmd.submit(true)`. When `compute_logits` is true, returns greedy argmax token IDs for all `B` streams.
pub fn forward_batch_kv(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    pos: usize,
    compute_logits: bool,
) -> Result<Option<Vec<u32>>, String> {
    let batch = ws.batch;
    if batch == 0 {
        return Err("forward_batch_kv: batch must be >= 1".to_string());
    }
    if kv.batch != batch {
        return Err(format!(
            "forward_batch_kv: kv.batch ({}) != ws.batch ({batch})",
            kv.batch
        ));
    }
    if pos >= kv.max_ctx {
        return Err(format!(
            "KV cache overflow: pos={pos} >= max_ctx={}",
            kv.max_ctx
        ));
    }

    let b = batch as u32;
    let d = model.cfg.d_model as u32;
    let f = model.cfg.ffn as u32;
    let hd = model.cfg.head_dim;
    let n_heads = model.cfg.n_heads;
    let n_kv_heads = model.cfg.n_kv_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let kernel = if batch <= 32 {
        KERNEL_B32X64_T4
    } else {
        KERNEL_B64X64_T8
    };

    ws.upload_rope_pos_cached(model, pos)?;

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

    // Single command buffer submission for all 36 layers + optional lm_head (1 submit/step).
    let cmd = &ws.cmd;
    cmd.begin(false)?;

    for (l_idx, layer) in model.layers.iter().enumerate() {
        // 1. Pre-attention RMSNorm + int8 quantize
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

        // 2. Q, K, V ternary GEMM projections
        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wq, &ws.xq, &ws.xs, &ws.q, &ws.dummy, &ws.xsum, b)?;
        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wk, &ws.xq, &ws.xs, &ws.k, &ws.dummy, &ws.xsum, b)?;
        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wv, &ws.xq, &ws.xs, &ws.v, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;

        // 3. Qwen3 per-head Q/K RMSNorm (in-place)
        if let (Some(qn), Some(kn)) = (&layer.attn_q_norm, &layer.attn_k_norm) {
            let p_rmsnorm = shaders.get("rmsnorm")?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.q, qn, &ws.q, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                b * (n_heads as u32),
                1,
                1,
            )?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.k, kn, &ws.k, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                b * (n_kv_heads as u32),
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

        // 5. Batched GPU causal GQA decode attention with inline FP16 KV-cache append
        let p_attn = shaders.get("attn_gqa_decode_batch")?;
        let attn_push = AttnGqaDecodeBatchPush {
            pos: pos as u32,
            max_ctx: kv.max_ctx as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            layer_idx: l_idx as u32,
            scale,
            batch_size: b,
        };
        cmd.dispatch(
            p_attn,
            &[&ws.q, &ws.k, &ws.v, &kv.k, &kv.v, &ws.attn_out],
            None,
            Some(&attn_push),
            n_heads as u32,
            b,
            1,
        )?;
        cmd.barrier()?;

        // 6. Wo + residual + FFN + residual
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

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.wo, &ws.xq, &ws.xs, &ws.proj, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;
        record_axpy(&cmd, shaders, &ws.proj, &ws.x, b * d, 1.0)?;
        cmd.barrier()?;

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

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.w_gate_up, &ws.xq, &ws.xs, &ws.gu, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;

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

        dispatch_gemm_t2(&cmd, shaders, kernel, &layer.w_down, &ws.ffn_xq, &ws.ffn_xs, &ws.proj, &ws.dummy, &ws.ffn_xsum, b)?;
        cmd.barrier()?;
        record_axpy(&cmd, shaders, &ws.proj, &ws.x, b * d, 1.0)?;
        cmd.barrier()?;
    }

    if compute_logits {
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
            &cmd,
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
        let p_argmax = shaders.get("argmax_batch")?;
        let vocab_u32 = model.cfg.vocab_size as u32;
        cmd.dispatch(
            p_argmax,
            &[&ws.logits, &ws.argmax_ids],
            None,
            Some(&vocab_u32.to_le_bytes()),
            b,
            1,
            1,
        )?;
        cmd.barrier()?;
    }

    cmd.end()?;
    cmd.submit(true)?;

    if !compute_logits {
        return Ok(None);
    }

    let mut next_ids = vec![0u32; batch];
    let bytes = std::mem::size_of_val(next_ids.as_slice()) as u64;
    let rc = unsafe {
        little_vk::ffi::vkh_buf_read(
            ctx.raw(),
            ws.argmax_ids.raw(),
            0,
            next_ids.as_mut_ptr() as *mut std::ffi::c_void,
            bytes,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(Some(next_ids))
}

/// Runs a batched causal prompt-prefill forward pass over `seq_len` consecutive tokens
/// starting at `start_pos`, appending all `seq_len` K/V rows into `kv` in a single GPU submit.
///
/// Expects `ws.x` to contain `seq_len` token embeddings (`[seq_len, d_model]` f32).
pub fn forward_prefill_kv(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    start_pos: usize,
    seq_len: usize,
) -> Result<(), String> {
    let _ = forward_prefill_kv_core(ctx, shaders, model, ws, kv, start_pos, seq_len, false)?;
    Ok(())
}

/// Runs a batched causal forward pass over `seq_len` consecutive tokens starting at `start_pos`,
/// appending all `seq_len` K/V rows into `kv`, and computing per-token greedy `argmax` predictions
/// (`lm_head` + `argmax_batch`) in a single GPU submit.
///
/// Expects `ws.x` to contain `seq_len` token embeddings (`[seq_len, d_model]` f32).
/// Returns `seq_len` predicted next-token IDs (`preds[0..seq_len]`).
pub fn forward_verify_kv_argmax(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    start_pos: usize,
    seq_len: usize,
) -> Result<Vec<u32>, String> {
    if seq_len == 0 {
        return Ok(Vec::new());
    }
    forward_prefill_kv_core(ctx, shaders, model, ws, kv, start_pos, seq_len, true)?
        .ok_or_else(|| "forward_prefill_kv_core(compute_argmax=true) returned None".to_string())
}

fn forward_prefill_kv_core(
    ctx: &VkCtx,
    shaders: &mut ShaderLib<'_>,
    model: &BonsaiModel<'_>,
    ws: &BatchWorkspace<'_>,
    kv: &mut KvCache<'_>,
    start_pos: usize,
    seq_len: usize,
    compute_argmax: bool,
) -> Result<Option<Vec<u32>>, String> {
    if seq_len == 0 {
        return Ok(if compute_argmax { Some(Vec::new()) } else { None });
    }
    if seq_len > ws.batch {
        return Err(format!(
            "forward_prefill_kv: seq_len ({seq_len}) > ws.batch ({})",
            ws.batch
        ));
    }
    if kv.batch != 1 {
        return Err(format!(
            "forward_prefill_kv: expected kv.batch == 1, got {}",
            kv.batch
        ));
    }
    if start_pos + seq_len > kv.max_ctx {
        return Err(format!(
            "KV cache overflow: start_pos={start_pos} + seq_len={seq_len} > max_ctx={}",
            kv.max_ctx
        ));
    }

    let b = seq_len as u32;
    let d = model.cfg.d_model as u32;
    let f = model.cfg.ffn as u32;
    let hd = model.cfg.head_dim;
    let n_heads = model.cfg.n_heads;
    let n_kv_heads = model.cfg.n_kv_heads;
    let q_dim = n_heads * hd;
    let kv_dim = n_kv_heads * hd;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let kernel = if seq_len <= 16 {
        KERNEL_B16X64_T4
    } else if seq_len <= 32 {
        KERNEL_B32X64_T4
    } else {
        KERNEL_B64X64_T8
    };

    ws.upload_rope_range_cached(model, start_pos, seq_len)?;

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
        t: b,
        pairs: (n_heads * (hd / 2)) as u32,
    };
    let k_rope_push = RopePush {
        ld: kv_dim as u32,
        hd: hd as u32,
        t: b,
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

    // Single command buffer submission for all layers across the entire prefill chunk.
    let cmd = &ws.cmd;
    cmd.begin(false)?;

    for (l_idx, layer) in model.layers.iter().enumerate() {
        // 1. Pre-attention RMSNorm + int8 quantize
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

        // 2. Q, K, V ternary projections (small-batch gemvq_t2_m{1,2,4,8}_l8 for b <= 8)
        dispatch_t2_proj(&cmd, shaders, kernel, &layer.wq, &ws.xq, &ws.xs, &ws.q, &ws.dummy, &ws.xsum, b)?;
        dispatch_t2_proj(&cmd, shaders, kernel, &layer.wk, &ws.xq, &ws.xs, &ws.k, &ws.dummy, &ws.xsum, b)?;
        dispatch_t2_proj(&cmd, shaders, kernel, &layer.wv, &ws.xq, &ws.xs, &ws.v, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;

        // 3. Qwen3 per-head Q/K RMSNorm (in-place)
        if let (Some(qn), Some(kn)) = (&layer.attn_q_norm, &layer.attn_k_norm) {
            let p_rmsnorm = shaders.get("rmsnorm")?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.q, qn, &ws.q, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                b * (n_heads as u32),
                1,
                1,
            )?;
            cmd.dispatch(
                p_rmsnorm,
                &[&ws.k, kn, &ws.k, &ws.dummy, &ws.dummy, &ws.dummy],
                None,
                Some(&head_rms_push),
                b * (n_kv_heads as u32),
                1,
                1,
            )?;
            cmd.barrier()?;
        }

        // 4. RoPE on Q and K (each row m uses position start_pos + m)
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

        // 5. Batched GPU causal GQA prefill attention with inline FP16 KV-cache append
        let p_attn = shaders.get("attn_gqa_prefill")?;
        let attn_push = AttnGqaPrefillPush {
            start_pos: start_pos as u32,
            seq_len: b,
            max_ctx: kv.max_ctx as u32,
            n_heads: n_heads as u32,
            n_kv_heads: n_kv_heads as u32,
            head_dim: hd as u32,
            layer_idx: l_idx as u32,
            scale,
        };
        cmd.dispatch(
            p_attn,
            &[&ws.q, &ws.k, &ws.v, &kv.k, &kv.v, &ws.attn_out],
            None,
            Some(&attn_push),
            n_heads as u32,
            b,
            1,
        )?;
        cmd.barrier()?;

        // 6. Wo + residual + FFN + residual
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

        dispatch_t2_proj_res(&cmd, shaders, kernel, &layer.wo, &ws.xq, &ws.xs, &ws.x, &ws.proj, &ws.dummy, &ws.xsum, b)?;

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

        dispatch_t2_proj(&cmd, shaders, kernel, &layer.w_gate_up, &ws.xq, &ws.xs, &ws.gu, &ws.dummy, &ws.xsum, b)?;
        cmd.barrier()?;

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

        dispatch_t2_proj_res(&cmd, shaders, kernel, &layer.w_down, &ws.ffn_xq, &ws.ffn_xs, &ws.x, &ws.proj, &ws.dummy, &ws.ffn_xsum, b)?;
    }

    if compute_argmax {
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
        dispatch_t2_proj(
            &cmd,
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
        let p_argmax = shaders.get("argmax_batch")?;
        let vocab_u32 = model.cfg.vocab_size as u32;
        cmd.dispatch(
            p_argmax,
            &[&ws.logits, &ws.argmax_ids],
            None,
            Some(&vocab_u32.to_le_bytes()),
            b,
            1,
            1,
        )?;
        cmd.copy_to_host(&ws.argmax_ids, 0, &ws.argmax_host, 0, (b * 4) as u64)?;
    }

    cmd.end()?;
    cmd.submit(true)?;

    if !compute_argmax {
        return Ok(None);
    }

    let mut next_ids = vec![0u32; seq_len];
    let bytes = std::mem::size_of_val(next_ids.as_slice()) as u64;
    let rc = unsafe {
        little_vk::ffi::vkh_buf_read(
            ctx.raw(),
            ws.argmax_host.raw(),
            0,
            next_ids.as_mut_ptr() as *mut std::ffi::c_void,
            bytes,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(Some(next_ids))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_roundtrip_accuracy() {
        let cases = [
            0.0f32,
            -0.0,
            1.0,
            -1.0,
            1.5,
            -2.5,
            0.0001,
            -0.123456,
            3.1415926,
            -42.75,
            1024.0,
            65504.0,
            -65504.0,
        ];
        for &v in &cases {
            let h = f32_to_f16(v);
            let rt = f16_to_f32(h);
            if v == 0.0 {
                assert_eq!(rt, 0.0);
                assert_eq!(rt.is_sign_negative(), v.is_sign_negative());
            } else {
                let rel_err = (rt - v).abs() / v.abs();
                assert!(
                    rel_err < 1e-3,
                    "f16 round-trip failed for {v}: got {rt} (rel_err={rel_err})"
                );
            }
        }
        assert!(f16_to_f32(f32_to_f16(f32::INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)).is_infinite());
        assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    }

    #[test]
    fn attn_gqa_decode_push_size() {
        assert_eq!(std::mem::size_of::<AttnGqaDecodePush>(), 28);
        assert_eq!(std::mem::size_of::<AttnGqaDecodeBatchPush>(), 32);
        assert_eq!(std::mem::size_of::<AttnGqaPrefillPush>(), 32);
    }
}
