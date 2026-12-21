//! Native Rust + `little-vk` Looped `t2` QAT Transformer Trainer & `MEI1` Cartridge Exporter.
//!
//! Uses `little-vk` GPU kernels:
//! - `t2_qat_quant.comp` (STE ternary quantization-aware training)
//! - `gemm_fp` / `gemm_bw_dx` / `gemm_bw_dw` (forward & backward linear projections)
//! - `act_swiglu` / `act_swiglu_bw` (SwiGLU activation forward & backward)
//! - `axpy` (residual connections)
//! - `DeviceSlimOptim` (`lion_slim.comp`, ~1.03 B/param 8-bit 1-moment Lion optimizer)
//! - Per-loop activation checkpointing (only loop-boundary states saved; inner activations recomputed)

use std::path::Path;

use little_vk::host::{VkBuf, VkCtx};

fn read_into(ctx: &VkCtx, buf: &VkBuf<'_>, dst: &mut [f32]) -> Result<(), String> {
    let bytes = std::mem::size_of_val(dst) as u64;
    let rc = unsafe {
        little_vk::ffi::vkh_buf_read(
            ctx.raw(),
            buf.raw(),
            0,
            dst.as_mut_ptr() as *mut std::ffi::c_void,
            bytes,
        )
    };
    if rc != 0 {
        return Err(little_vk::host::last_error());
    }
    Ok(())
}
use little_vk::ops::{
    record_axpy, record_gemm_bw_dw, record_gemm_bw_dx, record_gemm_f32, record_swiglu,
    record_swiglu_bw, record_t2_qat_quant,
};
use little_vk::optim::{DeviceSlimOptim, ParamSpec};
use little_vk::pack::{f16_to_f32, pack_t2_gemm, quant_q8, quant_t2, Q8_BLOCK, T2_BLOCK};
use little_vk::shaders::ShaderLib;
use mei_core::{
    write_cartridge, CompactTrie, MeiCartridgeRef, MeiConfig, MeiFlags, PackedShard, SectionId,
    TOK_EOS, VOCAB_SIZE,
};

#[derive(Debug, Clone, Copy)]
pub struct TrainConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub d_ff: usize,
    pub n_heads: usize,
    pub n_loops: usize,
    pub seq_len: usize,
    pub batch_size: usize,
}

impl TrainConfig {
    pub const fn compact_specialist() -> Self {
        Self {
            vocab_size: VOCAB_SIZE, // 2048
            d_model: 128,           // multiple of T2_BLOCK (128) & 64
            d_ff: 256,              // multiple of T2_BLOCK (128) & 64
            n_heads: 4,             // head_dim = 32
            n_loops: 2,             // looped core with per-loop checkpointing
            seq_len: 128,
            batch_size: 4,          // M = 512 (multiple of 64), keeps Peak Host RSS <= 100 MB
        }
    }

    pub const fn head_dim(&self) -> usize {
        self.d_model / self.n_heads
    }

    pub const fn m(&self) -> usize {
        self.batch_size * self.seq_len
    }

    pub fn to_mei_config(&self) -> MeiConfig {
        MeiConfig {
            flags: MeiFlags::LOOP_NORM | MeiFlags::LOOP_INJECT,
            vocab_size: self.vocab_size as u32,
            d_model: self.d_model as u32,
            d_ff: self.d_ff as u32,
            n_heads: self.n_heads as u16,
            n_kv_heads: self.n_heads as u16,
            head_dim: self.head_dim() as u16,
            n_prelude: 0,
            n_core: 1,
            n_coda: 0,
            default_loops: self.n_loops as u8,
            max_loops: self.n_loops as u8,
            context_window: self.seq_len as u32,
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

/// Causal multi-head self-attention forward.
/// `q, k, v, out`: `[B, T, D]` where `D = H * Dh`.
/// `probs`: `[B, H, T, T]` (saved only for the active loop during recomputation/backward).
fn causal_attn_fwd(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    probs: &mut [f32],
    b: usize,
    t: usize,
    h: usize,
    dh: usize,
) {
    let d = h * dh;
    let scale = 1.0 / (dh as f32).sqrt();
    out.fill(0.0);
    for bi in 0..b {
        for hi in 0..h {
            let h_off = hi * dh;
            let p_base = (bi * h + hi) * t * t;
            for i in 0..t {
                let q_off = (bi * t + i) * d + h_off;
                let row_p = p_base + i * t;
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..=i {
                    let k_off = (bi * t + j) * d + h_off;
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
                    let v_off = (bi * t + j) * d + h_off;
                    for c in 0..dh {
                        out[o_off + c] += p * v[v_off + c];
                    }
                }
            }
        }
    }
}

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
    dh: usize,
) {
    let d = h * dh;
    let scale = 1.0 / (dh as f32).sqrt();
    dq.fill(0.0);
    dk.fill(0.0);
    dv.fill(0.0);
    let mut dp = vec![0.0f32; t];
    for bi in 0..b {
        for hi in 0..h {
            let h_off = hi * dh;
            let p_base = (bi * h + hi) * t * t;
            for i in 0..t {
                let o_off = (bi * t + i) * d + h_off;
                let q_off = o_off;
                let row_p = p_base + i * t;
                let mut dot_p_dp = 0.0f32;
                for j in 0..=i {
                    let p = probs[row_p + j];
                    let v_off = (bi * t + j) * d + h_off;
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
                    let k_off = (bi * t + j) * d + h_off;
                    for c in 0..dh {
                        dq[q_off + c] += ds * k[k_off + c];
                        dk[k_off + c] += ds * q[q_off + c];
                    }
                }
            }
        }
    }
}

/// Masked next-token cross-entropy loss & accuracy (computes `dlogits` in-place in `logits`
/// to keep Host RSS minimal).
/// Position `t` predicts `tokens[b, t+1]` whenever `masks[b, t+1] == 1`.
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

pub struct LoopedT2Trainer<'a> {
    pub cfg: TrainConfig,
    ctx: &'a VkCtx,
    shaders: ShaderLib<'a>,
    optim: DeviceSlimOptim<'a>,
    dummy: VkBuf<'a>,

    // Device-resident FP32 master weights
    embed: VkBuf<'a>,
    pos: VkBuf<'a>,
    wq: VkBuf<'a>,
    wk: VkBuf<'a>,
    wv: VkBuf<'a>,
    wo: VkBuf<'a>,
    w1: VkBuf<'a>,
    w2: VkBuf<'a>,

    // Device-resident t2 STE QAT quantized shadow weights (populated by t2_qat_quant.comp)
    wq_q: VkBuf<'a>,
    wk_q: VkBuf<'a>,
    wv_q: VkBuf<'a>,
    wo_q: VkBuf<'a>,
    w1_q: VkBuf<'a>,
    w2_q: VkBuf<'a>,

    // Device-resident gradients
    dembed: VkBuf<'a>,
    dpos: VkBuf<'a>,
    dwq: VkBuf<'a>,
    dwk: VkBuf<'a>,
    dwv: VkBuf<'a>,
    dwo: VkBuf<'a>,
    dw1: VkBuf<'a>,
    dw2: VkBuf<'a>,

    // Per-loop checkpointed boundary states: xs[0..=L], xa[0..L]
    xs: Vec<VkBuf<'a>>,
    xa: Vec<VkBuf<'a>>,

    // O(1) inner-loop GPU scratch buffers (reused across loops via checkpointing)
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
    dact_buf: VkBuf<'a>,
    dgu_buf: VkBuf<'a>,
    dq_buf: VkBuf<'a>,
    dk_buf: VkBuf<'a>,
    dv_buf: VkBuf<'a>,
    dctx_buf: VkBuf<'a>,

    // Host scratch (reused across steps to keep Peak Host RSS <= 100 MB)
    h_embed: Vec<f32>,
    h_pos: Vec<f32>,
    h_x: Vec<f32>,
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
    h_dembed: Vec<f32>,
    h_dpos: Vec<f32>,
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
        let t = cfg.seq_len;
        let m = cfg.m();

        let init_vec = |rng: &mut XorShift64, len: usize, scale: f32| -> Vec<f32> {
            (0..len).map(|_| rng.uniform_sym(scale)).collect()
        };

        let s_emb = 0.04;
        let s_lin = (1.0 / (d as f32).sqrt()) * 0.7;
        let s_down = (1.0 / (f as f32).sqrt()) * 0.5;

        let h_embed = init_vec(&mut rng, v * d, s_emb);
        let h_pos = init_vec(&mut rng, t * d, s_emb);
        let h_wq = init_vec(&mut rng, d * d, s_lin);
        let h_wk = init_vec(&mut rng, d * d, s_lin);
        let h_wv = init_vec(&mut rng, d * d, s_lin);
        let h_wo = init_vec(&mut rng, d * d, s_down);
        let h_w1 = init_vec(&mut rng, 2 * f * d, s_lin);
        let h_w2 = init_vec(&mut rng, d * f, s_down);

        let embed = ctx.alloc_slice(&h_embed, "mei.embed")?;
        let pos = ctx.alloc_slice(&h_pos, "mei.pos")?;
        let wq = ctx.alloc_slice(&h_wq, "mei.wq")?;
        let wk = ctx.alloc_slice(&h_wk, "mei.wk")?;
        let wv = ctx.alloc_slice(&h_wv, "mei.wv")?;
        let wo = ctx.alloc_slice(&h_wo, "mei.wo")?;
        let w1 = ctx.alloc_slice(&h_w1, "mei.w1")?;
        let w2 = ctx.alloc_slice(&h_w2, "mei.w2")?;

        let wq_q = ctx.alloc_zeros((d * d * 4) as u64, "mei.wq_q")?;
        let wk_q = ctx.alloc_zeros((d * d * 4) as u64, "mei.wk_q")?;
        let wv_q = ctx.alloc_zeros((d * d * 4) as u64, "mei.wv_q")?;
        let wo_q = ctx.alloc_zeros((d * d * 4) as u64, "mei.wo_q")?;
        let w1_q = ctx.alloc_zeros((2 * f * d * 4) as u64, "mei.w1_q")?;
        let w2_q = ctx.alloc_zeros((d * f * 4) as u64, "mei.w2_q")?;

        let dembed = ctx.alloc_zeros((v * d * 4) as u64, "mei.dembed")?;
        let dpos = ctx.alloc_zeros((t * d * 4) as u64, "mei.dpos")?;
        let dwq = ctx.alloc_zeros((d * d * 4) as u64, "mei.dwq")?;
        let dwk = ctx.alloc_zeros((d * d * 4) as u64, "mei.dwk")?;
        let dwv = ctx.alloc_zeros((d * d * 4) as u64, "mei.dwv")?;
        let dwo = ctx.alloc_zeros((d * d * 4) as u64, "mei.dwo")?;
        let dw1 = ctx.alloc_zeros((2 * f * d * 4) as u64, "mei.dw1")?;
        let dw2 = ctx.alloc_zeros((d * f * 4) as u64, "mei.dw2")?;

        let specs = vec![
            ParamSpec { name: "embed".into(), len: (v * d) as u32, decay: false },
            ParamSpec { name: "pos".into(), len: (t * d) as u32, decay: false },
            ParamSpec { name: "wq".into(), len: (d * d) as u32, decay: true },
            ParamSpec { name: "wk".into(), len: (d * d) as u32, decay: true },
            ParamSpec { name: "wv".into(), len: (d * d) as u32, decay: true },
            ParamSpec { name: "wo".into(), len: (d * d) as u32, decay: true },
            ParamSpec { name: "w1".into(), len: (2 * f * d) as u32, decay: true },
            ParamSpec { name: "w2".into(), len: (d * f) as u32, decay: true },
        ];
        // Slim 8-bit 1-moment Lion optimizer (~1.03125 B/param)
        let optim = DeviceSlimOptim::new(ctx, specs, 0.01, 0.9, 0.99)?;

        let mut xs = Vec::with_capacity(cfg.n_loops + 1);
        for l in 0..=cfg.n_loops {
            xs.push(ctx.alloc_zeros((m * d * 4) as u64, &format!("mei.xs.{l}"))?);
        }
        let mut xa = Vec::with_capacity(cfg.n_loops);
        for l in 0..cfg.n_loops {
            xa.push(ctx.alloc_zeros((m * d * 4) as u64, &format!("mei.xa.{l}"))?);
        }

        let dummy = ctx.alloc_zeros(64, "mei.dummy")?;
        let xn_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.xn")?;
        let q_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.q")?;
        let k_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.k")?;
        let v_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.v")?;
        let ctx_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.ctx")?;
        let attn_out_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.attn_out")?;
        let gu_buf = ctx.alloc_zeros((m * 2 * f * 4) as u64, "mei.gu")?;
        let act_buf = ctx.alloc_zeros((m * f * 4) as u64, "mei.act")?;
        let mlp_out_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.mlp_out")?;
        let logits_buf = ctx.alloc_zeros((m * v * 4) as u64, "mei.logits")?;

        let dlogits_buf = ctx.alloc_zeros((m * v * 4) as u64, "mei.dlogits")?;
        let dx_cur = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_cur")?;
        let dx_tmp = ctx.alloc_zeros((m * d * 4) as u64, "mei.dx_tmp")?;
        let dact_buf = ctx.alloc_zeros((m * f * 4) as u64, "mei.dact")?;
        let dgu_buf = ctx.alloc_zeros((m * 2 * f * 4) as u64, "mei.dgu")?;
        let dq_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dq")?;
        let dk_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dk")?;
        let dv_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dv")?;
        let dctx_buf = ctx.alloc_zeros((m * d * 4) as u64, "mei.dctx")?;

        Ok(Self {
            cfg,
            ctx,
            shaders,
            optim,
            dummy,
            embed,
            pos,
            wq,
            wk,
            wv,
            wo,
            w1,
            w2,
            wq_q,
            wk_q,
            wv_q,
            wo_q,
            w1_q,
            w2_q,
            dembed,
            dpos,
            dwq,
            dwk,
            dwv,
            dwo,
            dw1,
            dw2,
            xs,
            xa,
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
            dact_buf,
            dgu_buf,
            dq_buf,
            dk_buf,
            dv_buf,
            dctx_buf,
            h_embed,
            h_pos,
            h_x: vec![0.0; m * d],
            h_xn: vec![0.0; m * d],
            h_inv_rms: vec![0.0; m],
            h_q: vec![0.0; m * d],
            h_k: vec![0.0; m * d],
            h_v: vec![0.0; m * d],
            h_probs: vec![0.0; cfg.batch_size * cfg.n_heads * t * t],
            h_ctx: vec![0.0; m * d],
            h_logits: vec![0.0; m * v],
            h_dx: vec![0.0; m * d],
            h_dx_in: vec![0.0; m * d],
            h_dq: vec![0.0; m * d],
            h_dk: vec![0.0; m * d],
            h_dv: vec![0.0; m * d],
            h_dembed: vec![0.0; v * d],
            h_dpos: vec![0.0; t * d],
        })
    }

    pub fn optim_state_bytes(&self) -> u64 {
        self.optim.state_bytes
    }

    pub fn param_count(&self) -> usize {
        let v = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let t = self.cfg.seq_len;
        v * d + t * d + 4 * d * d + 2 * f * d + d * f
    }

    /// Quantize all core linear weights via `t2_qat_quant.comp` on GPU (STE QAT).
    fn quantize_t2_qat(&mut self) -> Result<(), String> {
        let d = self.cfg.d_model as u32;
        let f = self.cfg.d_ff as u32;
        let cmd = self.ctx.cmd()?;
        cmd.begin(false)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &self.wq, &self.wq_q, d, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &self.wk, &self.wk_q, d, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &self.wv, &self.wv_q, d, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &self.wo, &self.wo_q, d, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &self.w1, &self.w1_q, 2 * f, d)?;
        record_t2_qat_quant(&cmd, &mut self.shaders, &self.w2, &self.w2_q, d, f)?;
        cmd.end()?;
        cmd.submit(true)?;
        Ok(())
    }

    /// Runs forward pass (saves only loop-boundary states `xs[l]` and `xa[l]`).
    fn forward_batch(&mut self, tokens: &[u16]) -> Result<(), String> {
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let t = self.cfg.seq_len;
        let b = self.cfg.batch_size;
        let m = self.cfg.m();

        // Refresh host view of embed & pos from device
        read_into(self.ctx, &self.embed, &mut self.h_embed)?;
        read_into(self.ctx, &self.pos, &mut self.h_pos)?;

        // Embed + Pos lookup
        for i in 0..m {
            let tok = tokens[i] as usize;
            let p_idx = i % t;
            let e_off = tok * d;
            let p_off = p_idx * d;
            let o_off = i * d;
            for c in 0..d {
                self.h_x[o_off + c] = self.h_embed[e_off + c] + self.h_pos[p_off + c];
            }
        }
        self.xs[0].write_slice(0, &self.h_x)?;

        // t2 STE QAT quantization on GPU
        self.quantize_t2_qat()?;

        // Looped core forward
        for l in 0..self.cfg.n_loops {
            // 1. RMSNorm xs[l] -> xn
            read_into(self.ctx, &self.xs[l], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            // 2. Q, K, V projections on GPU using t2 quantized weights
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wq_q, &self.xn_buf, &self.q_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wk_q, &self.xn_buf, &self.k_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wv_q, &self.xn_buf, &self.v_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            cmd.end()?;
            cmd.submit(true)?;

            read_into(self.ctx, &self.q_buf, &mut self.h_q)?;
            read_into(self.ctx, &self.k_buf, &mut self.h_k)?;
            read_into(self.ctx, &self.v_buf, &mut self.h_v)?;

            // 3. Causal Multi-Head Self-Attention
            causal_attn_fwd(
                &self.h_q,
                &self.h_k,
                &self.h_v,
                &mut self.h_ctx,
                &mut self.h_probs,
                b,
                t,
                self.cfg.n_heads,
                self.cfg.head_dim(),
            );
            self.ctx_buf.write_slice(0, &self.h_ctx)?;

            // 4. Output projection + residual: xa[l] = xs[l] + ctx @ Wo^T
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wo_q, &self.ctx_buf, &self.xa[l], &self.dummy, m as u32, d as u32, d as u32)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.xs[l], &self.xa[l], (m * d) as u32, 1.0)?;
            cmd.end()?;
            cmd.submit(true)?;

            // 5. RMSNorm xa[l] -> xn
            read_into(self.ctx, &self.xa[l], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            // 6. SwiGLU MLP + residual on GPU: xs[l+1] = xa[l] + swiglu(xn @ W1^T) @ W2^T
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.w1_q, &self.xn_buf, &self.gu_buf, &self.dummy, m as u32, (2 * f) as u32, d as u32)?;
            cmd.barrier()?;
            record_swiglu(&cmd, &mut self.shaders, &self.gu_buf, &self.act_buf, m as u32, f as u32)?;
            cmd.barrier()?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.w2_q, &self.act_buf, &self.xs[l + 1], &self.dummy, m as u32, d as u32, f as u32)?;
            cmd.barrier()?;
            record_axpy(&cmd, &mut self.shaders, &self.xa[l], &self.xs[l + 1], (m * d) as u32, 1.0)?;
            cmd.end()?;
            cmd.submit(true)?;
        }

        // Final RMSNorm + Tied LM head on GPU
        read_into(self.ctx, &self.xs[self.cfg.n_loops], &mut self.h_x)?;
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

    /// Evaluates loss & top-1 accuracy on a packed shard without updating weights.
    pub fn evaluate_shard(&mut self, shard: &PackedShard, max_batches: usize) -> Result<(f64, f64, usize), String> {
        let b = self.cfg.batch_size;
        let t = self.cfg.seq_len;
        let m = self.cfg.m();
        let n_batches = (shard.num_seqs / b).min(max_batches).max(1);

        let mut sum_loss = 0.0f64;
        let mut sum_correct = 0.0f64;
        let mut total_active = 0usize;

        for bi in 0..n_batches {
            let start = bi * m;
            let toks = &shard.tokens[start..start + m];
            let masks = &shard.masks[start..start + m];
            self.forward_batch(toks)?;
            let (loss, acc, active) = masked_softmax_ce_inplace(
                &mut self.h_logits,
                toks,
                masks,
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

        // Final RMSNorm backward (h_x and h_inv_rms still hold xs[n_loops] from end of forward)
        read_into(self.ctx, &self.dx_tmp, &mut self.h_dx_in)?;
        rmsnorm_bwd(&self.h_x, &self.h_inv_rms, &self.h_dx_in, &mut self.h_dx, m, d, false);
        self.dx_cur.write_slice(0, &self.h_dx)?;

        // 4. Looped Core checkpointed backward
        for l in (0..self.cfg.n_loops).rev() {
            let accum = l < self.cfg.n_loops - 1;

            // --- MLP backward (recompute xn, gu, act from saved boundary xa[l]) ---
            read_into(self.ctx, &self.xa[l], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.w1_q, &self.xn_buf, &self.gu_buf, &self.dummy, m as u32, (2 * f) as u32, d as u32)?;
            cmd.barrier()?;
            record_swiglu(&cmd, &mut self.shaders, &self.gu_buf, &self.act_buf, m as u32, f as u32)?;
            cmd.barrier()?;
            // dW2 += dx_cur^T @ act
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dx_cur, &self.act_buf, &self.dw2, m as u32, d as u32, f as u32, accum)?;
            // dact = dx_cur @ W2_q
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dx_cur, &self.w2_q, &self.dact_buf, m as u32, d as u32, f as u32)?;
            cmd.barrier()?;
            // dgu = swiglu_bw(gu, dact)
            record_swiglu_bw(&cmd, &mut self.shaders, &self.gu_buf, &self.dact_buf, &self.dgu_buf, m as u32, f as u32)?;
            cmd.barrier()?;
            // dW1 += dgu^T @ xn
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dgu_buf, &self.xn_buf, &self.dw1, m as u32, (2 * f) as u32, d as u32, accum)?;
            // dx_tmp = dgu @ W1_q
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dgu_buf, &self.w1_q, &self.dx_tmp, m as u32, (2 * f) as u32, d as u32)?;
            cmd.end()?;
            cmd.submit(true)?;

            // RMSNorm backward + residual add into dx_cur
            read_into(self.ctx, &self.dx_tmp, &mut self.h_dx_in)?;
            read_into(self.ctx, &self.dx_cur, &mut self.h_dx)?;
            rmsnorm_bwd(&self.h_x, &self.h_inv_rms, &self.h_dx_in, &mut self.h_dx, m, d, true);
            self.dx_cur.write_slice(0, &self.h_dx)?;

            // --- Attention backward (recompute xn, Q, K, V, probs, ctx from saved boundary xs[l]) ---
            read_into(self.ctx, &self.xs[l], &mut self.h_x)?;
            rmsnorm_fwd(&self.h_x, &mut self.h_xn, &mut self.h_inv_rms, m, d);
            self.xn_buf.write_slice(0, &self.h_xn)?;

            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wq_q, &self.xn_buf, &self.q_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wk_q, &self.xn_buf, &self.k_buf, &self.dummy, m as u32, d as u32, d as u32)?;
            record_gemm_f32(&cmd, &mut self.shaders, &self.wv_q, &self.xn_buf, &self.v_buf, &self.dummy, m as u32, d as u32, d as u32)?;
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
                self.cfg.head_dim(),
            );
            self.ctx_buf.write_slice(0, &self.h_ctx)?;

            // Wo backward on GPU
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dx_cur, &self.ctx_buf, &self.dwo, m as u32, d as u32, d as u32, accum)?;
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
                self.cfg.head_dim(),
            );
            self.dq_buf.write_slice(0, &self.h_dq)?;
            self.dk_buf.write_slice(0, &self.h_dk)?;
            self.dv_buf.write_slice(0, &self.h_dv)?;

            // Q, K, V projection backward on GPU
            let cmd = self.ctx.cmd()?;
            cmd.begin(false)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dq_buf, &self.xn_buf, &self.dwq, m as u32, d as u32, d as u32, accum)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dk_buf, &self.xn_buf, &self.dwk, m as u32, d as u32, d as u32, accum)?;
            record_gemm_bw_dw(&cmd, &mut self.shaders, &self.dv_buf, &self.xn_buf, &self.dwv, m as u32, d as u32, d as u32, accum)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dq_buf, &self.wq_q, &self.dx_tmp, m as u32, d as u32, d as u32)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dk_buf, &self.wk_q, &self.attn_out_buf, m as u32, d as u32, d as u32)?;
            record_gemm_bw_dx(&cmd, &mut self.shaders, &self.dv_buf, &self.wv_q, &self.mlp_out_buf, m as u32, d as u32, d as u32)?;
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
            self.dx_cur.write_slice(0, &self.h_dx)?;
        }

        // 5. Embed & Pos scatter-add gradient
        read_into(self.ctx, &self.dembed, &mut self.h_dembed)?;
        self.h_dpos.fill(0.0);
        for i in 0..m {
            let tok = tokens[i] as usize;
            let p_idx = i % t;
            let e_off = tok * d;
            let p_off = p_idx * d;
            let g_off = i * d;
            for c in 0..d {
                let g = self.h_dx[g_off + c];
                self.h_dembed[e_off + c] += g;
                self.h_dpos[p_off + c] += g;
            }
        }
        self.dembed.write_slice(0, &self.h_dembed)?;
        self.dpos.write_slice(0, &self.h_dpos)?;

        // 6. DeviceSlimOptim (8-bit 1-moment Lion) in-place GPU parameter update
        let params: [&VkBuf<'a>; 8] = [
            &self.embed, &self.pos, &self.wq, &self.wk, &self.wv, &self.wo, &self.w1, &self.w2,
        ];
        let grads: [&VkBuf<'a>; 8] = [
            &self.dembed, &self.dpos, &self.dwq, &self.dwk, &self.dwv, &self.dwo, &self.dw1, &self.dw2,
        ];
        let grad_norm = self.optim.step(&mut self.shaders, &params, &grads, lr, clip)?;

        Ok(StepMetrics {
            loss,
            acc,
            active_tokens: active,
            grad_norm,
        })
    }

    /// Exports trained weights into a 128-byte aligned `MEI1` binary cartridge.
    pub fn export_mei_cartridge(&self, trie: &CompactTrie) -> Result<Vec<u8>, String> {
        let v = self.cfg.vocab_size;
        let d = self.cfg.d_model;
        let f = self.cfg.d_ff;
        let t = self.cfg.seq_len;

        let embed_f32: Vec<f32> = self.embed.read_vec(0, v * d)?;
        let pos_f32: Vec<f32> = self.pos.read_vec(0, t * d)?;
        let wq_f32: Vec<f32> = self.wq.read_vec(0, d * d)?;
        let wk_f32: Vec<f32> = self.wk.read_vec(0, d * d)?;
        let wv_f32: Vec<f32> = self.wv.read_vec(0, d * d)?;
        let wo_f32: Vec<f32> = self.wo.read_vec(0, d * d)?;
        let w1_f32: Vec<f32> = self.w1.read_vec(0, 2 * f * d)?;
        let w2_f32: Vec<f32> = self.w2.read_vec(0, d * f)?;

        // Section 0: CompactTrie
        let trie_bytes = trie.to_bytes();

        // Section 1: Tied Q8 Embedding (q: i8[V, D], scales: u16[V, D/32])
        let (eq, esc, _kp) = quant_q8(&embed_f32, v, d);
        let mut q8_embed_bytes = Vec::with_capacity(eq.len() + esc.len() * 2);
        for &q in &eq {
            q8_embed_bytes.push(q as u8);
        }
        for &s in &esc {
            q8_embed_bytes.extend_from_slice(&s.to_le_bytes());
        }

        // Section 2: Positional Embeddings (f32 little-endian)
        let mut prelude_bytes = Vec::with_capacity(pos_f32.len() * 4);
        for &val in &pos_f32 {
            prelude_bytes.extend_from_slice(&val.to_le_bytes());
        }

        // Section 3: Core t2 packed weights (wq, wk, wv, wo, w1, w2)
        let mut core_t2_bytes = Vec::new();
        for (w, n, k) in [
            (&wq_f32, d, d),
            (&wk_f32, d, d),
            (&wv_f32, d, d),
            (&wo_f32, d, d),
            (&w1_f32, 2 * f, d),
            (&w2_f32, d, f),
        ] {
            let (codes, sc, kp) = quant_t2(w, n, k);
            let packed = pack_t2_gemm(&codes, n, kp);
            core_t2_bytes.extend_from_slice(&packed);
            for &s in &sc {
                core_t2_bytes.extend_from_slice(&s.to_le_bytes());
            }
        }

        // Section 5: RMSNorm unit scales
        let mut rms_bytes = Vec::with_capacity(d * 4);
        for _ in 0..d {
            rms_bytes.extend_from_slice(&1.0f32.to_le_bytes());
        }

        let mei_cfg = self.cfg.to_mei_config();
        Ok(write_cartridge(
            &mei_cfg,
            &[
                (SectionId::Trie, &trie_bytes),
                (SectionId::TiedQ8Embed, &q8_embed_bytes),
                (SectionId::PreludeT2, &prelude_bytes),
                (SectionId::CoreT2, &core_t2_bytes),
                (SectionId::RmsNormF32, &rms_bytes),
            ],
        ))
    }
}

/// Loads a `MEI1` cartridge exported by [`LoopedT2Trainer::export_mei_cartridge`] and runs
/// greedy autoregressive generation to verify round-trip fidelity.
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
    let dh = cfg.head_dim as usize;
    let n_loops = cfg.default_loops as usize;
    let max_t = cfg.context_window as usize;

    // Dequantize Q8 tied embedding
    let q8_sec = cart
        .section(SectionId::TiedQ8Embed)
        .ok_or("missing TiedQ8Embed section")?;
    let nb_q8 = d / Q8_BLOCK;
    let q_len = v * d;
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

    // Load positional embeddings
    let pos_sec = cart
        .section(SectionId::PreludeT2)
        .ok_or("missing PreludeT2 (pos) section")?;
    let mut pos = vec![0.0f32; max_t * d];
    for i in 0..(max_t * d) {
        let off = i * 4;
        pos[i] = f32::from_le_bytes(pos_sec[off..off + 4].try_into().unwrap());
    }

    // Dequantize Core t2 weights
    let core_sec = cart
        .section(SectionId::CoreT2)
        .ok_or("missing CoreT2 section")?;
    let mut cursor = 0usize;
    let mut read_t2 = |n: usize, k: usize| -> Vec<f32> {
        let nb = k / T2_BLOCK;
        let packed_len = n * nb * 32;
        let sc_len = n * nb * 2;
        let packed = &core_sec[cursor..cursor + packed_len];
        let sc_bytes = &core_sec[cursor + packed_len..cursor + packed_len + sc_len];
        cursor += packed_len + sc_len;

        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            for blk in 0..nb {
                let s_off = (r * nb + blk) * 2;
                let scale = f16_to_f32(u16::from_le_bytes([sc_bytes[s_off], sc_bytes[s_off + 1]]));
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

    let wq = read_t2(d, d);
    let wk = read_t2(d, d);
    let wv = read_t2(d, d);
    let wo = read_t2(d, d);
    let w1 = read_t2(2 * f, d);
    let w2 = read_t2(d, f);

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

    let mut seq: Vec<u16> = prompt_tokens.to_vec();
    let mut generated = Vec::new();
    for _ in 0..max_new_tokens {
        if seq.len() >= max_t {
            break;
        }
        let t_cur = seq.len();
        let mut x = vec![0.0f32; t_cur * d];
        for ti in 0..t_cur {
            let tok = seq[ti] as usize;
            for c in 0..d {
                x[ti * d + c] = embed[tok * d + c] + pos[ti * d + c];
            }
        }
        let mut xn = vec![0.0f32; t_cur * d];
        let mut inv = vec![0.0f32; t_cur];
        let mut probs = vec![0.0f32; h * t_cur * t_cur];
        let mut ctx = vec![0.0f32; t_cur * d];

        for _ in 0..n_loops {
            rmsnorm_fwd(&x, &mut xn, &mut inv, t_cur, d);
            let q = matmul(&xn, &wq, t_cur, d, d);
            let k = matmul(&xn, &wk, t_cur, d, d);
            let vv = matmul(&xn, &wv, t_cur, d, d);
            causal_attn_fwd(&q, &k, &vv, &mut ctx, &mut probs, 1, t_cur, h, dh);
            let ao = matmul(&ctx, &wo, t_cur, d, d);
            for i in 0..x.len() {
                x[i] += ao[i];
            }
            rmsnorm_fwd(&x, &mut xn, &mut inv, t_cur, d);
            let gu = matmul(&xn, &w1, t_cur, 2 * f, d);
            let mut act = vec![0.0f32; t_cur * f];
            for r in 0..t_cur {
                for c in 0..f {
                    let g = gu[r * 2 * f + c];
                    let u = gu[r * 2 * f + f + c];
                    let silu = g / (1.0 + (-g).exp());
                    act[r * f + c] = silu * u;
                }
            }
            let mo = matmul(&act, &w2, t_cur, d, f);
            for i in 0..x.len() {
                x[i] += mo[i];
            }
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
    fn trainer_smoke_loss_drops_and_mei_roundtrip() {
        let ctx = VkCtx::new(0, 0, true).expect("Vulkan context");
        let cfg = TrainConfig::compact_specialist();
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
        let gen_toks = roundtrip_generate_from_mei(&blob, &shard.tokens[..16], 8)
            .expect("roundtrip generate");
        assert!(!gen_toks.is_empty());
    }
}
