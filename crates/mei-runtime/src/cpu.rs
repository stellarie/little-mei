//! Native CPU looped `t2` + `q8` runtime over `little_gemm` (AVX2+FMA, OpenMP).
//!
//! Zero per-token heap allocations: all activation scratch, pre-quantized int8 buffers,
//! and Q8 ring-buffer KV caches are preallocated once at construction.

use little_vk::pack::f16_to_f32;

use crate::ffi;
use crate::model::{t2_kp, LayerWeights, MeiModel, Q8MatrixView, T2MatrixView};

/// Ring-buffer Q8 KV cache per effective layer, supporting wraparound at `context_window`.
pub struct KvCache {
    pub n_layers: usize,
    pub max_batch: usize,
    pub window: usize,
    pub kv_dim: usize,
    /// `[layer][batch][pos][kv_dim]` int8
    k_q: Vec<i8>,
    /// `[layer][batch][pos]` f32 per-row scale
    k_s: Vec<f32>,
    /// `[layer][batch][pos][kv_dim]` int8
    v_q: Vec<i8>,
    /// `[layer][batch][pos]` f32 per-row scale
    v_s: Vec<f32>,
    /// Current logical token position per batch stream (monotonically increasing; wraps via `% window`).
    pub pos: Vec<usize>,
}

impl KvCache {
    pub fn new(n_layers: usize, max_batch: usize, window: usize, kv_dim: usize) -> Self {
        let total_slots = n_layers * max_batch * window;
        Self {
            n_layers,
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

    pub fn reset(&mut self) {
        self.pos.fill(0);
    }

    #[inline]
    fn slot_index(&self, layer: usize, b: usize, slot: usize) -> usize {
        ((layer * self.max_batch + b) * self.window) + slot
    }

    #[inline]
    pub fn write_kv(&mut self, layer: usize, b: usize, k_row: &[f32], v_row: &[f32]) {
        let pos = self.pos[b];
        self.write_kv_at(layer, b, pos, k_row, v_row);
    }

    #[inline]
    pub fn write_kv_at(
        &mut self,
        layer: usize,
        b: usize,
        pos: usize,
        k_row: &[f32],
        v_row: &[f32],
    ) {
        let slot = pos % self.window;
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

    pub fn advance(&mut self, batch: usize) {
        for b in 0..batch {
            self.pos[b] += 1;
        }
    }
}

/// Preallocated scratch buffers for zero-allocation forward passes.
pub struct CpuScratch {
    pub max_batch: usize,
    pub d: usize,
    pub f: usize,
    pub kv_dim: usize,
    pub vocab: usize,
    pub x: Vec<f32>,
    pub x_orig: Vec<f32>,
    pub h: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub logits: Vec<f32>,
    pub xq: Vec<i8>,
    pub xs: Vec<f32>,
    pub bsum: Vec<i32>,
    pub scores: Vec<f32>,
}

impl CpuScratch {
    pub fn new(model: &MeiModel<'_>, max_batch: usize) -> Self {
        let cfg = &model.config;
        let d = cfg.d_model as usize;
        let f = cfg.d_ff as usize;
        let kv_dim = (cfg.n_kv_heads as usize) * (cfg.head_dim as usize);
        let vocab = cfg.vocab_size as usize;
        let max_k = t2_kp(d.max(f));
        Self {
            max_batch,
            d,
            f,
            kv_dim,
            vocab,
            x: vec![0.0; max_batch * d],
            x_orig: vec![0.0; max_batch * d],
            h: vec![0.0; max_batch * d],
            q: vec![0.0; max_batch * d],
            k: vec![0.0; max_batch * kv_dim],
            v: vec![0.0; max_batch * kv_dim],
            attn_out: vec![0.0; max_batch * d],
            proj_out: vec![0.0; max_batch * d],
            gate: vec![0.0; max_batch * f],
            up: vec![0.0; max_batch * f],
            logits: vec![0.0; max_batch * vocab],
            xq: vec![0i8; max_batch * max_k],
            xs: vec![0.0; max_batch],
            bsum: vec![0i32; max_batch * (max_k / 128)],
            scores: vec![0.0; cfg.context_window as usize],
        }
    }
}

/// Maximum tokens processed per batched prefill chunk so temporary scratch stays small
/// (`~5.7 MiB` on 212M) and `PeakWorkingSetSize` remains well below 90 MiB.
const PREFILL_MAX_CHUNK: usize = 64;

/// Temporary activation scratch for chunked batched prompt prefill (stream 0).
struct PrefillScratch {
    x: Vec<f32>,
    x_orig: Vec<f32>,
    h: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    xq: Vec<i8>,
    xs: Vec<f32>,
    bsum: Vec<i32>,
}

impl PrefillScratch {
    fn new(model: &MeiModel<'_>, max_chunk: usize) -> Self {
        let cfg = &model.config;
        let d = cfg.d_model as usize;
        let f = cfg.d_ff as usize;
        let kv_dim = (cfg.n_kv_heads as usize) * (cfg.head_dim as usize);
        let max_k = t2_kp(d.max(f));
        Self {
            x: vec![0.0; max_chunk * d],
            x_orig: vec![0.0; max_chunk * d],
            h: vec![0.0; max_chunk * d],
            q: vec![0.0; max_chunk * d],
            k: vec![0.0; max_chunk * kv_dim],
            v: vec![0.0; max_chunk * kv_dim],
            attn_out: vec![0.0; max_chunk * d],
            proj_out: vec![0.0; max_chunk * d],
            gate: vec![0.0; max_chunk * f],
            up: vec![0.0; max_chunk * f],
            xq: vec![0i8; max_chunk * max_k],
            xs: vec![0.0; max_chunk],
            bsum: vec![0i32; max_chunk * (max_k / 128)],
        }
    }
}

pub struct CpuRuntime<'a> {
    pub model: &'a MeiModel<'a>,
    pub kv: KvCache,
    pub scratch: CpuScratch,
    pub loops: usize,
    pub max_threads: i32,
}

#[inline]
fn choose_threads(m: usize, n: usize, k: usize, max_threads: i32) -> i32 {
    // Tune thread count per shape: t=1 for small/narrow projections to avoid OpenMP fork-join overhead,
    // t=4 (capped by max_threads) for larger FFN / batched GEMMs.
    let work = m * n * k;
    if work < 262_144 {
        1
    } else if work < 2_097_152 {
        max_threads.min(2)
    } else {
        max_threads.min(4)
    }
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

#[inline]
fn rmsnorm_rows(x: &[f32], w: &[f32], out: &mut [f32], batch: usize, d: usize) {
    let eps = 1e-5f32;
    for b in 0..batch {
        let xr = &x[b * d..(b + 1) * d];
        let or = &mut out[b * d..(b + 1) * d];
        let mut ss = 0.0f32;
        for &v in xr {
            ss += v * v;
        }
        let inv = 1.0 / (ss / d as f32 + eps).sqrt();
        for i in 0..d {
            or[i] = xr[i] * inv * w[i];
        }
    }
}

#[inline]
fn embed_lookup_q8(embed: &Q8MatrixView<'_>, tokens: &[u32], out: &mut [f32]) {
    let d = embed.k;
    let kp = crate::model::q8_kp(d);
    let nb = kp / 32;
    for (b, &tok) in tokens.iter().enumerate() {
        let row = (tok as usize) % embed.n;
        let q_row = &embed.wq[row * kp..row * kp + d];
        let s_row = &embed.scales[row * nb..(row + 1) * nb];
        let dst = &mut out[b * d..(b + 1) * d];
        for blk in 0..nb {
            let s = f16_to_f32(s_row[blk]);
            let start = blk * 32;
            let end = (start + 32).min(d);
            for i in start..end {
                dst[i] = (q_row[i] as f32) * s;
            }
        }
    }
}

#[inline]
fn t2_matvec_or_gemm_q(
    xq: &[i8],
    xs: &[f32],
    bsum: &[i32],
    m: usize,
    w: &T2MatrixView<'_>,
    y: &mut [f32],
    max_threads: i32,
) {
    let threads = choose_threads(m, w.n, w.k, max_threads);
    let rc = unsafe {
        ffi::little_t2_gemm_q(
            xq.as_ptr(),
            xs.as_ptr(),
            bsum.as_ptr(),
            m as i64,
            w.packed.as_ptr(),
            w.scales.as_ptr(),
            w.n as i64,
            w.k as i64,
            y.as_mut_ptr(),
            threads,
        )
    };
    debug_assert_eq!(rc, 0);
}

#[inline]
fn quantize_act(x: &[f32], m: usize, k: usize, xq: &mut [i8], xs: &mut [f32], bsum: &mut [i32]) {
    unsafe {
        ffi::little_act_quantize(
            x.as_ptr(),
            m as i64,
            k as i64,
            xq.as_mut_ptr(),
            xs.as_mut_ptr(),
            bsum.as_mut_ptr(),
            1,
        );
    }
}

impl<'a> CpuRuntime<'a> {
    pub fn new(model: &'a MeiModel<'a>, max_batch: usize, loops: usize) -> Self {
        let cfg = &model.config;
        let eff_layers = model.effective_layers(loops);
        let kv_dim = (cfg.n_kv_heads as usize) * (cfg.head_dim as usize);
        let max_threads = unsafe { ffi::little_max_threads().clamp(1, 8) };
        Self {
            model,
            kv: KvCache::new(eff_layers, max_batch, cfg.context_window as usize, kv_dim),
            scratch: CpuScratch::new(model, max_batch),
            loops,
            max_threads,
        }
    }

    pub fn from_parts(
        model: &'a MeiModel<'a>,
        kv: KvCache,
        scratch: CpuScratch,
        loops: usize,
        max_threads: i32,
    ) -> Self {
        Self {
            model,
            kv,
            scratch,
            loops,
            max_threads,
        }
    }

    pub fn into_parts(self) -> (KvCache, CpuScratch, usize, i32) {
        (self.kv, self.scratch, self.loops, self.max_threads)
    }

    fn run_layer(&mut self, layer: &LayerWeights<'a>, eff_idx: usize, batch: usize) {
        let d = self.scratch.d;
        let f = self.scratch.f;
        let kv_dim = self.scratch.kv_dim;
        let n_heads = self.model.config.n_heads as usize;
        let n_kv_heads = self.model.config.n_kv_heads as usize;
        let head_dim = self.model.config.head_dim as usize;
        let max_t = self.max_threads;

        // 1. Attn RMSNorm + single activation quantization reused for Q, K, V
        rmsnorm_rows(&self.scratch.x, layer.norm_attn, &mut self.scratch.h, batch, d);
        quantize_act(
            &self.scratch.h,
            batch,
            d,
            &mut self.scratch.xq,
            &mut self.scratch.xs,
            &mut self.scratch.bsum,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wq,
            &mut self.scratch.q,
            max_t,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wk,
            &mut self.scratch.k,
            max_t,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wv,
            &mut self.scratch.v,
            max_t,
        );

        // 2. Apply optional QK-Norm + RoPE to Q & K at `pos`, write K/V to ring-buffer Q8 KV cache, and compute GQA/MQA attention
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();
        let rope_theta = self.model.config.rope_theta();
        for b in 0..batch {
            let pos = self.kv.pos[b];
            if let Some(nq) = layer.norm_q {
                rmsnorm_heads_inplace(&mut self.scratch.q[b * d..(b + 1) * d], nq, n_heads, head_dim);
            }
            if let Some(nk) = layer.norm_k {
                rmsnorm_heads_inplace(&mut self.scratch.k[b * kv_dim..(b + 1) * kv_dim], nk, n_kv_heads, head_dim);
            }
            apply_rope_inplace(
                &mut self.scratch.q[b * d..(b + 1) * d],
                n_heads,
                head_dim,
                pos,
                rope_theta,
            );
            apply_rope_inplace(
                &mut self.scratch.k[b * kv_dim..(b + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                pos,
                rope_theta,
            );

            let k_row = &self.scratch.k[b * kv_dim..(b + 1) * kv_dim];
            let v_row = &self.scratch.v[b * kv_dim..(b + 1) * kv_dim];
            self.kv.write_kv(eff_idx, b, k_row, v_row);

            let valid_len = (self.kv.pos[b] + 1).min(self.kv.window);
            let q_b = &self.scratch.q[b * d..(b + 1) * d];
            let out_b = &mut self.scratch.attn_out[b * d..(b + 1) * d];
            out_b.fill(0.0);

            #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
            let use_avx2 =
                head_dim == 64 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
            #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
            let use_avx2 = false;

            for h_idx in 0..n_heads {
                let kv_h = h_idx * n_kv_heads / n_heads;
                let q_head = &q_b[h_idx * head_dim..(h_idx + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..valid_len {
                    let slot = t % self.kv.window;
                    let idx = self.kv.slot_index(eff_idx, b, slot);
                    let ks = self.kv.k_s[idx];
                    let k_base = idx * kv_dim + kv_h * head_dim;
                    let dot = if use_avx2 {
                        dot_f32_i8_64(q_head, &self.kv.k_q[k_base..k_base + 64])
                    } else {
                        let mut d_acc = 0.0f32;
                        for j in 0..head_dim {
                            d_acc += q_head[j] * (self.kv.k_q[k_base + j] as f32);
                        }
                        d_acc
                    };
                    let s = dot * ks * inv_sqrt_hd;
                    self.scratch.scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..valid_len {
                    let e = (self.scratch.scores[t] - max_s).exp();
                    self.scratch.scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-9);
                let out_head = &mut out_b[h_idx * head_dim..(h_idx + 1) * head_dim];
                for t in 0..valid_len {
                    let p = self.scratch.scores[t] * inv_sum;
                    let slot = t % self.kv.window;
                    let idx = self.kv.slot_index(eff_idx, b, slot);
                    let pv = p * self.kv.v_s[idx];
                    let v_base = idx * kv_dim + kv_h * head_dim;
                    if use_avx2 {
                        axpy_f32_i8_64(out_head, pv, &self.kv.v_q[v_base..v_base + 64]);
                    } else {
                        for j in 0..head_dim {
                            out_head[j] += pv * (self.kv.v_q[v_base + j] as f32);
                        }
                    }
                }
            }
        }

        // 3. Output projection Wo + residual add
        quantize_act(
            &self.scratch.attn_out,
            batch,
            d,
            &mut self.scratch.xq,
            &mut self.scratch.xs,
            &mut self.scratch.bsum,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wo,
            &mut self.scratch.proj_out,
            max_t,
        );
        for i in 0..batch * d {
            self.scratch.x[i] += self.scratch.proj_out[i];
        }

        // 4. FFN RMSNorm + single activation quantization reused for Gate & Up
        rmsnorm_rows(&self.scratch.x, layer.norm_ffn, &mut self.scratch.h, batch, d);
        quantize_act(
            &self.scratch.h,
            batch,
            d,
            &mut self.scratch.xq,
            &mut self.scratch.xs,
            &mut self.scratch.bsum,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wg,
            &mut self.scratch.gate,
            max_t,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wu,
            &mut self.scratch.up,
            max_t,
        );

        // 5. SwiGLU in-place into `gate`
        for i in 0..batch * f {
            let g = self.scratch.gate[i];
            let silu = g / (1.0 + (-g).exp());
            self.scratch.gate[i] = silu * self.scratch.up[i];
        }

        // 6. Down projection Wd + residual add
        quantize_act(
            &self.scratch.gate,
            batch,
            f,
            &mut self.scratch.xq,
            &mut self.scratch.xs,
            &mut self.scratch.bsum,
        );
        t2_matvec_or_gemm_q(
            &self.scratch.xq,
            &self.scratch.xs,
            &self.scratch.bsum,
            batch,
            &layer.wd,
            &mut self.scratch.proj_out,
            max_t,
        );
        for i in 0..batch * d {
            self.scratch.x[i] += self.scratch.proj_out[i];
        }
    }

    /// Runs one batched decode step for `tokens.len()` streams and returns the argmax next tokens.
    pub fn decode_step(&mut self, tokens: &[u32], out_tokens: &mut [u32]) {
        let batch = tokens.len();
        assert!(batch <= self.scratch.max_batch);
        assert_eq!(out_tokens.len(), batch);

        let d = self.scratch.d;
        let vocab = self.scratch.vocab;
        embed_lookup_q8(&self.model.embed_q8, tokens, &mut self.scratch.x[..batch * d]);

        let mut eff_idx = 0usize;
        for layer in &self.model.prelude {
            self.run_layer(layer, eff_idx, batch);
            eff_idx += 1;
        }

        // Save prelude output for loop injection
        self.scratch.x_orig[..batch * d].copy_from_slice(&self.scratch.x[..batch * d]);

        for lp in 0..self.loops {
            if lp > 0 {
                // Loop norm + residual injection
                let alpha = self.model.loop_alpha_val(lp);
                rmsnorm_rows(
                    &self.scratch.x,
                    self.model.loop_norm(lp),
                    &mut self.scratch.h,
                    batch,
                    d,
                );
                for i in 0..batch * d {
                    self.scratch.x[i] = self.scratch.h[i] + alpha * self.scratch.x_orig[i];
                }
            }
            for layer in &self.model.core {
                self.run_layer(layer, eff_idx, batch);
                eff_idx += 1;
            }
        }

        for layer in &self.model.coda {
            self.run_layer(layer, eff_idx, batch);
            eff_idx += 1;
        }

        // Final RMSNorm + tied Q8 LM head
        rmsnorm_rows(
            &self.scratch.x,
            self.model.norm_final,
            &mut self.scratch.h,
            batch,
            d,
        );
        let threads = choose_threads(batch, vocab, d, self.max_threads);
        let rc = if batch == 1 {
            unsafe {
                ffi::little_q8_gemv(
                    self.scratch.h.as_ptr(),
                    self.model.embed_q8.wq.as_ptr(),
                    self.model.embed_q8.scales.as_ptr(),
                    vocab as i64,
                    d as i64,
                    self.scratch.logits.as_mut_ptr(),
                    threads,
                )
            }
        } else {
            unsafe {
                ffi::little_q8_gemm(
                    self.scratch.h.as_ptr(),
                    batch as i64,
                    self.model.embed_q8.wq.as_ptr(),
                    self.model.embed_q8.scales.as_ptr(),
                    vocab as i64,
                    d as i64,
                    self.scratch.logits.as_mut_ptr(),
                    threads,
                )
            }
        };
        debug_assert_eq!(rc, 0);

        for b in 0..batch {
            let row = &self.scratch.logits[b * vocab..(b + 1) * vocab];
            let mut best_id = 0u32;
            let mut best_val = f32::NEG_INFINITY;
            for (i, &val) in row.iter().enumerate() {
                if val > best_val {
                    best_val = val;
                    best_id = i as u32;
                }
            }
            out_tokens[b] = best_id;
        }

        self.kv.advance(batch);
    }

    fn run_prefill_layer(
        &mut self,
        layer: &LayerWeights<'a>,
        eff_idx: usize,
        m: usize,
        start_pos: usize,
        ps: &mut PrefillScratch,
    ) {
        let d = self.scratch.d;
        let f = self.scratch.f;
        let kv_dim = self.scratch.kv_dim;
        let n_heads = self.model.config.n_heads as usize;
        let n_kv_heads = self.model.config.n_kv_heads as usize;
        let head_dim = self.model.config.head_dim as usize;
        let max_t = self.max_threads;

        // 1. Attn RMSNorm + single activation quantization reused for batched Q, K, V GEMMs
        rmsnorm_rows(&ps.x, layer.norm_attn, &mut ps.h, m, d);
        quantize_act(&ps.h, m, d, &mut ps.xq, &mut ps.xs, &mut ps.bsum);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wq, &mut ps.q, max_t);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wk, &mut ps.k, max_t);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wv, &mut ps.v, max_t);

        // 2. Per-token RoPE + sequential KV write + causal GQA/MQA attention over stream 0
        let inv_sqrt_hd = 1.0 / (head_dim as f32).sqrt();
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        let use_avx2 =
            head_dim == 64 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
        #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
        let use_avx2 = false;

        for s in 0..m {
            let pos = start_pos + s;
            let rope_theta = self.model.config.rope_theta();
            if let Some(nq) = layer.norm_q {
                rmsnorm_heads_inplace(&mut ps.q[s * d..(s + 1) * d], nq, n_heads, head_dim);
            }
            if let Some(nk) = layer.norm_k {
                rmsnorm_heads_inplace(&mut ps.k[s * kv_dim..(s + 1) * kv_dim], nk, n_kv_heads, head_dim);
            }
            apply_rope_inplace(&mut ps.q[s * d..(s + 1) * d], n_heads, head_dim, pos, rope_theta);
            apply_rope_inplace(
                &mut ps.k[s * kv_dim..(s + 1) * kv_dim],
                n_kv_heads,
                head_dim,
                pos,
                rope_theta,
            );

            let k_row = &ps.k[s * kv_dim..(s + 1) * kv_dim];
            let v_row = &ps.v[s * kv_dim..(s + 1) * kv_dim];
            self.kv.write_kv_at(eff_idx, 0, pos, k_row, v_row);

            let valid_len = (pos + 1).min(self.kv.window);
            let q_s = &ps.q[s * d..(s + 1) * d];
            let out_s = &mut ps.attn_out[s * d..(s + 1) * d];
            out_s.fill(0.0);

            for h_idx in 0..n_heads {
                let kv_h = h_idx * n_kv_heads / n_heads;
                let q_head = &q_s[h_idx * head_dim..(h_idx + 1) * head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..valid_len {
                    let slot = t % self.kv.window;
                    let idx = self.kv.slot_index(eff_idx, 0, slot);
                    let ks = self.kv.k_s[idx];
                    let k_base = idx * kv_dim + kv_h * head_dim;
                    let dot = if use_avx2 {
                        dot_f32_i8_64(q_head, &self.kv.k_q[k_base..k_base + 64])
                    } else {
                        let mut d_acc = 0.0f32;
                        for j in 0..head_dim {
                            d_acc += q_head[j] * (self.kv.k_q[k_base + j] as f32);
                        }
                        d_acc
                    };
                    let sc = dot * ks * inv_sqrt_hd;
                    self.scratch.scores[t] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..valid_len {
                    let e = (self.scratch.scores[t] - max_s).exp();
                    self.scratch.scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp.max(1e-9);
                let out_head = &mut out_s[h_idx * head_dim..(h_idx + 1) * head_dim];
                for t in 0..valid_len {
                    let p = self.scratch.scores[t] * inv_sum;
                    let slot = t % self.kv.window;
                    let idx = self.kv.slot_index(eff_idx, 0, slot);
                    let pv = p * self.kv.v_s[idx];
                    let v_base = idx * kv_dim + kv_h * head_dim;
                    if use_avx2 {
                        axpy_f32_i8_64(out_head, pv, &self.kv.v_q[v_base..v_base + 64]);
                    } else {
                        for j in 0..head_dim {
                            out_head[j] += pv * (self.kv.v_q[v_base + j] as f32);
                        }
                    }
                }
            }
        }

        // 3. Batched output projection Wo + residual add
        quantize_act(&ps.attn_out, m, d, &mut ps.xq, &mut ps.xs, &mut ps.bsum);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wo, &mut ps.proj_out, max_t);
        for i in 0..m * d {
            ps.x[i] += ps.proj_out[i];
        }

        // 4. FFN RMSNorm + single activation quantization reused for batched Gate & Up GEMMs
        rmsnorm_rows(&ps.x, layer.norm_ffn, &mut ps.h, m, d);
        quantize_act(&ps.h, m, d, &mut ps.xq, &mut ps.xs, &mut ps.bsum);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wg, &mut ps.gate, max_t);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wu, &mut ps.up, max_t);

        // 5. SwiGLU in-place into `gate`
        for i in 0..m * f {
            let g = ps.gate[i];
            let silu = g / (1.0 + (-g).exp());
            ps.gate[i] = silu * ps.up[i];
        }

        // 6. Batched down projection Wd + residual add
        quantize_act(&ps.gate, m, f, &mut ps.xq, &mut ps.xs, &mut ps.bsum);
        t2_matvec_or_gemm_q(&ps.xq, &ps.xs, &ps.bsum, m, &layer.wd, &mut ps.proj_out, max_t);
        for i in 0..m * d {
            ps.x[i] += ps.proj_out[i];
        }
    }

    /// Runs chunked batched GEMM prefill over a prompt for stream 0.
    pub fn prefill(&mut self, prompt: &[u32]) -> u32 {
        if prompt.is_empty() {
            return 0;
        }
        if prompt.len() == 1 {
            let mut next = [0u32; 1];
            self.decode_step(prompt, &mut next);
            return next[0];
        }

        let d = self.scratch.d;
        let vocab = self.scratch.vocab;
        let max_chunk = prompt.len().min(PREFILL_MAX_CHUNK);
        let mut ps = PrefillScratch::new(self.model, max_chunk);

        let mut offset = 0usize;
        while offset < prompt.len() {
            let m = (prompt.len() - offset).min(PREFILL_MAX_CHUNK);
            let chunk = &prompt[offset..offset + m];
            let start_pos = self.kv.pos[0];

            embed_lookup_q8(&self.model.embed_q8, chunk, &mut ps.x[..m * d]);

            let mut eff_idx = 0usize;
            for layer in &self.model.prelude {
                self.run_prefill_layer(layer, eff_idx, m, start_pos, &mut ps);
                eff_idx += 1;
            }

            ps.x_orig[..m * d].copy_from_slice(&ps.x[..m * d]);

            for lp in 0..self.loops {
                if lp > 0 {
                    let alpha = self.model.loop_alpha_val(lp);
                    rmsnorm_rows(&ps.x, self.model.loop_norm(lp), &mut ps.h, m, d);
                    for i in 0..m * d {
                        ps.x[i] = ps.h[i] + alpha * ps.x_orig[i];
                    }
                }
                for layer in &self.model.core {
                    self.run_prefill_layer(layer, eff_idx, m, start_pos, &mut ps);
                    eff_idx += 1;
                }
            }

            for layer in &self.model.coda {
                self.run_prefill_layer(layer, eff_idx, m, start_pos, &mut ps);
                eff_idx += 1;
            }

            self.kv.pos[0] += m;
            offset += m;

            if offset == prompt.len() {
                let last_x = &ps.x[(m - 1) * d..m * d];
                rmsnorm_rows(
                    last_x,
                    self.model.norm_final,
                    &mut self.scratch.h[..d],
                    1,
                    d,
                );
                let threads = choose_threads(1, vocab, d, self.max_threads);
                let rc = unsafe {
                    ffi::little_q8_gemv(
                        self.scratch.h.as_ptr(),
                        self.model.embed_q8.wq.as_ptr(),
                        self.model.embed_q8.scales.as_ptr(),
                        vocab as i64,
                        d as i64,
                        self.scratch.logits.as_mut_ptr(),
                        threads,
                    )
                };
                debug_assert_eq!(rc, 0);
            }
        }

        let row = &self.scratch.logits[..vocab];
        let mut best_id = 0u32;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &val) in row.iter().enumerate() {
            if val > best_val {
                best_val = val;
                best_id = i as u32;
            }
        }
        best_id
    }

    /// Returns the logits slice (`len == vocab`) from the most recent `decode_step` / `prefill` for stream 0.
    pub fn last_logits(&self) -> &[f32] {
        &self.scratch.logits[..self.scratch.vocab]
    }
}

/// Computes `sum_{j=0..64} q[j] * (k[j] as f32)` using AVX2+FMA when available, with scalar fallback.
#[inline]
pub(crate) fn dot_f32_i8_64(q: &[f32], k: &[i8]) -> f32 {
    debug_assert!(q.len() >= 64 && k.len() >= 64);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature check passed and slices have at least 64 elements.
            return unsafe { dot_f32_i8_64_avx2(q.as_ptr(), k.as_ptr()) };
        }
    }
    let mut dot = 0.0f32;
    for j in 0..64 {
        dot += q[j] * (k[j] as f32);
    }
    dot
}

/// Computes `out[j] += pv * (v[j] as f32)` for `j in 0..64` using AVX2+FMA when available, with scalar fallback.
#[inline]
pub(crate) fn axpy_f32_i8_64(out: &mut [f32], pv: f32, v: &[i8]) {
    debug_assert!(out.len() >= 64 && v.len() >= 64);
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            // SAFETY: CPU feature check passed and slices have at least 64 elements.
            unsafe { axpy_f32_i8_64_avx2(out.as_mut_ptr(), pv, v.as_ptr()) };
            return;
        }
    }
    for j in 0..64 {
        out[j] += pv * (v[j] as f32);
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_64_avx2(q: *const f32, k: *const i8) -> f32 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();

    let k0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k as *const __m128i)));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q), k0, acc0);

    let k1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(8) as *const __m128i)));
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(8)), k1, acc1);

    let k2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(16) as *const __m128i)));
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(16)), k2, acc2);

    let k3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(24) as *const __m128i)));
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(24)), k3, acc3);

    let k4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(32) as *const __m128i)));
    acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(32)), k4, acc0);

    let k5 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(40) as *const __m128i)));
    acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(40)), k5, acc1);

    let k6 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(48) as *const __m128i)));
    acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(48)), k6, acc2);

    let k7 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(k.add(56) as *const __m128i)));
    acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.add(56)), k7, acc3);

    let sum = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
    let hi = _mm256_extractf128_ps(sum, 1);
    let lo = _mm256_castps256_ps128(sum);
    let s4 = _mm_add_ps(lo, hi);
    let shuf = _mm_movehdup_ps(s4);
    let s2 = _mm_add_ps(s4, shuf);
    let shuf2 = _mm_movehl_ps(shuf, s2);
    let s1 = _mm_add_ss(s2, shuf2);
    _mm_cvtss_f32(s1)
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_i8_64_avx2(out: *mut f32, pv: f32, v: *const i8) {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let vpv = _mm256_set1_ps(pv);
    let mut i = 0usize;
    while i < 64 {
        let vv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
            v.add(i) as *const __m128i,
        )));
        let vo = _mm256_loadu_ps(out.add(i));
        _mm256_storeu_ps(out.add(i), _mm256_fmadd_ps(vpv, vv, vo));
        i += 8;
    }
}

#[cfg(test)]
mod simd_tests {
    use super::*;

    #[test]
    fn test_dot_and_axpy_f32_i8_64_matches_scalar() {
        let mut q = [0.0f32; 64];
        let mut k = [0i8; 64];
        let mut out_simd = [0.0f32; 64];
        let mut out_scalar = [0.0f32; 64];
        for i in 0..64 {
            q[i] = ((i as f32) - 31.5) * 0.125;
            k[i] = ((i as i32 * 5 - 120) % 127) as i8;
            out_simd[i] = (i as f32) * 0.05;
            out_scalar[i] = out_simd[i];
        }
        let expected_dot: f32 = (0..64).map(|i| q[i] * (k[i] as f32)).sum();
        let got_dot = dot_f32_i8_64(&q, &k);
        assert!(
            (got_dot - expected_dot).abs() < 1e-3,
            "dot mismatch: got {got_dot}, expected {expected_dot}"
        );

        let pv = 0.375f32;
        axpy_f32_i8_64(&mut out_simd, pv, &k);
        for i in 0..64 {
            out_scalar[i] += pv * (k[i] as f32);
            assert!(
                (out_simd[i] - out_scalar[i]).abs() < 1e-4,
                "axpy mismatch at {i}: got {}, expected {}",
                out_simd[i],
                out_scalar[i]
            );
        }
    }

    #[test]
    fn test_batched_prefill_matches_token_by_token() {
        use crate::model::{compact_4m_config, write_synthetic_cartridge};
        use std::fs;

        let cfg = compact_4m_config();
        let tmp_path = std::env::temp_dir().join("mei_runtime_test_batched_prefill.mei");
        write_synthetic_cartridge(&cfg, &tmp_path).expect("write synthetic cartridge");
        let bytes = fs::read(&tmp_path).expect("read synthetic cartridge");
        let _ = fs::remove_file(&tmp_path);

        let model = MeiModel::from_cartridge_bytes(&bytes).expect("parse synthetic model");
        let loops = cfg.default_loops as usize;

        // 70 tokens exercises multi-chunk prefill (64 + 6) and causal attention across chunks.
        let prompt: Vec<u32> = (0..70)
            .map(|i| ((i * 37 + 11) % (cfg.vocab_size as usize)) as u32)
            .collect();

        let mut rt_seq = CpuRuntime::new(&model, 1, loops);
        let mut seq_next = [0u32; 1];
        for &tok in &prompt {
            rt_seq.decode_step(&[tok], &mut seq_next);
        }

        let mut rt_batched = CpuRuntime::new(&model, 1, loops);
        let batched_next = rt_batched.prefill(&prompt);

        assert_eq!(rt_batched.kv.pos[0], rt_seq.kv.pos[0]);
        assert_eq!(batched_next, seq_next[0]);

        let seq_logits = rt_seq.last_logits();
        let batched_logits = rt_batched.last_logits();
        assert_eq!(seq_logits.len(), batched_logits.len());
        let mut max_diff = 0.0f32;
        for (a, b) in seq_logits.iter().zip(batched_logits.iter()) {
            let diff = (a - b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        assert!(
            max_diff < 1e-3,
            "batched prefill logits diverged from token-by-token: max_diff={max_diff}"
        );

        // Also verify one subsequent decode_step matches (validates Q8 KV cache equivalence).
        let mut seq_after = [0u32; 1];
        let mut batched_after = [0u32; 1];
        rt_seq.decode_step(&[seq_next[0]], &mut seq_after);
        rt_batched.decode_step(&[batched_next], &mut batched_after);
        assert_eq!(batched_after[0], seq_after[0]);
        let mut max_after_diff = 0.0f32;
        for (a, b) in rt_seq.last_logits().iter().zip(rt_batched.last_logits().iter()) {
            let diff = (a - b).abs();
            if diff > max_after_diff {
                max_after_diff = diff;
            }
        }
        assert!(
            max_after_diff < 1e-3,
            "post-prefill decode logits diverged: max_after_diff={max_after_diff}"
        );
    }
}
