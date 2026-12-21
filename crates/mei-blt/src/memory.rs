//! O(1) Hierarchical Memory:
//! - **L1**: Circular FP16 MQA KV cache over `2,048` latent patches (~8-10 KB raw text).
//! - **L2**: Bounded gated decaying summary state (`<= 1 MiB`).
//! - **L3**: Disk-backed key/fact store retrieved once per turn outside decode.

use crate::t2::{f16_to_f32, f32_to_f16};
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// L1: Circular FP16 MQA KV cache over latent patches.
///
/// Memory footprint is strictly O(1): `n_layers * capacity * head_dim * 2 (K+V) * 2 (FP16)` bytes.
/// For `n_layers = 8`, `capacity = 2048`, `head_dim = 64`: `4,194,304` bytes (`4 MiB`).
#[derive(Debug, Clone)]
pub struct L1CircularKvCache {
    pub n_layers: usize,
    pub capacity: usize,
    pub head_dim: usize,
    /// Next write slot in `[0, capacity)`.
    pub write_pos: usize,
    /// Total patches written (may exceed `capacity` after wraparound).
    pub total_written: u64,
    /// FP16 keys: `[n_layers, capacity, head_dim]`.
    pub k_fp16: Vec<u16>,
    /// FP16 values: `[n_layers, capacity, head_dim]`.
    pub v_fp16: Vec<u16>,
}

impl L1CircularKvCache {
    pub fn new(n_layers: usize, capacity: usize, head_dim: usize) -> Self {
        let len = n_layers * capacity * head_dim;
        Self {
            n_layers,
            capacity,
            head_dim,
            write_pos: 0,
            total_written: 0,
            k_fp16: vec![0u16; len],
            v_fp16: vec![0u16; len],
        }
    }

    /// Number of valid cached patches (`<= capacity`).
    pub fn active_len(&self) -> usize {
        (self.total_written as usize).min(self.capacity)
    }

    /// Constant byte footprint of the L1 cache.
    pub fn byte_size(&self) -> usize {
        (self.k_fp16.len() + self.v_fp16.len()) * 2
    }

    /// Write K and V for a single layer at the current ring slot.
    pub fn write_layer(&mut self, layer: usize, k: &[f32], v: &[f32]) {
        debug_assert!(layer < self.n_layers);
        debug_assert_eq!(k.len(), self.head_dim);
        debug_assert_eq!(v.len(), self.head_dim);

        let base = (layer * self.capacity + self.write_pos) * self.head_dim;
        for d in 0..self.head_dim {
            self.k_fp16[base + d] = f32_to_f16(k[d]);
            self.v_fp16[base + d] = f32_to_f16(v[d]);
        }
    }

    /// Advance the circular pointer after all layers have written the current patch.
    pub fn advance(&mut self) {
        self.write_pos = (self.write_pos + 1) % self.capacity;
        self.total_written += 1;
    }

    /// Read FP16 K/V at `(layer, slot)` into `k_out` / `v_out`.
    pub fn read_slot(&self, layer: usize, slot: usize, k_out: &mut [f32], v_out: &mut [f32]) {
        let base = (layer * self.capacity + (slot % self.capacity)) * self.head_dim;
        for d in 0..self.head_dim {
            k_out[d] = f16_to_f32(self.k_fp16[base + d]);
            v_out[d] = f16_to_f32(self.v_fp16[base + d]);
        }
    }
}

/// L2: Bounded gated decaying summary state (`<= 1 MiB`).
///
/// Maintains `n_slots` summary vectors of dimension `d_model` in FP16.
/// For `n_slots = 64`, `d_model = 1024`: `64 * 1024 * 2 = 131,072` bytes (`128 KiB <= 1 MiB`).
#[derive(Debug, Clone)]
pub struct L2DecayingSummary {
    pub n_slots: usize,
    pub d_model: usize,
    pub decay: f32,
    pub updates: u64,
    /// FP16 state: `[n_slots, d_model]`.
    pub state_fp16: Vec<u16>,
}

impl L2DecayingSummary {
    pub const MAX_BYTES: usize = 1024 * 1024; // 1 MiB hard cap

    pub fn new(n_slots: usize, d_model: usize, decay: f32) -> Self {
        let byte_size = n_slots * d_model * 2;
        assert!(
            byte_size <= Self::MAX_BYTES,
            "L2 summary state ({byte_size} B) exceeds 1 MiB cap"
        );
        Self {
            n_slots,
            d_model,
            decay: decay.clamp(0.0, 0.9999),
            updates: 0,
            state_fp16: vec![0u16; n_slots * d_model],
        }
    }

    pub fn byte_size(&self) -> usize {
        self.state_fp16.len() * 2
    }

    /// Gated decaying update into `slot = updates % n_slots`:
    /// `s_new = decay * s_old + gate * x`
    pub fn update(&mut self, x: &[f32], gate: f32) {
        debug_assert_eq!(x.len(), self.d_model);
        let slot = (self.updates as usize) % self.n_slots;
        let base = slot * self.d_model;
        let g = gate.clamp(0.0, 1.0);
        for d in 0..self.d_model {
            let old = f16_to_f32(self.state_fp16[base + d]);
            let next = self.decay * old + g * x[d];
            self.state_fp16[base + d] = f32_to_f16(next);
        }
        self.updates += 1;
    }

    /// Mean-pool all slots into `out` (`len == d_model`) for turn-level conditioning.
    pub fn read_summary(&self, out: &mut [f32]) {
        debug_assert_eq!(out.len(), self.d_model);
        out.fill(0.0);
        let inv = 1.0 / (self.n_slots as f32);
        for s in 0..self.n_slots {
            let base = s * self.d_model;
            for d in 0..self.d_model {
                out[d] += f16_to_f32(self.state_fp16[base + d]) * inv;
            }
        }
    }
}

/// L3: Disk-backed key/fact store retrieved once per turn outside decode.
#[derive(Debug, Clone)]
pub struct L3DiskFactStore {
    path: PathBuf,
    facts: HashMap<String, String>,
}

impl L3DiskFactStore {
    /// Open or create a disk-backed fact store at `path`.
    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut facts = HashMap::new();
        if path.exists() {
            let content = fs::read_to_string(&path)?;
            for line in content.lines() {
                if let Some((k, v)) = line.split_once('\t') {
                    facts.insert(k.to_string(), v.to_string());
                }
            }
        }
        Ok(Self { path, facts })
    }

    /// Insert or update a fact and flush to disk.
    pub fn put(&mut self, key: &str, value: &str) -> io::Result<()> {
        let clean_k = key.replace(['\t', '\n', '\r'], " ");
        let clean_v = value.replace(['\t', '\n', '\r'], " ");
        self.facts.insert(clean_k, clean_v);
        self.flush()
    }

    /// Retrieve matching facts once per turn (outside decode loop) by substring/token overlap.
    pub fn retrieve_for_turn(&self, query: &str, limit: usize) -> Vec<(String, String)> {
        let q_lower = query.to_ascii_lowercase();
        let mut hits: Vec<(String, String)> = self
            .facts
            .iter()
            .filter(|(k, v)| {
                let kl = k.to_ascii_lowercase();
                let vl = v.to_ascii_lowercase();
                q_lower.contains(&kl) || kl.contains(&q_lower) || vl.contains(&q_lower)
            })
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        hits.sort_by(|a, b| a.0.cmp(&b.0));
        hits.truncate(limit);
        hits
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.facts.get(key).map(|s| s.as_str())
    }

    fn flush(&self) -> io::Result<()> {
        if let Some(parent) = self.path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let mut lines: Vec<String> = self
            .facts
            .iter()
            .map(|(k, v)| format!("{k}\t{v}"))
            .collect();
        lines.sort();
        fs::write(&self.path, lines.join("\n"))
    }
}
