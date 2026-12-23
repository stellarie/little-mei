//! Zero-copy `MEI1` cartridge weight views and streaming synthetic cartridge builder.

use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::slice;

use mei_core::format::{
    MeiCartridgeRef, MeiConfig, MeiHeader, SectionEntry, SectionId, ALIGNMENT, FORMAT_VERSION,
    HEADER_SIZE, MAGIC, SECTION_ENTRY_SIZE,
};
use mei_core::trie::CompactTrie;

#[inline]
pub const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

#[inline]
pub const fn t2_kp(k: usize) -> usize {
    align_up(k, 128)
}

#[inline]
pub const fn q8_kp(k: usize) -> usize {
    align_up(k, 32)
}

/// Zero-copy view of a `little_gemm` packed ternary `t2` weight matrix `[N, K]`.
#[derive(Clone, Copy)]
pub struct T2MatrixView<'a> {
    pub packed: &'a [u8],
    pub scales: &'a [u16],
    pub n: usize,
    pub k: usize,
}

impl<'a> T2MatrixView<'a> {
    #[inline]
    pub const fn packed_bytes(n: usize, k: usize) -> usize {
        n * (t2_kp(k) / 4)
    }

    #[inline]
    pub const fn scale_bytes(n: usize, k: usize) -> usize {
        n * (t2_kp(k) / 128) * 2
    }

    #[inline]
    pub const fn total_bytes(n: usize, k: usize) -> usize {
        align_up(Self::packed_bytes(n, k), 16) + align_up(Self::scale_bytes(n, k), 16)
    }

    pub fn from_bytes(buf: &'a [u8], n: usize, k: usize) -> Result<(Self, &'a [u8]), String> {
        let p_bytes = Self::packed_bytes(n, k);
        let p_aligned = align_up(p_bytes, 16);
        let s_bytes = Self::scale_bytes(n, k);
        let s_aligned = align_up(s_bytes, 16);
        let need = p_aligned + s_aligned;
        if buf.len() < need {
            return Err(format!(
                "T2MatrixView[{n}x{k}] truncated: need {need} bytes, got {}",
                buf.len()
            ));
        }
        let packed = &buf[..p_bytes];
        let s_slice = &buf[p_aligned..p_aligned + s_bytes];
        if (s_slice.as_ptr() as usize) % 2 != 0 {
            return Err("T2MatrixView scales not 2-byte aligned".to_string());
        }
        let scales = unsafe { slice::from_raw_parts(s_slice.as_ptr() as *const u16, s_bytes / 2) };
        Ok((
            Self {
                packed,
                scales,
                n,
                k,
            },
            &buf[need..],
        ))
    }
}

/// Zero-copy view of a `little_gemm` `q8` weight matrix `[N, K]`.
#[derive(Clone, Copy)]
pub struct Q8MatrixView<'a> {
    pub wq: &'a [i8],
    pub scales: &'a [u16],
    pub n: usize,
    pub k: usize,
}

impl<'a> Q8MatrixView<'a> {
    #[inline]
    pub const fn wq_bytes(n: usize, k: usize) -> usize {
        n * q8_kp(k)
    }

    #[inline]
    pub const fn scale_bytes(n: usize, k: usize) -> usize {
        n * (q8_kp(k) / 32) * 2
    }

    #[inline]
    pub const fn total_bytes(n: usize, k: usize) -> usize {
        align_up(Self::wq_bytes(n, k), 16) + align_up(Self::scale_bytes(n, k), 16)
    }

    pub fn from_bytes(buf: &'a [u8], n: usize, k: usize) -> Result<(Self, &'a [u8]), String> {
        let w_bytes = Self::wq_bytes(n, k);
        let w_aligned = align_up(w_bytes, 16);
        let s_bytes = Self::scale_bytes(n, k);
        let s_aligned = align_up(s_bytes, 16);
        let need = w_aligned + s_aligned;
        if buf.len() < need {
            return Err(format!(
                "Q8MatrixView[{n}x{k}] truncated: need {need} bytes, got {}",
                buf.len()
            ));
        }
        let wq = unsafe { slice::from_raw_parts(buf.as_ptr() as *const i8, w_bytes) };
        let s_slice = &buf[w_aligned..w_aligned + s_bytes];
        if (s_slice.as_ptr() as usize) % 2 != 0 {
            return Err("Q8MatrixView scales not 2-byte aligned".to_string());
        }
        let scales = unsafe { slice::from_raw_parts(s_slice.as_ptr() as *const u16, s_bytes / 2) };
        Ok((Self { wq, scales, n, k }, &buf[need..]))
    }
}

/// Zero-copy weights for one transformer block (`t2` linear projections + `f32` RMSNorm).
#[derive(Clone, Copy)]
pub struct LayerWeights<'a> {
    pub wq: T2MatrixView<'a>,
    pub wk: T2MatrixView<'a>,
    pub wv: T2MatrixView<'a>,
    pub wo: T2MatrixView<'a>,
    pub wg: T2MatrixView<'a>,
    pub wu: T2MatrixView<'a>,
    pub wd: T2MatrixView<'a>,
    pub norm_attn: &'a [f32],
    pub norm_ffn: &'a [f32],
    pub norm_q: Option<&'a [f32]>,
    pub norm_k: Option<&'a [f32]>,
}

impl<'a> LayerWeights<'a> {
    pub const fn t2_bytes_per_layer(cfg: &MeiConfig) -> usize {
        let d = cfg.d_model as usize;
        let f = cfg.d_ff as usize;
        let kv_dim = (cfg.n_kv_heads as usize) * (cfg.head_dim as usize);
        T2MatrixView::total_bytes(d, d)
            + T2MatrixView::total_bytes(kv_dim, d)
            + T2MatrixView::total_bytes(kv_dim, d)
            + T2MatrixView::total_bytes(d, d)
            + T2MatrixView::total_bytes(f, d)
            + T2MatrixView::total_bytes(f, d)
            + T2MatrixView::total_bytes(d, f)
    }
}

/// Complete zero-copy view of a `MEI1` looped ternary model.
pub struct MeiModel<'a> {
    pub config: MeiConfig,
    pub embed_q8: Q8MatrixView<'a>,
    pub prelude: Vec<LayerWeights<'a>>,
    pub core: Vec<LayerWeights<'a>>,
    pub coda: Vec<LayerWeights<'a>>,
    pub norm_loop: &'a [f32],
    pub norm_loops: Vec<&'a [f32]>,
    pub loop_alpha: Option<&'a [f32]>,
    pub norm_final: &'a [f32],
}

impl<'a> MeiModel<'a> {
    #[inline]
    pub fn loop_norm(&self, lp: usize) -> &'a [f32] {
        self.norm_loops.get(lp).copied().unwrap_or(self.norm_loop)
    }

    #[inline]
    pub fn loop_alpha_val(&self, lp: usize) -> f32 {
        self.loop_alpha
            .and_then(|a| a.get(lp).copied())
            .unwrap_or(1.0)
    }
    /// Parses a `MEI1` byte slice (e.g. from `MmapFile`) into zero-copy weight views,
    /// validating all section CRC32 checksums.
    pub fn from_cartridge_bytes(data: &'a [u8]) -> Result<Self, String> {
        let cart = MeiCartridgeRef::parse(data).map_err(|e| e.to_string())?;
        Self::from_cartridge(cart)
    }

    /// Parses a `MEI1` byte slice into zero-copy weight views without re-verifying
    /// section CRC32 checksums (for fast per-turn / post-swap re-map).
    pub fn from_cartridge_bytes_unchecked(data: &'a [u8]) -> Result<Self, String> {
        let cart = MeiCartridgeRef::parse_unchecked(data).map_err(|e| e.to_string())?;
        Self::from_cartridge(cart)
    }

    fn from_cartridge(cart: MeiCartridgeRef<'a>) -> Result<Self, String> {
        let cfg = *cart.config();
        let d = cfg.d_model as usize;
        let f = cfg.d_ff as usize;
        let v = cfg.vocab_size as usize;
        let kv_dim = (cfg.n_kv_heads as usize) * (cfg.head_dim as usize);

        let embed_sec = cart
            .section(SectionId::TiedQ8Embed)
            .ok_or("missing TiedQ8Embed section")?;
        let (embed_q8, _) = Q8MatrixView::from_bytes(embed_sec, v, d)?;

        let rms_sec = cart
            .section(SectionId::RmsNormF32)
            .ok_or("missing RmsNormF32 section")?;
        if (rms_sec.as_ptr() as usize) % 4 != 0 {
            return Err("RmsNormF32 section not 4-byte aligned".to_string());
        }
        let rms_all =
            unsafe { slice::from_raw_parts(rms_sec.as_ptr() as *const f32, rms_sec.len() / 4) };
        let total_layers =
            cfg.n_prelude as usize + cfg.n_core as usize + cfg.n_coda as usize;
        let need_rms = (total_layers * 2 + 2) * d;
        if rms_all.len() < need_rms {
            return Err(format!(
                "RmsNormF32 too small: need {need_rms} floats, got {}",
                rms_all.len()
            ));
        }

        let mut rms_cursor = 0usize;
        let mut take_norm = || {
            let s = &rms_all[rms_cursor..rms_cursor + d];
            rms_cursor += d;
            s
        };

        let parse_layers = |sec_id: SectionId,
                            count: usize,
                            take_norm: &mut dyn FnMut() -> &'a [f32]|
         -> Result<Vec<LayerWeights<'a>>, String> {
            let mut cur = cart
                .section(sec_id)
                .ok_or_else(|| format!("missing section {sec_id:?}"))?;
            let mut layers = Vec::with_capacity(count);
            for _ in 0..count {
                let (wq, rest) = T2MatrixView::from_bytes(cur, d, d)?;
                let (wk, rest) = T2MatrixView::from_bytes(rest, kv_dim, d)?;
                let (wv, rest) = T2MatrixView::from_bytes(rest, kv_dim, d)?;
                let (wo, rest) = T2MatrixView::from_bytes(rest, d, d)?;
                let (wg, rest) = T2MatrixView::from_bytes(rest, f, d)?;
                let (wu, rest) = T2MatrixView::from_bytes(rest, f, d)?;
                let (wd, rest) = T2MatrixView::from_bytes(rest, d, f)?;
                cur = rest;
                layers.push(LayerWeights {
                    wq,
                    wk,
                    wv,
                    wo,
                    wg,
                    wu,
                    wd,
                    norm_attn: take_norm(),
                    norm_ffn: take_norm(),
                    norm_q: None,
                    norm_k: None,
                });
            }
            Ok(layers)
        };

        let mut prelude = parse_layers(SectionId::PreludeT2, cfg.n_prelude as usize, &mut take_norm)?;
        let mut core = parse_layers(SectionId::CoreT2, cfg.n_core as usize, &mut take_norm)?;
        let mut coda = parse_layers(SectionId::CodaT2, cfg.n_coda as usize, &mut take_norm)?;
        let norm_loop = take_norm();
        let norm_final = take_norm();

        let hd = cfg.head_dim as usize;
        let has_qk_norm = (cfg.flags & mei_core::format::MeiFlags::QK_NORM) != 0;
        let has_untied_loop_norms = (cfg.flags & mei_core::format::MeiFlags::UNTIED_LOOP_NORMS) != 0;
        let has_learned_loop_alpha = (cfg.flags & mei_core::format::MeiFlags::LEARNED_LOOP_ALPHA) != 0;

        if has_qk_norm {
            let need_qk = total_layers * 2 * hd;
            if rms_cursor + need_qk > rms_all.len() {
                return Err("RmsNormF32 too small for QK_NORM weights".to_string());
            }
            for layer in prelude.iter_mut().chain(core.iter_mut()).chain(coda.iter_mut()) {
                layer.norm_q = Some(&rms_all[rms_cursor..rms_cursor + hd]);
                rms_cursor += hd;
                layer.norm_k = Some(&rms_all[rms_cursor..rms_cursor + hd]);
                rms_cursor += hd;
            }
        }

        let mut norm_loops = Vec::new();
        if has_untied_loop_norms {
            let max_l = cfg.max_loops.max(1) as usize;
            let extra = max_l.saturating_sub(1);
            if rms_cursor + extra * d > rms_all.len() {
                return Err("RmsNormF32 too small for UNTIED_LOOP_NORMS weights".to_string());
            }
            norm_loops.push(norm_loop);
            for _ in 0..extra {
                norm_loops.push(&rms_all[rms_cursor..rms_cursor + d]);
                rms_cursor += d;
            }
        }

        let loop_alpha = if has_learned_loop_alpha {
            let max_l = cfg.max_loops.max(1) as usize;
            if rms_cursor + max_l > rms_all.len() {
                return Err("RmsNormF32 too small for LEARNED_LOOP_ALPHA weights".to_string());
            }
            let slice = &rms_all[rms_cursor..rms_cursor + max_l];
            Some(slice)
        } else {
            None
        };

        Ok(Self {
            config: cfg,
            embed_q8,
            prelude,
            core,
            coda,
            norm_loop,
            norm_loops,
            loop_alpha,
            norm_final,
        })
    }

    pub fn effective_layers(&self, loops: usize) -> usize {
        self.prelude.len() + self.core.len() * loops + self.coda.len()
    }
}

/// Compact ~4M draft/specialist configuration for ultra-fast CPU/GPU benchmarking.
pub const fn compact_4m_config() -> MeiConfig {
    MeiConfig {
        flags: mei_core::format::MeiFlags::LOOP_NORM | mei_core::format::MeiFlags::LOOP_INJECT,
        vocab_size: 2048,
        d_model: 256,
        d_ff: 768,
        n_heads: 4,
        n_kv_heads: 1,
        head_dim: 64,
        n_prelude: 1,
        n_core: 2,
        n_coda: 1,
        default_loops: 2,
        max_loops: 4,
        context_window: 1024,
        rope_theta_bits: 0,
    }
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

fn write_t2_synthetic<W: Write>(
    w: &mut W,
    crc: &mut Crc32Hasher,
    n: usize,
    k: usize,
    seed: u64,
) -> io::Result<()> {
    let p_bytes = T2MatrixView::packed_bytes(n, k);
    let p_aligned = align_up(p_bytes, 16);
    let s_bytes = T2MatrixView::scale_bytes(n, k);
    let s_aligned = align_up(s_bytes, 16);

    // Deterministic packed ternary pattern (codes in {0, 1, 2}, valid 2-bit codes: 0x55 = all 1s, 0x99 = mix)
    // Use 0x69 (codes 1,2,2,1) and 0x96 (codes 2,1,1,2) so weights are balanced {-1, 0, +1}.
    let mut chunk = [0u8; 4096];
    let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut rem = p_bytes;
    while rem > 0 {
        let take = rem.min(chunk.len());
        for b in &mut chunk[..take] {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let r = (state >> 32) as u32;
            // Pack 4 valid codes in {0, 1, 2}
            let c0 = (r % 3) as u8;
            let c1 = ((r >> 4) % 3) as u8;
            let c2 = ((r >> 8) % 3) as u8;
            let c3 = ((r >> 12) % 3) as u8;
            *b = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
        }
        w.write_all(&chunk[..take])?;
        crc.update(&chunk[..take]);
        rem -= take;
    }
    if p_aligned > p_bytes {
        let pad = [0u8; 16];
        let diff = p_aligned - p_bytes;
        w.write_all(&pad[..diff])?;
        crc.update(&pad[..diff]);
    }

    // fp16 scale = 0.0625 (0x2C00) so activations stay well-scaled without overflow
    let scale_le = 0x2C00u16.to_le_bytes();
    let mut s_rem = s_bytes;
    while s_rem > 0 {
        let take = s_rem.min(chunk.len());
        for pair in chunk[..take].chunks_exact_mut(2) {
            pair.copy_from_slice(&scale_le);
        }
        w.write_all(&chunk[..take])?;
        crc.update(&chunk[..take]);
        s_rem -= take;
    }
    if s_aligned > s_bytes {
        let pad = [0u8; 16];
        let diff = s_aligned - s_bytes;
        w.write_all(&pad[..diff])?;
        crc.update(&pad[..diff]);
    }
    Ok(())
}

fn write_q8_synthetic<W: Write>(
    w: &mut W,
    crc: &mut Crc32Hasher,
    n: usize,
    k: usize,
    seed: u64,
) -> io::Result<()> {
    let w_bytes = Q8MatrixView::wq_bytes(n, k);
    let w_aligned = align_up(w_bytes, 16);
    let s_bytes = Q8MatrixView::scale_bytes(n, k);
    let s_aligned = align_up(s_bytes, 16);

    let mut chunk = [0u8; 4096];
    let mut state = seed.wrapping_add(0x517C_C1B7_2722_0A95);
    let mut rem = w_bytes;
    while rem > 0 {
        let take = rem.min(chunk.len());
        for b in &mut chunk[..take] {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let val = (((state >> 48) % 65) as i8) - 32;
            *b = val as u8;
        }
        w.write_all(&chunk[..take])?;
        crc.update(&chunk[..take]);
        rem -= take;
    }
    if w_aligned > w_bytes {
        let pad = [0u8; 16];
        let diff = w_aligned - w_bytes;
        w.write_all(&pad[..diff])?;
        crc.update(&pad[..diff]);
    }

    // fp16 scale = 0.0078125 (0x2000)
    let scale_le = 0x2000u16.to_le_bytes();
    let mut s_rem = s_bytes;
    while s_rem > 0 {
        let take = s_rem.min(chunk.len());
        for pair in chunk[..take].chunks_exact_mut(2) {
            pair.copy_from_slice(&scale_le);
        }
        w.write_all(&chunk[..take])?;
        crc.update(&chunk[..take]);
        s_rem -= take;
    }
    if s_aligned > s_bytes {
        let pad = [0u8; 16];
        let diff = s_aligned - s_bytes;
        w.write_all(&pad[..diff])?;
        crc.update(&pad[..diff]);
    }
    Ok(())
}

/// Streams a valid, 128-byte aligned synthetic `MEI1` cartridge directly to disk
/// using O(1) RAM (~64 KB buffer) so building a 212.36M cartridge never spikes RSS.
pub fn write_synthetic_cartridge(cfg: &MeiConfig, path: &Path) -> io::Result<u64> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let trie_bytes = CompactTrie::p0_default().to_bytes();
    let d = cfg.d_model as usize;
    let f = cfg.d_ff as usize;
    let v = cfg.vocab_size as usize;
    let kv_dim = (cfg.n_kv_heads as usize) * (cfg.head_dim as usize);
    let layer_bytes = LayerWeights::t2_bytes_per_layer(cfg);
    let total_layers = cfg.n_prelude as usize + cfg.n_core as usize + cfg.n_coda as usize;

    let sec_lens: [(SectionId, usize); 6] = [
        (SectionId::Trie, trie_bytes.len()),
        (SectionId::TiedQ8Embed, Q8MatrixView::total_bytes(v, d)),
        (SectionId::PreludeT2, layer_bytes * cfg.n_prelude as usize),
        (SectionId::CoreT2, layer_bytes * cfg.n_core as usize),
        (SectionId::CodaT2, layer_bytes * cfg.n_coda as usize),
        (SectionId::RmsNormF32, (total_layers * 2 + 2) * d * 4),
    ];

    let table_raw_len = sec_lens.len() * SECTION_ENTRY_SIZE;
    let first_offset = align_up(HEADER_SIZE + table_raw_len, ALIGNMENT);

    let mut entries = Vec::with_capacity(sec_lens.len());
    let mut cur_offset = first_offset;
    for &(id, len) in &sec_lens {
        entries.push(SectionEntry {
            section_id: id as u32,
            offset: cur_offset as u64,
            byte_len: len as u64,
            checksum_crc32: 0,
        });
        cur_offset = align_up(cur_offset + len, ALIGNMENT);
    }
    let total_file_len = cur_offset as u64;

    let file = File::create(path)?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);

    // Reserve header + section table (will patch after streaming CRCs)
    w.write_all(&vec![0u8; first_offset])?;

    let pad_to_align = |w: &mut BufWriter<File>, written: usize| -> io::Result<()> {
        let aligned = align_up(written, ALIGNMENT);
        if aligned > written {
            let zeros = [0u8; ALIGNMENT];
            w.write_all(&zeros[..aligned - written])?;
        }
        Ok(())
    };

    // Section 0: Trie
    {
        let mut h = Crc32Hasher::new();
        w.write_all(&trie_bytes)?;
        h.update(&trie_bytes);
        entries[0].checksum_crc32 = h.finalize();
        pad_to_align(&mut w, trie_bytes.len())?;
    }

    // Section 1: TiedQ8Embed
    {
        let mut h = Crc32Hasher::new();
        write_q8_synthetic(&mut w, &mut h, v, d, 1)?;
        entries[1].checksum_crc32 = h.finalize();
        pad_to_align(&mut w, sec_lens[1].1)?;
    }

    // Sections 2, 3, 4: PreludeT2, CoreT2, CodaT2
    let counts = [
        (2usize, cfg.n_prelude as usize, 100u64),
        (3usize, cfg.n_core as usize, 200u64),
        (4usize, cfg.n_coda as usize, 300u64),
    ];
    for (idx, count, seed_base) in counts {
        let mut h = Crc32Hasher::new();
        for l in 0..count {
            let s = seed_base + (l as u64) * 10;
            write_t2_synthetic(&mut w, &mut h, d, d, s + 1)?;
            write_t2_synthetic(&mut w, &mut h, kv_dim, d, s + 2)?;
            write_t2_synthetic(&mut w, &mut h, kv_dim, d, s + 3)?;
            write_t2_synthetic(&mut w, &mut h, d, d, s + 4)?;
            write_t2_synthetic(&mut w, &mut h, f, d, s + 5)?;
            write_t2_synthetic(&mut w, &mut h, f, d, s + 6)?;
            write_t2_synthetic(&mut w, &mut h, d, f, s + 7)?;
        }
        entries[idx].checksum_crc32 = h.finalize();
        pad_to_align(&mut w, sec_lens[idx].1)?;
    }

    // Section 5: RmsNormF32 (all 1.0f32)
    {
        let mut h = Crc32Hasher::new();
        let one = 1.0f32.to_le_bytes();
        let n_floats = (total_layers * 2 + 2) * d;
        let mut chunk = [0u8; 4096];
        for p in chunk.chunks_exact_mut(4) {
            p.copy_from_slice(&one);
        }
        let mut rem = n_floats * 4;
        while rem > 0 {
            let take = rem.min(chunk.len());
            w.write_all(&chunk[..take])?;
            h.update(&chunk[..take]);
            rem -= take;
        }
        entries[5].checksum_crc32 = h.finalize();
        pad_to_align(&mut w, sec_lens[5].1)?;
    }

    w.flush()?;
    let mut file = w.into_inner().map_err(|e| e.into_error())?;

    // Seek back to 0 and write header + section table
    use std::io::Seek;
    file.seek(io::SeekFrom::Start(0))?;
    let header = MeiHeader {
        magic: MAGIC,
        version: FORMAT_VERSION,
        config: *cfg,
        section_count: entries.len() as u32,
        header_crc32: 0,
    };
    file.write_all(&header.to_bytes())?;
    for e in &entries {
        file.write_all(&e.to_bytes())?;
    }
    file.flush()?;
    Ok(total_file_len)
}
