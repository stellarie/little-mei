//! `MEI1` 128-byte aligned binary cartridge format for zero-copy `mmap` loading.
//!
//! Layout:
//! - `[0..128)`: Fixed 128-byte little-endian [`MeiHeader`] (`magic = "MEI1"`,
//!   `version = 1`, [`MeiConfig`], `section_count`, `header_crc32`).
//! - `[128..table_end)`: Section Table (`section_count * 32` bytes, padded to 128 B).
//! - Each section payload starts at a 128-byte aligned offset and is verified by IEEE CRC32.

use std::fmt;

pub const MAGIC: [u8; 4] = *b"MEI1";
pub const FORMAT_VERSION: u16 = 1;
pub const ALIGNMENT: usize = 128;
pub const HEADER_SIZE: usize = 128;
pub const SECTION_ENTRY_SIZE: usize = 32;

/// Feature flags stored in [`MeiConfig::flags`].
pub struct MeiFlags;

impl MeiFlags {
    pub const LOOP_NORM: u16 = 1 << 0;
    pub const LOOP_INJECT: u16 = 1 << 1;
    pub const Q8_KV_PROJ: u16 = 1 << 2;
    pub const Q8_KV_CACHE: u16 = 1 << 3;
    pub const QK_NORM: u16 = 1 << 4;
    pub const UNTIED_LOOP_NORMS: u16 = 1 << 5;
    pub const LEARNED_LOOP_ALPHA: u16 = 1 << 6;
}

/// Well-known section identifiers in a `MEI1` cartridge.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SectionId {
    Trie = 0,
    TiedQ8Embed = 1,
    PreludeT2 = 2,
    CoreT2 = 3,
    CodaT2 = 4,
    RmsNormF32 = 5,
}

impl SectionId {
    pub fn from_u32(v: u32) -> Option<Self> {
        match v {
            0 => Some(Self::Trie),
            1 => Some(Self::TiedQ8Embed),
            2 => Some(Self::PreludeT2),
            3 => Some(Self::CoreT2),
            4 => Some(Self::CodaT2),
            5 => Some(Self::RmsNormF32),
            _ => None,
        }
    }
}

/// Model and runtime configuration embedded in the 128-byte `MEI1` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeiConfig {
    pub flags: u16,
    pub vocab_size: u32,
    pub d_model: u32,
    pub d_ff: u32,
    pub n_heads: u16,
    pub n_kv_heads: u16,
    pub head_dim: u16,
    pub n_prelude: u8,
    pub n_core: u8,
    pub n_coda: u8,
    pub default_loops: u8,
    pub max_loops: u8,
    pub context_window: u32,
    /// Optional IEEE-754 `f32` bits for RoPE theta stored in header bytes `40..44`.
    /// `0` means default `10000.0` (100% backward-compatible with existing `212m` cartridges).
    pub rope_theta_bits: u32,
}

impl MeiConfig {
    /// Returns the effective RoPE base frequency (`10000.0` when `rope_theta_bits == 0`).
    #[inline]
    pub fn rope_theta(&self) -> f32 {
        if self.rope_theta_bits == 0 {
            10000.0
        } else {
            let v = f32::from_bits(self.rope_theta_bits);
            if v.is_finite() && v > 0.0 { v } else { 10000.0 }
        }
    }

    /// 18.75M POC looped `t2` configuration.
    pub const fn poc_18m() -> Self {
        Self {
            flags: MeiFlags::LOOP_NORM | MeiFlags::LOOP_INJECT,
            vocab_size: 2048,
            d_model: 512,
            d_ff: 1536,
            n_heads: 8,
            n_kv_heads: 1,
            head_dim: 64,
            n_prelude: 1,
            n_core: 4,
            n_coda: 1,
            default_loops: 2,
            max_loops: 4,
            context_window: 2048,
            rope_theta_bits: 0,
        }
    }

    /// 212.36M target looped `t2` configuration.
    pub const fn target_212m() -> Self {
        Self {
            flags: MeiFlags::LOOP_NORM | MeiFlags::LOOP_INJECT | MeiFlags::Q8_KV_CACHE,
            vocab_size: 2048,
            d_model: 1536,
            d_ff: 4608,
            n_heads: 24,
            n_kv_heads: 1,
            head_dim: 64,
            n_prelude: 1,
            n_core: 6,
            n_coda: 1,
            default_loops: 2,
            max_loops: 4,
            context_window: 2048,
            rope_theta_bits: 0,
        }
    }
}

/// Fixed 128-byte `MEI1` header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MeiHeader {
    pub magic: [u8; 4],
    pub version: u16,
    pub config: MeiConfig,
    pub section_count: u32,
    pub header_crc32: u32,
}

/// 32-byte section table entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SectionEntry {
    pub section_id: u32,
    pub offset: u64,
    pub byte_len: u64,
    pub checksum_crc32: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MeiError {
    BufferTooSmall { expected: usize, actual: usize },
    InvalidMagic([u8; 4]),
    UnsupportedVersion(u16),
    HeaderChecksumMismatch { expected: u32, actual: u32 },
    UnalignedSection { section_id: u32, offset: u64 },
    SectionOutOfBounds { section_id: u32, offset: u64, byte_len: u64, file_len: usize },
    SectionChecksumMismatch { section_id: u32, expected: u32, actual: u32 },
}

impl fmt::Display for MeiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BufferTooSmall { expected, actual } => {
                write!(f, "MEI1 buffer too small: need at least {expected} bytes, got {actual}")
            }
            Self::InvalidMagic(m) => write!(f, "invalid MEI1 magic: {m:?}"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported MEI1 version: {v}"),
            Self::HeaderChecksumMismatch { expected, actual } => {
                write!(f, "MEI1 header CRC32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}")
            }
            Self::UnalignedSection { section_id, offset } => {
                write!(f, "section {section_id} offset {offset} is not {ALIGNMENT}-byte aligned")
            }
            Self::SectionOutOfBounds {
                section_id,
                offset,
                byte_len,
                file_len,
            } => write!(
                f,
                "section {section_id} [{offset}..+{byte_len}] exceeds file length {file_len}"
            ),
            Self::SectionChecksumMismatch {
                section_id,
                expected,
                actual,
            } => write!(
                f,
                "section {section_id} CRC32 mismatch: expected 0x{expected:08x}, got 0x{actual:08x}"
            ),
        }
    }
}

impl std::error::Error for MeiError {}

/// Standard IEEE 802.3 CRC32 (polynomial `0xEDB88320`), pure Rust with no external crates.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320u32 & mask);
        }
    }
    !crc
}

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + (align - 1)) & !(align - 1)
}

impl MeiHeader {
    /// Serializes this header into exactly 128 bytes with a freshly computed `header_crc32`.
    pub fn to_bytes(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..4].copy_from_slice(&self.magic);
        buf[4..6].copy_from_slice(&self.version.to_le_bytes());
        buf[6..8].copy_from_slice(&self.config.flags.to_le_bytes());
        buf[8..12].copy_from_slice(&self.config.vocab_size.to_le_bytes());
        buf[12..16].copy_from_slice(&self.config.d_model.to_le_bytes());
        buf[16..20].copy_from_slice(&self.config.d_ff.to_le_bytes());
        buf[20..22].copy_from_slice(&self.config.n_heads.to_le_bytes());
        buf[22..24].copy_from_slice(&self.config.n_kv_heads.to_le_bytes());
        buf[24..26].copy_from_slice(&self.config.head_dim.to_le_bytes());
        buf[26] = self.config.n_prelude;
        buf[27] = self.config.n_core;
        buf[28] = self.config.n_coda;
        buf[29] = self.config.default_loops;
        buf[30] = self.config.max_loops;
        buf[31] = 0; // reserved
        buf[32..36].copy_from_slice(&self.config.context_window.to_le_bytes());
        buf[36..40].copy_from_slice(&self.section_count.to_le_bytes());
        buf[40..44].copy_from_slice(&self.config.rope_theta_bits.to_le_bytes());
        // bytes 44..124 reserved (zeroed)
        let checksum = crc32(&buf[0..124]);
        buf[124..128].copy_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Parses and validates a 128-byte `MEI1` header.
    pub fn from_bytes(buf: &[u8]) -> Result<Self, MeiError> {
        if buf.len() < HEADER_SIZE {
            return Err(MeiError::BufferTooSmall {
                expected: HEADER_SIZE,
                actual: buf.len(),
            });
        }
        let magic: [u8; 4] = buf[0..4].try_into().unwrap();
        if magic != MAGIC {
            return Err(MeiError::InvalidMagic(magic));
        }
        let version = u16::from_le_bytes(buf[4..6].try_into().unwrap());
        if version != FORMAT_VERSION {
            return Err(MeiError::UnsupportedVersion(version));
        }
        let stored_crc = u32::from_le_bytes(buf[124..128].try_into().unwrap());
        let computed_crc = crc32(&buf[0..124]);
        if stored_crc != computed_crc {
            return Err(MeiError::HeaderChecksumMismatch {
                expected: stored_crc,
                actual: computed_crc,
            });
        }

        let config = MeiConfig {
            flags: u16::from_le_bytes(buf[6..8].try_into().unwrap()),
            vocab_size: u32::from_le_bytes(buf[8..12].try_into().unwrap()),
            d_model: u32::from_le_bytes(buf[12..16].try_into().unwrap()),
            d_ff: u32::from_le_bytes(buf[16..20].try_into().unwrap()),
            n_heads: u16::from_le_bytes(buf[20..22].try_into().unwrap()),
            n_kv_heads: u16::from_le_bytes(buf[22..24].try_into().unwrap()),
            head_dim: u16::from_le_bytes(buf[24..26].try_into().unwrap()),
            n_prelude: buf[26],
            n_core: buf[27],
            n_coda: buf[28],
            default_loops: buf[29],
            max_loops: buf[30],
            context_window: u32::from_le_bytes(buf[32..36].try_into().unwrap()),
            rope_theta_bits: u32::from_le_bytes(buf[40..44].try_into().unwrap()),
        };
        let section_count = u32::from_le_bytes(buf[36..40].try_into().unwrap());

        Ok(Self {
            magic,
            version,
            config,
            section_count,
            header_crc32: stored_crc,
        })
    }
}

impl SectionEntry {
    pub fn to_bytes(&self) -> [u8; SECTION_ENTRY_SIZE] {
        let mut buf = [0u8; SECTION_ENTRY_SIZE];
        buf[0..4].copy_from_slice(&self.section_id.to_le_bytes());
        // buf[4..8] reserved
        buf[8..16].copy_from_slice(&self.offset.to_le_bytes());
        buf[16..24].copy_from_slice(&self.byte_len.to_le_bytes());
        buf[24..28].copy_from_slice(&self.checksum_crc32.to_le_bytes());
        // buf[28..32] reserved
        buf
    }

    pub fn from_bytes(buf: &[u8]) -> Self {
        Self {
            section_id: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            offset: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            byte_len: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            checksum_crc32: u32::from_le_bytes(buf[24..28].try_into().unwrap()),
        }
    }
}

/// Writes a complete, 128-byte aligned `MEI1` binary cartridge into a `Vec<u8>`.
pub fn write_cartridge(config: &MeiConfig, sections: &[(SectionId, &[u8])]) -> Vec<u8> {
    let table_raw_len = sections.len() * SECTION_ENTRY_SIZE;
    let first_section_offset = align_up(HEADER_SIZE + table_raw_len, ALIGNMENT);

    let mut entries = Vec::with_capacity(sections.len());
    let mut cur_offset = first_section_offset;
    for &(id, payload) in sections {
        entries.push(SectionEntry {
            section_id: id as u32,
            offset: cur_offset as u64,
            byte_len: payload.len() as u64,
            checksum_crc32: crc32(payload),
        });
        cur_offset = align_up(cur_offset + payload.len(), ALIGNMENT);
    }

    let mut out = vec![0u8; cur_offset];

    let header = MeiHeader {
        magic: MAGIC,
        version: FORMAT_VERSION,
        config: *config,
        section_count: sections.len() as u32,
        header_crc32: 0,
    };
    out[0..HEADER_SIZE].copy_from_slice(&header.to_bytes());

    for (i, entry) in entries.iter().enumerate() {
        let start = HEADER_SIZE + i * SECTION_ENTRY_SIZE;
        out[start..start + SECTION_ENTRY_SIZE].copy_from_slice(&entry.to_bytes());
    }

    for (entry, &(_, payload)) in entries.iter().zip(sections.iter()) {
        let start = entry.offset as usize;
        out[start..start + payload.len()].copy_from_slice(payload);
    }

    out
}

/// Zero-copy view over a `MEI1` cartridge byte slice (e.g. from `mmap`).
#[derive(Debug, Clone)]
pub struct MeiCartridgeRef<'a> {
    data: &'a [u8],
    header: MeiHeader,
    entries: Vec<SectionEntry>,
}

impl<'a> MeiCartridgeRef<'a> {
    /// Parses a `MEI1` buffer and validates header CRC32, 128-byte alignment, bounds,
    /// and every section's CRC32 checksum.
    pub fn parse(data: &'a [u8]) -> Result<Self, MeiError> {
        Self::parse_inner(data, true)
    }

    /// Parses a `MEI1` buffer validating header, 128-byte alignment, and bounds,
    /// but skipping per-section CRC32 verification (for fast re-map of already-verified cartridges).
    pub fn parse_unchecked(data: &'a [u8]) -> Result<Self, MeiError> {
        Self::parse_inner(data, false)
    }

    fn parse_inner(data: &'a [u8], verify_section_crc: bool) -> Result<Self, MeiError> {
        let header = MeiHeader::from_bytes(data)?;
        let table_bytes = (header.section_count as usize)
            .checked_mul(SECTION_ENTRY_SIZE)
            .ok_or(MeiError::BufferTooSmall {
                expected: usize::MAX,
                actual: data.len(),
            })?;
        let table_end = HEADER_SIZE + table_bytes;
        if data.len() < table_end {
            return Err(MeiError::BufferTooSmall {
                expected: table_end,
                actual: data.len(),
            });
        }

        let mut entries = Vec::with_capacity(header.section_count as usize);
        for i in 0..header.section_count as usize {
            let start = HEADER_SIZE + i * SECTION_ENTRY_SIZE;
            let entry = SectionEntry::from_bytes(&data[start..start + SECTION_ENTRY_SIZE]);

            if entry.offset % (ALIGNMENT as u64) != 0 {
                return Err(MeiError::UnalignedSection {
                    section_id: entry.section_id,
                    offset: entry.offset,
                });
            }

            let end = entry
                .offset
                .checked_add(entry.byte_len)
                .ok_or(MeiError::SectionOutOfBounds {
                    section_id: entry.section_id,
                    offset: entry.offset,
                    byte_len: entry.byte_len,
                    file_len: data.len(),
                })?;

            if end as usize > data.len() {
                return Err(MeiError::SectionOutOfBounds {
                    section_id: entry.section_id,
                    offset: entry.offset,
                    byte_len: entry.byte_len,
                    file_len: data.len(),
                });
            }

            if verify_section_crc {
                let payload = &data[entry.offset as usize..end as usize];
                let actual_crc = crc32(payload);
                if actual_crc != entry.checksum_crc32 {
                    return Err(MeiError::SectionChecksumMismatch {
                        section_id: entry.section_id,
                        expected: entry.checksum_crc32,
                        actual: actual_crc,
                    });
                }
            }
            entries.push(entry);
        }

        Ok(Self {
            data,
            header,
            entries,
        })
    }

    #[inline]
    pub fn header(&self) -> &MeiHeader {
        &self.header
    }

    #[inline]
    pub fn config(&self) -> &MeiConfig {
        &self.header.config
    }

    #[inline]
    pub fn entries(&self) -> &[SectionEntry] {
        &self.entries
    }

    /// Returns a zero-copy slice for the requested [`SectionId`], if present.
    pub fn section(&self, id: SectionId) -> Option<&'a [u8]> {
        let target = id as u32;
        self.entries.iter().find(|e| e.section_id == target).map(|e| {
            let start = e.offset as usize;
            let end = start + e.byte_len as usize;
            &self.data[start..end]
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::trie::CompactTrie;

    #[test]
    fn bit_exact_write_read_roundtrip_and_alignment() {
        let trie = CompactTrie::p0_default();
        let trie_bytes = trie.to_bytes();
        let q8_embed: Vec<u8> = (0usize..1024).map(|i| (i * 31) as u8).collect();
        let prelude_t2: Vec<u8> = (0usize..512).map(|i| (i ^ 0x5A) as u8).collect();
        let core_t2: Vec<u8> = (0usize..2048).map(|i| (i.wrapping_mul(17)) as u8).collect();
        let coda_t2: Vec<u8> = (0usize..512).map(|i| (i.wrapping_add(99)) as u8).collect();
        let rms_f32: Vec<u8> = [1.0f32, 0.98, 1.02, 0.99]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();

        let cfg = MeiConfig::poc_18m();
        let blob = write_cartridge(
            &cfg,
            &[
                (SectionId::Trie, &trie_bytes),
                (SectionId::TiedQ8Embed, &q8_embed),
                (SectionId::PreludeT2, &prelude_t2),
                (SectionId::CoreT2, &core_t2),
                (SectionId::CodaT2, &coda_t2),
                (SectionId::RmsNormF32, &rms_f32),
            ],
        );

        assert_eq!(blob.len() % ALIGNMENT, 0);

        let parsed = MeiCartridgeRef::parse(&blob).expect("parse valid MEI1 cartridge");
        assert_eq!(parsed.config(), &cfg);
        assert_eq!(parsed.entries().len(), 6);
        for entry in parsed.entries() {
            assert_eq!(entry.offset % ALIGNMENT as u64, 0);
        }

        assert_eq!(parsed.section(SectionId::Trie).unwrap(), trie_bytes.as_slice());
        assert_eq!(parsed.section(SectionId::TiedQ8Embed).unwrap(), q8_embed.as_slice());
        assert_eq!(parsed.section(SectionId::PreludeT2).unwrap(), prelude_t2.as_slice());
        assert_eq!(parsed.section(SectionId::CoreT2).unwrap(), core_t2.as_slice());
        assert_eq!(parsed.section(SectionId::CodaT2).unwrap(), coda_t2.as_slice());
        assert_eq!(parsed.section(SectionId::RmsNormF32).unwrap(), rms_f32.as_slice());
    }

    #[test]
    fn crc32_detects_header_and_section_corruption() {
        let cfg = MeiConfig::target_212m();
        let payload = b"deterministic ternary weights payload for MEI1";
        let blob = write_cartridge(&cfg, &[(SectionId::CoreT2, payload)]);

        // Corrupt a byte in the header
        let mut bad_header = blob.clone();
        bad_header[12] ^= 0x01;
        assert!(matches!(
            MeiCartridgeRef::parse(&bad_header),
            Err(MeiError::HeaderChecksumMismatch { .. })
        ));

        // Corrupt a byte in the section payload
        let parsed = MeiCartridgeRef::parse(&blob).unwrap();
        let sec_offset = parsed.entries()[0].offset as usize;
        let mut bad_payload = blob.clone();
        bad_payload[sec_offset + 5] ^= 0x80;
        assert!(matches!(
            MeiCartridgeRef::parse(&bad_payload),
            Err(MeiError::SectionChecksumMismatch { section_id: 3, .. })
        ));

        // Corrupt magic
        let mut bad_magic = blob.clone();
        bad_magic[0] = b'X';
        assert!(matches!(
            MeiCartridgeRef::parse(&bad_magic),
            Err(MeiError::InvalidMagic(_))
        ));
    }
}
