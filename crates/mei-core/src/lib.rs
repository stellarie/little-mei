//! Core primitives for `little-mei`:
//! - [`trie`]: P0 compact 2,048-token deterministic longest-match hybrid trie with
//!   lossless byte fallback and numeric boundary isolation.
//! - [`format`]: 128-byte aligned `MEI1` binary cartridge format with CRC32 integrity
//!   for zero-copy `mmap` loading.
//! - [`dataset`]: Deterministic programmatic generator for verified Math, Code, and
//!   Routing training shards with assistant-only loss masks.

pub mod dataset;
pub mod format;
pub mod trie;

pub use dataset::{DatasetGenerator, PackedSample, PackedShard, SampleKind};
pub use format::{
    crc32, write_cartridge, MeiCartridgeRef, MeiConfig, MeiError, MeiFlags, MeiHeader,
    SectionEntry, SectionId, ALIGNMENT, FORMAT_VERSION, HEADER_SIZE, MAGIC,
};
pub use trie::{
    CompactTrie, TOK_ASSISTANT, TOK_BOS, TOK_CALL_ARCH, TOK_CALL_CODE, TOK_CALL_MATH, TOK_END,
    TOK_EOS, TOK_ERROR_ARCH, TOK_ERROR_CODE, TOK_ERROR_MATH, TOK_MEM, TOK_PAD, TOK_RESULT_ARCH,
    TOK_RESULT_CODE, TOK_RESULT_MATH, TOK_SEP, TOK_SYS, TOK_THINK, TOK_USER, VOCAB_SIZE,
};
