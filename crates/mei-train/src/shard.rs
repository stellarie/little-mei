//! Streaming `MEIS` packed shard reader with O(batch) Host RSS.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use mei_core::{PackedShard, TOK_PAD};

const SHARD_MAGIC: [u8; 4] = *b"MEIS";

/// Streams fixed-length `(tokens, masks)` batches directly from a `.meis` file on disk
/// without loading the full shard into Host RAM.
pub struct StreamingShard {
    file: File,
    pub seq_len: usize,
    pub num_seqs: usize,
    total_tokens: u64,
    raw_tok_buf: Vec<u8>,
}

impl StreamingShard {
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file =
            File::open(path).map_err(|e| format!("open shard {}: {e}", path.display()))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("stat shard {}: {e}", path.display()))?
            .len();
        if file_len < 16 {
            return Err(format!("shard {} too small ({file_len} B)", path.display()));
        }
        let mut hdr = [0u8; 16];
        file.read_exact(&mut hdr)
            .map_err(|e| format!("read shard header: {e}"))?;
        if hdr[0..4] != SHARD_MAGIC {
            return Err(format!("invalid MEIS magic in {}", path.display()));
        }
        let seq_len = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        let num_seqs = u32::from_le_bytes(hdr[8..12].try_into().unwrap()) as usize;
        if seq_len == 0 || num_seqs == 0 {
            return Err(format!(
                "empty shard {}: seq_len={seq_len}, num_seqs={num_seqs}",
                path.display()
            ));
        }
        let total_tokens = (seq_len as u64)
            .checked_mul(num_seqs as u64)
            .ok_or("shard token count overflow")?;
        let expected_len = 16u64 + total_tokens * 3;
        if file_len != expected_len {
            return Err(format!(
                "shard {} size mismatch: expected {expected_len}, got {file_len}",
                path.display()
            ));
        }
        Ok(Self {
            file,
            seq_len,
            num_seqs,
            total_tokens,
            raw_tok_buf: Vec::new(),
        })
    }

    /// Reads `batch_size` sequences starting at `seq_start` (wrapping modulo `num_seqs`),
    /// adapting to `target_seq_len` (truncating or padding with `TOK_PAD` / mask `0`).
    pub fn read_batch(
        &mut self,
        seq_start: usize,
        batch_size: usize,
        target_seq_len: usize,
        out_tokens: &mut [u16],
        out_masks: &mut [u8],
    ) -> Result<(), String> {
        let m = batch_size * target_seq_len;
        if out_tokens.len() < m || out_masks.len() < m {
            return Err("output batch buffers too small".into());
        }
        let copy_len = self.seq_len.min(target_seq_len);
        let raw_need = copy_len * 2;
        if self.raw_tok_buf.len() < raw_need {
            self.raw_tok_buf.resize(raw_need, 0);
        }

        let mask_base = 16u64 + self.total_tokens * 2;
        for bi in 0..batch_size {
            let s_idx = (seq_start + bi) % self.num_seqs;
            let dst_off = bi * target_seq_len;

            // Read tokens
            let tok_off = 16u64 + (s_idx as u64) * (self.seq_len as u64) * 2;
            self.file
                .seek(SeekFrom::Start(tok_off))
                .map_err(|e| format!("seek shard tokens: {e}"))?;
            self.file
                .read_exact(&mut self.raw_tok_buf[..raw_need])
                .map_err(|e| format!("read shard tokens: {e}"))?;
            for i in 0..copy_len {
                out_tokens[dst_off + i] =
                    u16::from_le_bytes([self.raw_tok_buf[i * 2], self.raw_tok_buf[i * 2 + 1]]);
            }
            for i in copy_len..target_seq_len {
                out_tokens[dst_off + i] = TOK_PAD;
            }

            // Read masks
            let m_off = mask_base + (s_idx as u64) * (self.seq_len as u64);
            self.file
                .seek(SeekFrom::Start(m_off))
                .map_err(|e| format!("seek shard masks: {e}"))?;
            self.file
                .read_exact(&mut out_masks[dst_off..dst_off + copy_len])
                .map_err(|e| format!("read shard masks: {e}"))?;
            for i in copy_len..target_seq_len {
                out_masks[dst_off + i] = 0;
            }
        }
        Ok(())
    }
}

/// Unified shard source supporting both in-memory `PackedShard` and disk-streaming `MEIS` files.
pub enum ShardSource {
    InMemory(PackedShard),
    Streaming(StreamingShard),
}

impl ShardSource {
    pub fn open_file(path: &Path) -> Result<Self, String> {
        Ok(Self::Streaming(StreamingShard::open(path)?))
    }

    pub fn num_seqs(&self) -> usize {
        match self {
            Self::InMemory(s) => s.num_seqs,
            Self::Streaming(s) => s.num_seqs,
        }
    }

    pub fn seq_len(&self) -> usize {
        match self {
            Self::InMemory(s) => s.seq_len,
            Self::Streaming(s) => s.seq_len,
        }
    }

    pub fn read_batch(
        &mut self,
        seq_start: usize,
        batch_size: usize,
        target_seq_len: usize,
        out_tokens: &mut [u16],
        out_masks: &mut [u8],
    ) -> Result<(), String> {
        match self {
            Self::InMemory(s) => {
                let copy_len = s.seq_len.min(target_seq_len);
                for bi in 0..batch_size {
                    let s_idx = (seq_start + bi) % s.num_seqs;
                    let src_off = s_idx * s.seq_len;
                    let dst_off = bi * target_seq_len;
                    out_tokens[dst_off..dst_off + copy_len]
                        .copy_from_slice(&s.tokens[src_off..src_off + copy_len]);
                    out_masks[dst_off..dst_off + copy_len]
                        .copy_from_slice(&s.masks[src_off..src_off + copy_len]);
                    for i in copy_len..target_seq_len {
                        out_tokens[dst_off + i] = TOK_PAD;
                        out_masks[dst_off + i] = 0;
                    }
                }
                Ok(())
            }
            Self::Streaming(s) => {
                s.read_batch(seq_start, batch_size, target_seq_len, out_tokens, out_masks)
            }
        }
    }
}
