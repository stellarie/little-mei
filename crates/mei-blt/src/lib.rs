//! `mei-blt`: Zero-Python, zero-external-crate ~100M Byte Latent Transformer (BLT)
//! with Looped `t2` backbone, O(1) hierarchical memory (L1/L2/L3), and `<|call:name|>`
//! cartridge swapping.

pub mod mem;
pub mod memory;
pub mod model;
pub mod orchestrator;
pub mod patcher;
pub mod t2;

#[cfg(test)]
mod tests {
    use crate::mem::self_rss;
    use crate::memory::{L1CircularKvCache, L2DecayingSummary, L3DiskFactStore};
    use crate::model::{BltConfig, BltModel};
    use crate::orchestrator::CartridgeSwapper;
    use crate::patcher::{decode_stream_string, encode_stream, EntropyPatcher};
    use std::env;
    use std::fs;

    #[test]
    fn test_entropy_patcher_compression_and_roundtrip() {
        let sample = "<|user|>Explain how a looped ternary byte latent transformer compresses English reasoning text into dynamic patches without any BPE vocabulary table.<|end|><|assistant|>It scores next-byte entropy and opens a new latent patch whenever entropy exceeds theta or hits a control boundary.<|end|>";
        let symbols = encode_stream(sample);
        let patcher = EntropyPatcher::default();
        let patches = patcher.patch(&symbols);

        // Exact byte/symbol round-trip
        let unpatched = EntropyPatcher::unpatch(&patches);
        assert_eq!(symbols, unpatched);
        assert_eq!(decode_stream_string(&unpatched), sample);

        // Compression ratio >= 3.0 bytes/patch on English chat/reasoning text
        let ratio = EntropyPatcher::compression_ratio(&symbols, &patches);
        assert!(
            ratio >= 3.0,
            "expected >= 3.0 bytes/patch, got {ratio:.2} ({} symbols / {} patches)",
            symbols.len(),
            patches.len()
        );
    }

    #[test]
    fn test_100m_model_params_packed_size_and_peak_rss() {
        let cfg = BltConfig::target_100m();
        let model = BltModel::new_deterministic(cfg, 42);

        let backbone_linear = model.backbone_linear_param_count();
        let total_params = model.total_param_count();
        let packed_bytes = model.packed_bytes();

        assert_eq!(backbone_linear, 93_323_264);
        assert!(
            (99_000_000..=101_000_000).contains(&total_params),
            "expected ~100M params, got {total_params}"
        );
        assert!(
            packed_bytes < 28_500_000,
            "expected ~27 MB packed t2, got {packed_bytes} bytes"
        );

        // Verify MEB1 header save/load round-trip
        let tmp_meb = env::temp_dir().join("mei_blt_test_100m.meb1");
        model.save_meb1_header(&tmp_meb).unwrap();
        let (loaded_cfg, loaded_packed) = BltModel::read_meb1_header(&tmp_meb).unwrap();
        let _ = fs::remove_file(&tmp_meb);
        assert_eq!(loaded_cfg, cfg);
        assert_eq!(loaded_packed as usize, packed_bytes);

        // Run a real forward_patch step through 1 prelude + 6*2 core + 1 coda = 14 effective layers
        let mut l1 = L1CircularKvCache::new(
            cfg.physical_backbone_blocks(),
            cfg.l1_capacity,
            cfg.head_dim,
        );
        let mut l2 = L2DecayingSummary::new(64, cfg.d_model, 0.95);
        let patcher = EntropyPatcher::default();
        let patches = patcher.patch(&encode_stream("Hello oniichan!"));
        let logits = model.forward_patch(&patches[0], cfg.default_loops, &mut l1, &mut l2);
        assert_eq!(logits.len(), cfg.vocab_size);
        assert!(logits.iter().all(|v| v.is_finite()));

        // Check PeakWorkingSetSize < 100 MB on Windows
        let rss = self_rss();
        println!(
            "MEI-BLT 100M REPORT: total_params={} backbone_linear={} packed_bytes={} ({:.2} MB) peak_rss_bytes={} ({:.2} MB)",
            total_params,
            backbone_linear,
            packed_bytes,
            packed_bytes as f64 / 1_000_000.0,
            rss.peak_working_set_bytes,
            rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
        );
        if cfg!(windows) {
            assert!(
                rss.peak_working_set_bytes < 100 * 1024 * 1024,
                "PeakWorkingSetSize ({} bytes) exceeded 100 MiB!",
                rss.peak_working_set_bytes
            );
        }
    }

    #[test]
    fn test_o1_hierarchical_memory_l1_l2_l3() {
        // L1 circular wraparound
        let mut l1 = L1CircularKvCache::new(8, 2048, 64);
        let initial_bytes = l1.byte_size();
        assert_eq!(initial_bytes, 8 * 2048 * 64 * 4); // 4 MiB constant
        let k = vec![1.0f32; 64];
        let v = vec![2.0f32; 64];
        for step in 0..2500 {
            l1.write_layer(0, &k, &v);
            l1.advance();
            assert_eq!(l1.byte_size(), initial_bytes);
            if step >= 2048 {
                assert_eq!(l1.active_len(), 2048);
            }
        }
        assert_eq!(l1.write_pos, 2500 % 2048);

        // L2 bounded decaying summary <= 1 MiB
        let mut l2 = L2DecayingSummary::new(64, 1024, 0.9);
        assert!(l2.byte_size() <= L2DecayingSummary::MAX_BYTES);
        let x = vec![1.0f32; 1024];
        for _ in 0..150 {
            l2.update(&x, 0.5);
        }
        let mut summary = vec![0.0f32; 1024];
        l2.read_summary(&mut summary);
        assert!(summary[0] > 0.0 && summary[0].is_finite());

        // L3 disk-backed fact store retrieved once per turn
        let tmp_l3 = env::temp_dir().join("mei_blt_test_l3.tsv");
        let _ = fs::remove_file(&tmp_l3);
        {
            let mut store = L3DiskFactStore::open(&tmp_l3).unwrap();
            store.put("project", "little-mei 100M BLT").unwrap();
            store.put("target_rss", "< 100 MB").unwrap();
        }
        let reloaded = L3DiskFactStore::open(&tmp_l3).unwrap();
        let hits = reloaded.retrieve_for_turn("What is the project?", 4);
        let _ = fs::remove_file(&tmp_l3);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].1, "little-mei 100M BLT");
    }

    #[test]
    fn test_cartridge_swapper_math_call() {
        let mut swapper = CartridgeSwapper::default();
        let stream = encode_stream(
            "<|assistant|>Let me compute that: <|call:math|>(12 + 8) * 5 - 3<|end|> So the answer is ready.<|end|>",
        );
        let result_syms = swapper.process_stream(&stream).unwrap();
        let decoded = decode_stream_string(&result_syms);

        assert_eq!(swapper.swap_log.len(), 1);
        assert_eq!(swapper.swap_log[0].cartridge, "math");
        assert_eq!(swapper.swap_log[0].result, "97");
        assert!(decoded.contains("<|result:math|>97<|end|>"));
        assert!(decoded.ends_with(" So the answer is ready.<|end|>"));
    }
}
