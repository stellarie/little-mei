pub mod cpu;
pub mod ffi;
pub mod mem;
pub mod model;
pub mod vk;

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use mei_core::format::MeiConfig;

    use crate::cpu::CpuRuntime;
    use crate::ffi;
    use crate::mem::{open_mmap, self_rss};
    use crate::model::{compact_4m_config, write_synthetic_cartridge, MeiModel};

    #[test]
    fn little_gemm_abi_linked() {
        let abi = unsafe { ffi::little_abi_version() };
        assert_eq!(abi, 1);
        let threads = unsafe { ffi::little_max_threads() };
        assert!(threads >= 1);
    }

    #[test]
    fn cpu_looped_decode_and_kv_wraparound() {
        let mut cfg = compact_4m_config();
        cfg.context_window = 16; // small window to exercise wraparound deterministically
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("test_4m_wrap.mei");
        write_synthetic_cartridge(&cfg, &path).expect("write synthetic 4M cartridge");

        let mmap = open_mmap(&path).expect("mmap cartridge");
        let model = MeiModel::from_cartridge_bytes(mmap.as_slice()).expect("parse MEI1");
        let mut rt = CpuRuntime::new(&model, 4, cfg.default_loops as usize);

        // Prefill 4 tokens, then decode 24 tokens (wrapping past context_window=16)
        let first = rt.prefill(&[1, 2, 3, 4]);
        assert!(first < cfg.vocab_size);
        let mut cur = [first];
        let mut next = [0u32; 1];
        for _ in 0..24 {
            rt.decode_step(&cur, &mut next);
            assert!(next[0] < cfg.vocab_size);
            cur[0] = next[0];
        }
        assert_eq!(rt.kv.pos[0], 28);
    }

    #[test]
    fn p5_synthetic_212m_peak_rss_under_90_mib() {
        let cfg = MeiConfig::target_212m();
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join("synth_212m.mei");
        if !path.exists() {
            write_synthetic_cartridge(&cfg, &path).expect("write synthetic 212.36M cartridge");
        }

        let mmap = open_mmap(&path).expect("mmap 212.36M cartridge");
        let model = MeiModel::from_cartridge_bytes(mmap.as_slice()).expect("parse 212.36M MEI1");
        let mut rt = CpuRuntime::new(&model, 1, cfg.default_loops as usize);

        // Prefill + 2-loop decode + KV wraparound check (advance pos to window-1, decode 2)
        let tok = rt.prefill(&[1, 2]);
        assert!(tok < cfg.vocab_size);
        rt.kv.pos[0] = (cfg.context_window as usize) - 1;
        let mut next = [0u32; 1];
        rt.decode_step(&[tok], &mut next);
        rt.decode_step(&[next[0]], &mut next);
        assert_eq!(rt.kv.pos[0], (cfg.context_window as usize) + 1);

        let rss = self_rss();
        let limit: u64 = 94_371_840; // 90 MiB
        eprintln!(
            "P5 212.36M RSS gate: working_set={} B ({:.2} MiB), peak_working_set={} B ({:.2} MiB), limit={} B (90.00 MiB)",
            rss.working_set_bytes,
            rss.working_set_bytes as f64 / (1024.0 * 1024.0),
            rss.peak_working_set_bytes,
            rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
            limit
        );
        assert!(
            rss.peak_working_set_bytes <= limit,
            "PeakWorkingSetSize {} exceeded 90 MiB limit {}",
            rss.peak_working_set_bytes,
            limit
        );
    }
}
