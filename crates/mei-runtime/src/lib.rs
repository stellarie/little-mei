pub mod chat;
pub mod context;
pub mod cpu;
pub mod ffi;
pub mod logic;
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

    #[test]
    fn deterministic_math_handler_and_live_cartridge_swapper() {
        use crate::chat::{evaluate_math_expr, ChatSession};
        use mei_core::trie::{TOK_CALL_LOGIC, TOK_CALL_MATH, TOK_RESULT_LOGIC, TOK_RESULT_MATH};

        assert_eq!(evaluate_math_expr("12 + 34 * 2").unwrap(), "80");
        assert_eq!(evaluate_math_expr("(100 - 25) / 3").unwrap(), "25");
        assert_eq!(evaluate_math_expr("(120 + 180) / (2 + 3)").unwrap(), "60");
        assert_eq!(evaluate_math_expr("-3.5 * 2 + 1").unwrap(), "-6");
        assert_eq!(evaluate_math_expr("solve: 3x + 7 = 22").unwrap(), "x = 5");
        assert_eq!(evaluate_math_expr("solve: -2x - 4 = 10").unwrap(), "x = -7");
        assert_eq!(evaluate_math_expr("solve: 4x - 5 = 23").unwrap(), "x = 7");
        assert_eq!(evaluate_math_expr("Calculate 36 * 15.").unwrap(), "540");
        assert_eq!(evaluate_math_expr("Compute (18 + 22) * 4.").unwrap(), "160");
        assert_eq!(evaluate_math_expr("Solve 6x - 9 = 33").unwrap(), "x = 7");
        assert_eq!(evaluate_math_expr("(7x + 11 = 60").unwrap(), "x = 7");

        // Create two synthetic 4M cartridges (chat.mei and math.mei) and test live zero-overlap mmap swap
        let cfg = compact_4m_config();
        let target = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target");
        let chat_path = target.join("test_chat_swap.mei");
        let math_path = target.join("test_math_swap.mei");
        write_synthetic_cartridge(&cfg, &chat_path).expect("write chat.mei");
        write_synthetic_cartridge(&cfg, &math_path).expect("write math.mei");

        // 1. Deterministic fallback (no math.mei)
        let mut session_det =
            ChatSession::new(chat_path.clone(), None).expect("init det session");
        let (tok, ans) = session_det
            .handle_specialist_call(TOK_CALL_MATH, "solve: 4x + 8 = 20")
            .expect("det math call");
        assert_eq!(tok, TOK_RESULT_MATH);
        assert_eq!(ans, "x = 3");

        // 2. Two-tier symbolic pipeline: direct expression (no swap) + word-problem zero-overlap swap
        let mut session_swap = ChatSession::new(chat_path, Some(math_path))
            .expect("init swap session");
        let (tok2, ans2) = session_swap
            .handle_specialist_call(TOK_CALL_MATH, "(45 + 15) * 3")
            .expect("direct math expr");
        assert_eq!(tok2, TOK_RESULT_MATH);
        assert_eq!(ans2, "180");

        // 2b. $ans register chaining
        let (tok_ans, ans_chain) = session_swap
            .handle_specialist_call(TOK_CALL_MATH, "$ans + 20")
            .expect("$ans chained math expr");
        assert_eq!(tok_ans, TOK_RESULT_MATH);
        assert_eq!(ans_chain, "200");

        // 2c. Direct deterministic logic specialist (0 swap)
        let (tok_logic, logic_res) = session_swap
            .handle_specialist_call(
                TOK_CALL_LOGIC,
                "fact: contains(peanut_butter, peanuts); query: contains(peanut_butter, peanuts)",
            )
            .expect("direct logic call");
        assert_eq!(tok_logic, TOK_RESULT_LOGIC);
        assert!(logic_res.contains("VERDICT=YES"), "got: {logic_res}");

        let (tok3, _ans3) = session_swap
            .handle_specialist_call(
                TOK_CALL_MATH,
                "Alice has 36 apples and gives 12 away, then splits the rest equally into 2 baskets",
            )
            .expect("zero-overlap mmap-swapped math.mei word-problem call");
        assert_eq!(tok3, TOK_RESULT_MATH);

        let turn = session_swap.run_turn("Hello!", 8).expect("run chat turn");
        assert!(turn.tokens_generated <= 8);
        assert!(
            turn.peak_rss_bytes <= 90 * 1024 * 1024,
            "PeakWorkingSetSize {} exceeded 90 MiB",
            turn.peak_rss_bytes
        );
    }

    #[test]
    fn mixed_size_zero_overlap_cartridge_swap() {
        use crate::chat::{ChatSession, SamplingConfig};
        use mei_core::format::MeiFlags;
        use mei_core::trie::{TOK_CALL_LOGIC, TOK_CALL_MATH, TOK_RESULT_LOGIC, TOK_RESULT_MATH};

        let large_chat_cfg = MeiConfig {
            flags: MeiFlags::LOOP_NORM | MeiFlags::LOOP_INJECT | MeiFlags::Q8_KV_CACHE,
            vocab_size: 2048,
            d_model: 512,
            d_ff: 1536,
            n_heads: 8,
            n_kv_heads: 2,
            head_dim: 64,
            n_prelude: 1,
            n_core: 4,
            n_coda: 1,
            default_loops: 4,
            max_loops: 4,
            context_window: 256,
            rope_theta_bits: 50000.0f32.to_bits(),
        };
        let small_spec_cfg = MeiConfig {
            flags: MeiFlags::LOOP_NORM | MeiFlags::LOOP_INJECT | MeiFlags::Q8_KV_CACHE,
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
            context_window: 128,
            rope_theta_bits: 0,
        };

        let target = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target");
        let chat_path = target.join("test_large_chat_swap.mei");
        let math_path = target.join("test_small_math_swap.mei");
        let logic_path = target.join("test_small_logic_swap.mei");
        write_synthetic_cartridge(&large_chat_cfg, &chat_path).expect("write large chat");
        write_synthetic_cartridge(&small_spec_cfg, &math_path).expect("write small math");
        write_synthetic_cartridge(&small_spec_cfg, &logic_path).expect("write small logic");

        let mut session = ChatSession::with_sampling(
            chat_path,
            Some(math_path),
            None,
            Some(logic_path),
            SamplingConfig::default(),
        )
        .expect("init mixed-size session");

        // Turn 1 on large chat (D=512, n_kv_heads=2, 4 loops)
        let t1 = session.run_turn("Hi!", 4).expect("turn 1 on large chat");
        assert!(t1.tokens_generated <= 4);

        // Zero-overlap swap to smaller math cartridge (D=256, n_kv_heads=1, 2 loops)
        let (tok_m, _) = session
            .handle_specialist_call(TOK_CALL_MATH, "A baker has 10 pies and sells 3")
            .expect("mixed-size swap to small math");
        assert_eq!(tok_m, TOK_RESULT_MATH);

        // Zero-overlap swap to smaller logic cartridge (D=256, n_kv_heads=1, 2 loops)
        let (tok_l, _) = session
            .handle_specialist_call(TOK_CALL_LOGIC, "natural language logic query")
            .expect("mixed-size swap to small logic");
        assert_eq!(tok_l, TOK_RESULT_LOGIC);

        // Turn 2 on large chat resumes with intact KV cache
        let t2 = session.run_turn("Thanks!", 4).expect("turn 2 on large chat");
        assert!(t2.tokens_generated <= 4);
    }
}
