use std::env;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

use little_vk::host::VkCtx;
use mei_core::format::MeiConfig;
use mei_runtime::chat::run_chat_cli;
use mei_runtime::cpu::CpuRuntime;
use mei_runtime::ffi;
use mei_runtime::mem::{open_mmap, self_rss};
use mei_runtime::model::{compact_4m_config, write_synthetic_cartridge, MeiModel};
use mei_runtime::vk::VkRuntime;

fn workspace_target_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
}

fn vk_repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("little-infer")
        .join("vulkan")
}

fn run_p5_rss_gate() -> Result<(), String> {
    let cfg = MeiConfig::target_212m();
    let path = workspace_target_dir().join("synth_212m.mei");
    if !path.exists() {
        let bytes = write_synthetic_cartridge(&cfg, &path).map_err(|e| e.to_string())?;
        println!(
            "[P5] generated {} ({:.2} MiB)",
            path.display(),
            bytes as f64 / (1024.0 * 1024.0)
        );
    }

    let mmap = open_mmap(&path).map_err(|e| e.to_string())?;
    let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;
    let mut rt = CpuRuntime::new(&model, 1, cfg.default_loops as usize);

    // Prefill + 2-loop decode + KV wraparound
    let tok = rt.prefill(&[1, 2]);
    rt.kv.pos[0] = (cfg.context_window as usize) - 1;
    let mut next = [0u32; 1];
    rt.decode_step(&[tok], &mut next);
    rt.decode_step(&[next[0]], &mut next);

    let rss = self_rss();
    let limit: u64 = 94_371_840; // 90 MiB
    println!(
        "[P5] 212.36M PeakWorkingSetSize = {} B ({:.2} MiB) | WorkingSetSize = {} B ({:.2} MiB) | limit = {} B (90.00 MiB) | PASS = {}",
        rss.peak_working_set_bytes,
        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
        rss.working_set_bytes,
        rss.working_set_bytes as f64 / (1024.0 * 1024.0),
        limit,
        rss.peak_working_set_bytes <= limit
    );
    if rss.peak_working_set_bytes > limit {
        return Err(format!(
            "P5 RSS gate failed: {} > {}",
            rss.peak_working_set_bytes, limit
        ));
    }
    Ok(())
}

fn bench_cpu(label: &str, cfg: &MeiConfig, path: &PathBuf, batches: &[usize], steps: usize) -> Result<f64, String> {
    if !path.exists() {
        write_synthetic_cartridge(cfg, path).map_err(|e| e.to_string())?;
    }
    let mmap = open_mmap(path).map_err(|e| e.to_string())?;
    let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;
    let mut best_tps = 0.0f64;

    for &b in batches {
        let mut rt = CpuRuntime::new(&model, b, cfg.default_loops as usize);
        let tokens: Vec<u32> = (0..b).map(|i| (i as u32) + 1).collect();
        let mut out = vec![0u32; b];
        // Warmup
        rt.decode_step(&tokens, &mut out);
        rt.kv.reset();

        let t0 = Instant::now();
        for _ in 0..steps {
            rt.decode_step(&tokens, &mut out);
        }
        let dt = t0.elapsed().as_secs_f64();
        let tps = (b * steps) as f64 / dt;
        best_tps = best_tps.max(tps);
        let rss = self_rss();
        println!(
            "[CPU] {:<10} B={:<2} steps={:<3} | {:>9.1} tok/s | PeakRSS={:.2} MiB",
            label,
            b,
            steps,
            tps,
            rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
        );
    }
    Ok(best_tps)
}

fn bench_vk(label: &str, cfg: &MeiConfig, path: &PathBuf, batches: &[usize], steps: usize) -> Result<(f64, u64), String> {
    if !path.exists() {
        write_synthetic_cartridge(cfg, path).map_err(|e| e.to_string())?;
    }
    let mmap = open_mmap(path).map_err(|e| e.to_string())?;
    let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;

    let ctx = VkCtx::new(0, 0, true)?;
    let info = ctx.info()?;
    let max_b = *batches.iter().max().unwrap_or(&64);
    let mut rt = VkRuntime::new(&ctx, &vk_repo_root(), &model, max_b, cfg.default_loops as usize)?;
    let peak_vram = rt.peak_vram_bytes();

    println!(
        "[VK ] {:<10} device=\"{}\" peak_vram={} B ({:.2} MiB)",
        label,
        info.name,
        peak_vram,
        peak_vram as f64 / (1024.0 * 1024.0)
    );

    let mut best_tps = 0.0f64;
    for &b in batches {
        rt.reset_kv();
        // Warmup
        let _ = rt.run_decode_steps(b, 2)?;
        rt.reset_kv();
        let tps = rt.run_decode_steps(b, steps)?;
        best_tps = best_tps.max(tps);
        let rss = self_rss();
        println!(
            "[VK ] {:<10} B={:<2} steps={:<3} | {:>9.1} tok/s | PeakRSS={:.2} MiB | PeakVRAM={:.2} MiB",
            label,
            b,
            steps,
            tps,
            rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
            peak_vram as f64 / (1024.0 * 1024.0)
        );
    }
    Ok((best_tps, peak_vram))
}

fn run_bench_vk_cartridge(args: &[String]) -> Result<(), String> {
    use mei_core::format::{MeiCartridgeRef, SectionId};
    use mei_core::trie::{CompactTrie, TOK_ASSISTANT, TOK_BOS, TOK_END, TOK_EOS, TOK_USER};

    let path = args
        .get(2)
        .map(PathBuf::from)
        .ok_or("usage: mei-runtime bench-vk <model.mei> [--steps N] [--prompt TEXT] [--profile] [--vk-only]")?;
    let mut steps = 32usize;
    let mut prompt_text = String::from("Hi, can you help me?");
    let mut do_profile = false;
    let mut vk_only = false;
    let mut i = 3;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .ok_or("--steps requires N")?
                    .parse::<usize>()
                    .map_err(|e| e.to_string())?;
            }
            "--prompt" => {
                i += 1;
                prompt_text = args.get(i).ok_or("--prompt requires TEXT")?.clone();
            }
            "--profile" => do_profile = true,
            "--vk-only" => vk_only = true,
            other => return Err(format!("unknown bench-vk arg: {other}")),
        }
        i += 1;
    }

    let mmap = open_mmap(&path).map_err(|e| format!("mmap {}: {e}", path.display()))?;
    let model = MeiModel::from_cartridge_bytes(mmap.as_slice())?;
    let trie = MeiCartridgeRef::parse_unchecked(mmap.as_slice())
        .ok()
        .and_then(|c| c.section(SectionId::Trie))
        .and_then(|b| CompactTrie::from_bytes(b).ok())
        .unwrap_or_else(CompactTrie::p0_default);
    let cfg = model.config;
    let loops = cfg.default_loops.max(1) as usize;
    let eff_layers = model.effective_layers(loops);

    println!(
        "=== bench-vk: {} | flags=0x{:x} D={} F={} H={}/{} hd={} L={}+{}*{}+{} (eff={}) ctx={} theta={} ===",
        path.display(),
        cfg.flags,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.n_prelude,
        cfg.n_core,
        loops,
        cfg.n_coda,
        eff_layers,
        cfg.context_window,
        cfg.rope_theta()
    );

    let mut prompt_u16 = vec![TOK_BOS, TOK_USER];
    prompt_u16.extend_from_slice(&trie.encode_str(&prompt_text));
    prompt_u16.push(TOK_END);
    prompt_u16.push(TOK_ASSISTANT);
    let prompt_u32: Vec<u32> = prompt_u16.iter().map(|&t| t as u32).collect();

    // 1. CPU reference (unless --vk-only)
    let mut cpu_toks: Vec<u16> = Vec::new();
    let mut cpu_first_logits: Vec<f32> = Vec::new();
    if !vk_only {
        let mut cpu = CpuRuntime::new(&model, 1, loops);
        let t_p = Instant::now();
        let mut cur = cpu.prefill(&prompt_u32) as u16;
        let prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;
        cpu_first_logits = cpu.last_logits().to_vec();

        let t_d = Instant::now();
        let mut next = [0u32; 1];
        for _ in 0..steps {
            if cur == TOK_END || cur == TOK_EOS {
                break;
            }
            cpu_toks.push(cur);
            cpu.decode_step(&[cur as u32], &mut next);
            cur = next[0] as u16;
        }
        let dt = t_d.elapsed().as_secs_f64();
        let tps = cpu_toks.len() as f64 / dt.max(1e-6);
        let rss = self_rss();
        println!(
            "[CPU] prefill={:.1}ms | decode={:.2} tok/s ({:.2} ms/tok) | n_tok={} | PeakRSS={:.2} MiB",
            prefill_ms,
            tps,
            1000.0 / tps.max(1e-6),
            cpu_toks.len(),
            rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
        );
        println!("[CPU] out> {}", trie.decode_to_string(&cpu_toks));
    }

    // 2. Vulkan GPU 1-submit-per-token decode
    let ctx = VkCtx::new(0, 0, true)?;
    let info = ctx.info()?;
    let mut vk = VkRuntime::new(&ctx, &vk_repo_root(), &model, 1, loops)?;
    let peak_vram = vk.peak_vram_bytes();

    // Warmup 2 steps then reset KV
    let _ = vk.decode_step_single(1, false)?;
    let _ = vk.decode_step_single(2, false)?;
    vk.reset_kv();

    let t_p = Instant::now();
    let mut cur = vk.prefill(&prompt_u32)? as u16;
    let vk_prefill_ms = t_p.elapsed().as_secs_f64() * 1000.0;
    let vk_first_logits = vk.last_logits().to_vec();

    let mut vk_toks: Vec<u16> = Vec::new();
    let mut gpu_us_sum = 0.0f64;
    let mut next = [0u32; 1];
    let t_d = Instant::now();
    for _ in 0..steps {
        if cur == TOK_END || cur == TOK_EOS {
            break;
        }
        vk_toks.push(cur);
        vk.decode_step(&[cur as u32], &mut next)?;
        gpu_us_sum += vk.last_gpu_us();
        cur = next[0] as u16;
    }
    let dt = t_d.elapsed().as_secs_f64();
    let vk_tps = vk_toks.len() as f64 / dt.max(1e-6);
    let avg_gpu_ms = (gpu_us_sum / vk_toks.len().max(1) as f64) / 1000.0;

    // Also measure raw greedy B=1 throughput (4-byte readback, no full logits copy)
    vk.reset_kv();
    let _ = vk.run_decode_steps(1, 2)?;
    vk.reset_kv();
    let raw_tps = vk.run_decode_steps(1, steps)?;
    let rss = self_rss();

    println!(
        "[VK ] device=\"{}\" | prefill={:.1}ms | decode(logits)={:.2} tok/s ({:.2} ms/tok, gpu={:.2} ms/tok) | decode(argmax)={:.2} tok/s ({:.2} ms/tok)",
        info.name,
        vk_prefill_ms,
        vk_tps,
        1000.0 / vk_tps.max(1e-6),
        avg_gpu_ms,
        raw_tps,
        1000.0 / raw_tps.max(1e-6)
    );
    println!(
        "[VK ] PeakVRAM={:.2} MiB ({} B) | PeakRSS={:.2} MiB ({} B)",
        peak_vram as f64 / (1024.0 * 1024.0),
        peak_vram,
        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
        rss.peak_working_set_bytes
    );
    println!("[VK ] out> {}", trie.decode_to_string(&vk_toks));

    if !vk_only && !cpu_first_logits.is_empty() {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&a, &b) in cpu_first_logits.iter().zip(vk_first_logits.iter()) {
            dot += (a as f64) * (b as f64);
            na += (a as f64) * (a as f64);
            nb += (b as f64) * (b as f64);
        }
        let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
        let exact_match = cpu_toks == vk_toks;
        let matching = cpu_toks.iter().zip(vk_toks.iter()).filter(|(a, b)| a == b).count();
        println!(
            "[PARITY] first_logits_cos={:.6} | token_match={}/{} | exact_match={}",
            cos,
            matching,
            cpu_toks.len().max(vk_toks.len()),
            exact_match
        );
    }

    if do_profile {
        vk.reset_kv();
        // Advance to pos=64 so attention cost reflects a realistic context length
        let _ = vk.run_decode_steps(1, 64)?;
        let p = vk.profile_decode_step(1)?;
        let stages_sum = p.embed_us
            + p.rmsnorm_q_us
            + p.qkv_gemv_us
            + p.qk_norm_us
            + p.rope_us
            + p.attn_q8_us
            + p.quant_attn_us
            + p.wo_res_us
            + p.ffn_norm_q_us
            + p.ffn_gu_gemv_us
            + p.swiglu_quant_us
            + p.ffn_wd_res_us
            + p.loop_inject_us
            + p.lm_head_us;
        println!("--- VK PER-STAGE PROFILE (pos=64, submits={}, dispatches={}) ---", p.submits_per_token, p.dispatches_per_token);
        println!(
            "  fused_1submit_wall={:.1} us ({:.2} ms) | fused_1submit_gpu={:.1} us ({:.2} ms) | host_submit_overhead={:.1} us",
            p.total_wall_us,
            p.total_wall_us / 1000.0,
            p.total_gpu_us,
            p.total_gpu_us / 1000.0,
            (p.total_wall_us - p.total_gpu_us).max(0.0)
        );
        let rows: [(&str, f64); 14] = [
            ("embed_gather", p.embed_us),
            ("attn_rmsnorm_q", p.rmsnorm_q_us),
            ("qkv_t2_gemv", p.qkv_gemv_us),
            ("qk_norm", p.qk_norm_us),
            ("rope", p.rope_us),
            ("attn_gqa_q8", p.attn_q8_us),
            ("quant_attn_out", p.quant_attn_us),
            ("wo_t2_gemv_res", p.wo_res_us),
            ("ffn_rmsnorm_q", p.ffn_norm_q_us),
            ("ffn_gu_t2_gemv", p.ffn_gu_gemv_us),
            ("swiglu_quant", p.swiglu_quant_us),
            ("ffn_wd_t2_gemv_res", p.ffn_wd_res_us),
            ("loop_norm_inject", p.loop_inject_us),
            ("lm_head_q8_argmax", p.lm_head_us),
        ];
        for (name, us) in rows {
            println!("  {:<20} {:>8.1} us ({:>5.1}% of stages)", name, us, 100.0 * us / stages_sum.max(1.0));
        }
        println!("  {:<20} {:>8.1} us (isolated sum vs fused gpu {:.1} us -> barrier/launch delta {:.1} us)", "SUM_STAGES", stages_sum, p.total_gpu_us, p.total_gpu_us - stages_sum);
    }

    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let sub = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match sub {
        "--chat" | "chat" => run_chat_cli(&args[1..]),
        "bench-vk" => run_bench_vk_cartridge(&args),
        "rss-gate" => run_p5_rss_gate(),
        "bench" => {
            println!(
                "=== mei-runtime bench | little_gemm ABI={} max_threads={} ===",
                unsafe { ffi::little_abi_version() },
                unsafe { ffi::little_max_threads() }
            );

            // 1. Run P5 212.36M Peak RSS Gate in a clean subprocess so benchmark buffers don't pollute its PeakWorkingSetSize
            let exe = env::current_exe().map_err(|e| e.to_string())?;
            let status = Command::new(&exe)
                .arg("rss-gate")
                .status()
                .map_err(|e| e.to_string())?;
            if !status.success() {
                return Err("P5 rss-gate subprocess failed".to_string());
            }

            let target = workspace_target_dir();
            let cfg_18m = MeiConfig::poc_18m();
            let cfg_4m = compact_4m_config();
            let path_18m = target.join("synth_18m.mei");
            let path_4m = target.join("synth_4m.mei");

            // 2. CPU benchmarks
            let cpu_18m = bench_cpu("18.75M", &cfg_18m, &path_18m, &[1, 4, 8, 16], 16)?;
            let cpu_4m = bench_cpu("4M-draft", &cfg_4m, &path_4m, &[1, 4, 8, 16], 32)?;

            // 3. Vulkan GPU benchmarks
            let (vk_18m, vram_18m) = bench_vk("18.75M", &cfg_18m, &path_18m, &[1, 8, 16, 32, 64], 32)?;
            let (vk_4m, vram_4m) = bench_vk("4M-draft", &cfg_4m, &path_4m, &[1, 8, 16, 32, 64], 64)?;

            let best_tps = cpu_18m.max(cpu_4m).max(vk_18m).max(vk_4m);
            let max_vram = vram_18m.max(vram_4m);
            let rss = self_rss();
            println!(
                "=== SUMMARY | best_tps={:.1} tok/s | cpu_18m={:.1} | cpu_4m={:.1} | vk_18m={:.1} | vk_4m={:.1} | PeakRSS={:.2} MiB | PeakVRAM={:.2} MiB ===",
                best_tps,
                cpu_18m,
                cpu_4m,
                vk_18m,
                vk_4m,
                rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
                max_vram as f64 / (1024.0 * 1024.0)
            );
            if best_tps < 1000.0 {
                return Err(format!("Throughput gate failed: {:.1} < 1000.0 tok/s", best_tps));
            }
            if max_vram >= 1024 * 1024 * 1024 {
                return Err(format!("VRAM gate failed: {} >= 1 GiB", max_vram));
            }
            Ok(())
        }
        other => Err(format!("unknown subcommand: {other} (use `bench`, `bench-vk`, `rss-gate`, or `--chat`)")),
    }
}
