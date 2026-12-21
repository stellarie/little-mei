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
        // Warmup
        let _ = rt.run_decode_steps(b, 2)?;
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

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let sub = args.get(1).map(|s| s.as_str()).unwrap_or("bench");

    match sub {
        "--chat" | "chat" => run_chat_cli(&args[1..]),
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
        other => Err(format!("unknown subcommand: {other} (use `bench` or `rss-gate`)")),
    }
}
