//! Native Rust + `little-vk` runner & batched distillation benchmark for `Ternary-Bonsai-8B-PQ2_0.gguf`.

use std::env;
use std::path::{Path, PathBuf};
use std::time::Instant;

use little_vk::host::VkCtx;
use little_vk::shaders::ShaderLib;
use mei_bonsai::mem::self_rss;
use mei_bonsai::model::{
    forward_token_kv, record_forward_pass, BatchWorkspace, BonsaiModel, GemmT2Kernel, KvCache,
    KERNEL_B128X64_T8, KERNEL_B16X64_T4, KERNEL_B32X64_T4, KERNEL_B64X64_T8,
};
use mei_bonsai::tokenizer::GgufTokenizer;

fn default_vk_repo() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    manifest.join("..").join("..").join("..").join("little-infer").join("vulkan")
}

fn pick_kernels_for_batch(batch: usize) -> Vec<GemmT2Kernel> {
    if batch <= 16 {
        vec![KERNEL_B16X64_T4, KERNEL_B64X64_T8]
    } else if batch <= 32 {
        vec![KERNEL_B32X64_T4, KERNEL_B64X64_T8]
    } else if batch <= 64 {
        vec![KERNEL_B64X64_T8]
    } else {
        vec![KERNEL_B64X64_T8, KERNEL_B128X64_T8]
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("Usage: mei-bonsai [--chat] <model.gguf> [--batches 1,8,16,32,64,128,256] [--steps 16] [--warmup 2]");
        std::process::exit(1);
    }

    let mut chat_mode = false;
    let mut model_path: Option<PathBuf> = None;
    let mut batches: Vec<usize> = vec![1, 8, 16, 32, 64, 128, 256];
    let mut steps: usize = 16;
    let mut warmup: usize = 2;
    let mut max_new_tokens: usize = 96;
    let mut vk_repo = default_vk_repo();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--chat" => {
                chat_mode = true;
                i += 1;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_new_tokens = args[i + 1].parse().unwrap_or(96);
                i += 2;
            }
            "--batches" if i + 1 < args.len() => {
                batches = args[i + 1]
                    .split(',')
                    .filter_map(|s| s.trim().parse::<usize>().ok())
                    .collect();
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap_or(16);
                i += 2;
            }
            "--warmup" if i + 1 < args.len() => {
                warmup = args[i + 1].parse().unwrap_or(2);
                i += 2;
            }
            "--vk-repo" if i + 1 < args.len() => {
                vk_repo = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            s if !s.starts_with("--") && model_path.is_none() => {
                model_path = Some(PathBuf::from(s));
                i += 1;
            }
            _ => i += 1,
        }
    }

    let Some(model_path) = model_path else {
        eprintln!("Usage: mei-bonsai [--chat] <model.gguf>");
        std::process::exit(1);
    };

    let res = if chat_mode {
        run_chat(&model_path, &vk_repo, max_new_tokens)
    } else {
        run(&model_path, &vk_repo, &batches, steps, warmup)
    };
    if let Err(e) = res {
        eprintln!("[mei-bonsai] ERROR: {e}");
        std::process::exit(1);
    }
}

fn run_chat(model_path: &Path, vk_repo: &Path, max_new_tokens: usize) -> Result<(), String> {
    let ctx = VkCtx::new(0, 0, true)?;
    let dev = ctx.info()?;
    println!(
        "[mei-bonsai] CHAT MODE | GPU: {} | VRAM: {:.2} GiB",
        dev.name,
        dev.heap_device_local as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let tok = GgufTokenizer::from_gguf(model_path)?;
    println!(
        "[mei-bonsai] Tokenizer loaded: vocab={} merges={} eos={:?}",
        tok.id_to_token.len(),
        tok.merges.len(),
        tok.eos_ids
    );

    let mut shaders = ShaderLib::load(&ctx, vk_repo)?;
    let t_load = Instant::now();
    let (model, mut gguf) = BonsaiModel::load_streaming(&ctx, model_path)?;
    println!("[mei-bonsai] Model loaded in {:.2}s", t_load.elapsed().as_secs_f64());

    let ws = BatchWorkspace::new(&ctx, &model.cfg, 1)?;
    let mut kv = KvCache::new(&model.cfg, 512);
    let mut emb = vec![0.0f32; model.cfg.d_model];
    let mut pos = 0usize;
    let mut total_gen_tokens = 0usize;
    let mut total_gen_s = 0.0f64;

    let turns = [
        "Hi! My name is Stella and I'm building a tiny 100 MB AI engine in Rust. Say hello in one short sentence!",
        "What is my name and what language am I using?",
        "Give me a one-line Rust function that adds two i32 numbers.",
    ];

    for (turn_idx, user_msg) in turns.iter().enumerate() {
        let prompt = if turn_idx == 0 {
            format!(
                "<|im_start|>system\nYou are a helpful, concise assistant.<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        } else {
            format!(
                "\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        };
        let prompt_ids = tok.encode(&prompt);
        println!("\n=== Turn {} (prompt_tokens={}, ctx_pos={}) ===", turn_idx + 1, prompt_ids.len(), pos);
        println!("User: {user_msg}");

        // Prefill prompt tokens into KV cache
        let mut next_tok = 0u32;
        for (idx, &tid) in prompt_ids.iter().enumerate() {
            gguf.read_pq2_row_f32(
                "token_embd.weight",
                tid as usize,
                model.cfg.d_model,
                model.layout,
                model.code_map,
                &mut emb,
            )?;
            ws.x.write_slice(0, &emb)?;
            let is_last = idx + 1 == prompt_ids.len();
            if let Some(pred) = forward_token_kv(&ctx, &mut shaders, &model, &ws, &mut kv, pos, is_last)? {
                next_tok = pred;
            }
            pos += 1;
        }

        // Autoregressive decode
        let mut gen_ids = Vec::new();
        let t_gen = Instant::now();
        for _ in 0..max_new_tokens {
            if tok.is_eos(next_tok) {
                // Feed <|im_end|> into KV cache so next turn sees clean boundary
                gguf.read_pq2_row_f32(
                    "token_embd.weight",
                    next_tok as usize,
                    model.cfg.d_model,
                    model.layout,
                    model.code_map,
                    &mut emb,
                )?;
                ws.x.write_slice(0, &emb)?;
                let _ = forward_token_kv(&ctx, &mut shaders, &model, &ws, &mut kv, pos, false)?;
                pos += 1;
                break;
            }
            gen_ids.push(next_tok);
            gguf.read_pq2_row_f32(
                "token_embd.weight",
                next_tok as usize,
                model.cfg.d_model,
                model.layout,
                model.code_map,
                &mut emb,
            )?;
            ws.x.write_slice(0, &emb)?;
            next_tok = forward_token_kv(&ctx, &mut shaders, &model, &ws, &mut kv, pos, true)?
                .unwrap_or(0);
            pos += 1;
        }
        let gen_s = t_gen.elapsed().as_secs_f64();
        total_gen_tokens += gen_ids.len();
        total_gen_s += gen_s;
        let reply = tok.decode(&gen_ids);
        println!("Assistant: {}", reply.trim());
        println!(
            "[turn {} stats: gen_tokens={} decode={:.2} tok/s]",
            turn_idx + 1,
            gen_ids.len(),
            gen_ids.len() as f64 / gen_s.max(1e-6)
        );
    }

    let rss = self_rss();
    println!(
        "\n[mei-bonsai] CHAT SUMMARY: total_gen_tokens={} | avg_decode={:.2} tok/s | peak_vram={:.2} MiB ({} B) | peak_host_rss={:.2} MiB ({} B)",
        total_gen_tokens,
        total_gen_tokens as f64 / total_gen_s.max(1e-6),
        ctx.peak_device_bytes() as f64 / (1024.0 * 1024.0),
        ctx.peak_device_bytes(),
        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
        rss.peak_working_set_bytes,
    );
    Ok(())
}

fn run(
    model_path: &Path,
    vk_repo: &Path,
    batches: &[usize],
    steps: usize,
    warmup: usize,
) -> Result<(), String> {
    let ctx = VkCtx::new(0, 0, true)?;
    let dev = ctx.info()?;
    println!(
        "[mei-bonsai] GPU: {} | VRAM: {:.2} GiB | dot4={} fp16={} subgroup={}",
        dev.name,
        dev.heap_device_local as f64 / (1024.0 * 1024.0 * 1024.0),
        dev.dot4_accelerated,
        dev.has_fp16,
        dev.subgroup_size
    );

    let mut shaders = ShaderLib::load(&ctx, vk_repo)?;

    let t_load = Instant::now();
    let (model, mut gguf) = BonsaiModel::load_streaming(&ctx, model_path)?;
    let load_s = t_load.elapsed().as_secs_f64();
    let rss_after_load = self_rss();

    println!(
        "[mei-bonsai] Loaded {} in {:.2}s | arch={} {}L d={} f={} {}Q/{}KV hd={} V={} qk_norm={}",
        model_path.display(),
        load_s,
        model.cfg.arch,
        model.cfg.n_layers,
        model.cfg.d_model,
        model.cfg.ffn,
        model.cfg.n_heads,
        model.cfg.n_kv_heads,
        model.cfg.head_dim,
        model.cfg.vocab_size,
        model.cfg.has_qk_norm
    );
    println!(
        "[mei-bonsai] TYPE_142 (PQ2_0) verified: layout={:?} code_map={:?} | attn_q scale_first_ok={}/{} (mean={:.5}) scale_last_ok={}/{} (mean={:.5}) hist={:?}",
        model.layout,
        model.code_map,
        model.inspection_q.scale_first_finite_pos,
        model.inspection_q.blocks_checked,
        model.inspection_q.scale_first_mean,
        model.inspection_q.scale_last_finite_pos,
        model.inspection_q.blocks_checked,
        model.inspection_q.scale_last_mean,
        model.inspection_q.code_hist,
    );
    println!(
        "[mei-bonsai] token_embd check: layout={:?} scale_first_ok={}/{} (mean={:.5}) scale_last_ok={}/{} (mean={:.5}) hist={:?}",
        model.inspection_emb.layout,
        model.inspection_emb.scale_first_finite_pos,
        model.inspection_emb.blocks_checked,
        model.inspection_emb.scale_first_mean,
        model.inspection_emb.scale_last_finite_pos,
        model.inspection_emb.blocks_checked,
        model.inspection_emb.scale_last_mean,
        model.inspection_emb.code_hist,
    );
    println!(
        "[mei-bonsai] After streaming load: vram_live={:.2} MiB | vram_peak={:.2} MiB | host_rss={:.2} MiB | host_peak_rss={:.2} MiB",
        ctx.device_bytes() as f64 / (1024.0 * 1024.0),
        ctx.peak_device_bytes() as f64 / (1024.0 * 1024.0),
        rss_after_load.working_set_bytes as f64 / (1024.0 * 1024.0),
        rss_after_load.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
    );

    // Numerical sanity check at B=1 on real token_embd row (token_id = 151644 / BOS or 785 "The")
    {
        let ws = BatchWorkspace::new(&ctx, &model.cfg, 1)?;
        let mut emb = vec![0.0f32; model.cfg.d_model];
        let test_tok = 785usize.min(model.cfg.vocab_size - 1);
        gguf.read_pq2_row_f32(
            "token_embd.weight",
            test_tok,
            model.cfg.d_model,
            model.layout,
            model.code_map,
            &mut emb,
        )?;
        ws.x.write_slice(0, &emb)?;
        ws.upload_rope_pos(&model.cfg, 0)?;

        let cmd = ctx.cmd()?;
        cmd.begin(false)?;
        record_forward_pass(&cmd, &mut shaders, &model, &ws, KERNEL_B16X64_T4)?;
        cmd.end()?;
        cmd.submit(true)?;

        let logits: Vec<f32> = ws.logits.read_vec(0, model.cfg.vocab_size)?;
        let mut nan_count = 0usize;
        let mut inf_count = 0usize;
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        let mut top5: Vec<(usize, f32)> = Vec::new();
        for (idx, &v) in logits.iter().enumerate() {
            if v.is_nan() {
                nan_count += 1;
            } else if v.is_infinite() {
                inf_count += 1;
            } else {
                if v < min_v { min_v = v; }
                if v > max_v { max_v = v; }
                if top5.len() < 5 || v > top5.last().unwrap().1 {
                    top5.push((idx, v));
                    top5.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top5.truncate(5);
                }
            }
        }
        println!(
            "[mei-bonsai] Sanity check (tok={}): nan={} inf={} min={:.3} max={:.3} top5={:?}",
            test_tok, nan_count, inf_count, min_v, max_v, top5
        );
        if nan_count > 0 || inf_count > 0 {
            return Err(format!("non-finite logits detected: nan={nan_count} inf={inf_count}"));
        }
    }

    let weight_bytes = model.weight_bytes_per_pass() as f64;
    println!(
        "[mei-bonsai] Weight traffic per pass: {:.3} GiB ({} bytes)",
        weight_bytes / (1024.0 * 1024.0 * 1024.0),
        model.weight_bytes_per_pass()
    );
    println!();
    println!(
        "{:<6} {:<20} {:>10} {:>10} {:>10} {:>10} {:>12} {:>12}",
        "Batch", "Kernel", "Wall(ms)", "GPU(ms)", "Tok/s", "Eff.GB/s", "PeakVRAM(MB)", "PeakRSS(MB)"
    );

    for &batch in batches {
        let ws = BatchWorkspace::new(&ctx, &model.cfg, batch)?;
        // Populate initial embeddings for `batch` streams directly from GGUF
        let mut emb = vec![0.0f32; batch * model.cfg.d_model];
        for s in 0..batch {
            let tok = (785 + s) % model.cfg.vocab_size;
            gguf.read_pq2_row_f32(
                "token_embd.weight",
                tok,
                model.cfg.d_model,
                model.layout,
                model.code_map,
                &mut emb[s * model.cfg.d_model..(s + 1) * model.cfg.d_model],
            )?;
        }
        ws.x.write_slice(0, &emb)?;
        ws.upload_rope_pos(&model.cfg, 0)?;

        for kernel in pick_kernels_for_batch(batch) {
            let cmd = ctx.cmd()?;
            cmd.begin(true)?;
            record_forward_pass(&cmd, &mut shaders, &model, &ws, kernel)?;
            cmd.end()?;

            for _ in 0..warmup {
                cmd.submit(true)?;
            }

            let t0 = Instant::now();
            let mut gpu_us_sum = 0.0f64;
            for _ in 0..steps {
                cmd.submit(true)?;
                gpu_us_sum += cmd.gpu_us();
            }
            let wall_s = t0.elapsed().as_secs_f64();
            let wall_ms = (wall_s * 1000.0) / steps as f64;
            let gpu_ms = (gpu_us_sum / 1000.0) / steps as f64;
            let tok_per_sec = (batch * steps) as f64 / wall_s;
            let eff_gb_s = (weight_bytes / (wall_ms / 1000.0)) / 1e9;
            let rss = self_rss();

            println!(
                "{:<6} {:<20} {:>10.2} {:>10.2} {:>10.1} {:>10.1} {:>12.1} {:>12.1}",
                batch,
                kernel.name,
                wall_ms,
                gpu_ms,
                tok_per_sec,
                eff_gb_s,
                ctx.peak_device_bytes() as f64 / (1024.0 * 1024.0),
                rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
            );
        }
    }

    let final_rss = self_rss();
    println!(
        "\n[mei-bonsai] SUMMARY: peak_vram_bytes={} ({:.2} MiB) | peak_host_rss_bytes={} ({:.2} MiB)",
        ctx.peak_device_bytes(),
        ctx.peak_device_bytes() as f64 / (1024.0 * 1024.0),
        final_rss.peak_working_set_bytes,
        final_rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
    );

    Ok(())
}
