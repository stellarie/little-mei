//! Native Rust + `little-vk` runner & batched distillation benchmark for `Ternary-Bonsai-8B-PQ2_0.gguf`.

use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use little_vk::host::VkCtx;
use little_vk::shaders::ShaderLib;
use mei_bonsai::distill::{
    format_conversation_jsonl, is_clean_reply, seed_conversations,
};
use mei_bonsai::mem::self_rss;
use mei_bonsai::model::{
    forward_token_kv, record_forward_pass, BatchWorkspace, BonsaiModel, GemmT2Kernel, KvCache,
    KERNEL_B128X64_T8, KERNEL_B16X64_T4, KERNEL_B32X64_T4, KERNEL_B64X64_T8,
};
use mei_bonsai::tokenizer::GgufTokenizer;
use mei_core::dataset::{
    encode_dialogue, ChatTurn, DatasetGenerator, PackedSample, PackedShard, SampleKind, XorShift64,
};
use mei_core::trie::CompactTrie;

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
    let mut distill_chat_out: Option<PathBuf> = None;
    let mut val_out: Option<PathBuf> = None;
    let mut seq_len: usize = 256;
    let mut programmatic_train: usize = 4000;
    let mut programmatic_val: usize = 400;
    let mut teacher_repeat: usize = 16;
    let mut model_path: Option<PathBuf> = None;
    let mut batches: Vec<usize> = vec![1, 8, 16, 32, 64, 128, 256];
    let mut steps: usize = 16;
    let mut warmup: usize = 2;
    let mut max_new_tokens: usize = 80;
    let mut vk_repo = default_vk_repo();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--chat" => {
                chat_mode = true;
                i += 1;
            }
            "--distill-chat" if i + 1 < args.len() => {
                distill_chat_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--val-out" if i + 1 < args.len() => {
                val_out = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--seq-len" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().unwrap_or(256);
                i += 2;
            }
            "--programmatic" if i + 1 < args.len() => {
                programmatic_train = args[i + 1].parse().unwrap_or(4000);
                i += 2;
            }
            "--val-programmatic" if i + 1 < args.len() => {
                programmatic_val = args[i + 1].parse().unwrap_or(400);
                i += 2;
            }
            "--teacher-repeat" if i + 1 < args.len() => {
                teacher_repeat = args[i + 1].parse().unwrap_or(16);
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                max_new_tokens = args[i + 1].parse().unwrap_or(80);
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
        eprintln!("Usage: mei-bonsai [--chat | --distill-chat <out.meis>] <model.gguf>");
        std::process::exit(1);
    };

    let res = if let Some(out_path) = distill_chat_out {
        if out_path.extension().and_then(|e| e.to_str()) == Some("jsonl") {
            run_distill_jsonl(&model_path, &vk_repo, &out_path, max_new_tokens)
        } else {
            let val_path = val_out.unwrap_or_else(|| derive_val_path(&out_path));
            run_distill_chat(
                &model_path,
                &vk_repo,
                &out_path,
                &val_path,
                seq_len,
                max_new_tokens,
                programmatic_train,
                programmatic_val,
                teacher_repeat,
            )
        }
    } else if chat_mode {
        run_chat(&model_path, &vk_repo, max_new_tokens)
    } else {
        run(&model_path, &vk_repo, &batches, steps, warmup)
    };
    if let Err(e) = res {
        eprintln!("[mei-bonsai] ERROR: {e}");
        std::process::exit(1);
    }
}

fn derive_val_path(train_path: &Path) -> PathBuf {
    let s = train_path.to_string_lossy();
    if let Some(prefix) = s.strip_suffix("_train.meis") {
        PathBuf::from(format!("{prefix}_val.meis"))
    } else if let Some(prefix) = s.strip_suffix(".meis") {
        PathBuf::from(format!("{prefix}_val.meis"))
    } else {
        PathBuf::from(format!("{s}.val.meis"))
    }
}

fn run_distill_jsonl(
    model_path: &Path,
    vk_repo: &Path,
    out_path: &Path,
    max_new_tokens: usize,
) -> Result<(), String> {
    let ctx = VkCtx::new(0, 0, true)?;
    let dev = ctx.info()?;
    println!(
        "[mei-bonsai] DISTILL-CHAT JSONL MODE | GPU: {} | VRAM: {:.2} GiB | max_tokens={} | out={}",
        dev.name,
        dev.heap_device_local as f64 / (1024.0 * 1024.0 * 1024.0),
        max_new_tokens,
        out_path.display(),
    );

    let tok = GgufTokenizer::from_gguf(model_path)?;
    let mut shaders = ShaderLib::load(&ctx, vk_repo)?;
    let t_load = Instant::now();
    let (model, mut gguf) = BonsaiModel::load_streaming(&ctx, model_path)?;
    println!("[mei-bonsai] Model loaded in {:.2}s", t_load.elapsed().as_secs_f64());

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all: {e}"))?;
        }
    }
    let file = File::create(out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
    let mut writer = BufWriter::new(file);

    let ws = BatchWorkspace::new(&ctx, &model.cfg, 1)?;
    let mut kv = KvCache::new(&ctx, &model.cfg, 1024)?;
    let mut emb = vec![0.0f32; model.cfg.d_model];

    let seeds = seed_conversations();
    let t_all = Instant::now();
    let mut total_gen_tokens = 0usize;
    let mut total_gen_s = 0.0f64;
    let mut written_convs = 0usize;
    let mut written_turns = 0usize;
    let mut filtered_convs = 0usize;
    let mut total_bytes = 0usize;
    let eos_fallback = tok.eos_ids.first().copied();

    for (conv_idx, seed) in seeds.iter().enumerate() {
        let mut pos = 0usize;
        let mut turns_out: Vec<(String, String)> = Vec::with_capacity(seed.turns.len());
        let mut conv_ok = true;

        for (turn_idx, turn) in seed.turns.iter().enumerate() {
            let prompt = if turn_idx == 0 {
                format!(
                    "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    seed.system, turn.user
                )
            } else {
                format!(
                    "\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                    turn.user
                )
            };
            let prompt_ids = tok.encode(&prompt);
            if pos + prompt_ids.len() + max_new_tokens + 2 > kv.max_ctx {
                conv_ok = false;
                break;
            }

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

            let mut gen_ids = Vec::with_capacity(max_new_tokens);
            let mut hit_eos = false;
            let t_gen = Instant::now();
            for _ in 0..max_new_tokens {
                if tok.is_eos(next_tok) {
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
                    hit_eos = true;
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

            if !hit_eos {
                if let Some(eos_id) = eos_fallback {
                    gguf.read_pq2_row_f32(
                        "token_embd.weight",
                        eos_id as usize,
                        model.cfg.d_model,
                        model.layout,
                        model.code_map,
                        &mut emb,
                    )?;
                    ws.x.write_slice(0, &emb)?;
                    let _ = forward_token_kv(&ctx, &mut shaders, &model, &ws, &mut kv, pos, false)?;
                    pos += 1;
                }
            }

            let raw_reply = tok.decode(&gen_ids);
            let trimmed = raw_reply.trim();
            if !is_clean_reply(trimmed) {
                conv_ok = false;
                break;
            }

            let final_reply = if let Some((expr, ans)) = turn.math_route {
                format!("<|call:math|>{expr}<|end|><|result:math|>{ans}<|end|>\n{trimmed}")
            } else {
                trimmed.to_string()
            };
            turns_out.push((turn.user.to_string(), final_reply));
        }

        if conv_ok && !turns_out.is_empty() {
            let line = format_conversation_jsonl(
                written_convs,
                seed.category,
                seed.system,
                &turns_out,
            );
            writer
                .write_all(line.as_bytes())
                .and_then(|_| writer.write_all(b"\n"))
                .map_err(|e| format!("write: {e}"))?;
            writer.flush().map_err(|e| format!("flush: {e}"))?;
            total_bytes += line.len() + 1;
            written_turns += turns_out.len();
            written_convs += 1;
        } else {
            filtered_convs += 1;
        }

        if (conv_idx + 1) % 5 == 0 || conv_idx + 1 == seeds.len() {
            println!(
                "[distill] {}/{} | written={} ({} turns) | filtered={} | avg_decode={:.2} tok/s | elapsed={:.1}s",
                conv_idx + 1,
                seeds.len(),
                written_convs,
                written_turns,
                filtered_convs,
                total_gen_tokens as f64 / total_gen_s.max(1e-6),
                t_all.elapsed().as_secs_f64(),
            );
        }
    }

    let rss = self_rss();
    println!(
        "\n[mei-bonsai] DISTILL SUMMARY: convs={} | turns={} | filtered={} | utf8_bytes={} | total_gen_tokens={} | avg_decode={:.2} tok/s | peak_vram={:.2} MiB ({} B) | peak_host_rss={:.2} MiB ({} B) | elapsed={:.2}s",
        written_convs,
        written_turns,
        filtered_convs,
        total_bytes,
        total_gen_tokens,
        total_gen_tokens as f64 / total_gen_s.max(1e-6),
        ctx.peak_device_bytes() as f64 / (1024.0 * 1024.0),
        ctx.peak_device_bytes(),
        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0),
        rss.peak_working_set_bytes,
        t_all.elapsed().as_secs_f64(),
    );
    Ok(())
}

fn clean_teacher_reply(raw: &str) -> String {
    let mut s = raw.trim().to_string();
    if let Some(end_think) = s.find("</think>") {
        s = s[end_think + "</think>".len()..].trim().to_string();
    }
    if let Some(im_end) = s.find("<|im_end|>") {
        s = s[..im_end].trim().to_string();
    }
    s
}

fn shuffle_deterministic(samples: &mut [PackedSample], seed: u64) {
    let mut rng = XorShift64::new(seed);
    let n = samples.len();
    for i in (1..n).rev() {
        let j = rng.range_u64(0, (i + 1) as u64) as usize;
        samples.swap(i, j);
    }
}

#[allow(clippy::too_many_arguments)]
fn run_distill_chat(
    model_path: &Path,
    vk_repo: &Path,
    train_out: &Path,
    val_out: &Path,
    seq_len: usize,
    max_new_tokens: usize,
    programmatic_train: usize,
    programmatic_val: usize,
    teacher_repeat: usize,
) -> Result<(), String> {
    let ctx = VkCtx::new(0, 0, true)?;
    let dev = ctx.info()?;
    println!(
        "[mei-bonsai] DISTILL-CHAT MODE | GPU: {} | VRAM: {:.2} GiB",
        dev.name,
        dev.heap_device_local as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let tok = GgufTokenizer::from_gguf(model_path)?;
    let mut shaders = ShaderLib::load(&ctx, vk_repo)?;
    let t_load = Instant::now();
    let (model, mut gguf) = BonsaiModel::load_streaming(&ctx, model_path)?;
    println!(
        "[mei-bonsai] Teacher loaded in {:.2}s (vocab={} layers={})",
        t_load.elapsed().as_secs_f64(),
        tok.id_to_token.len(),
        model.cfg.n_layers,
    );

    // 10 curated multi-turn scripts (20 real Ternary-Bonsai-8B assistant turns)
    // covering greetings, multi-turn recall, step-by-step reasoning, concept
    // explanation, and routing awareness.
    let scripts: &[(&str, &[&str])] = &[
        (
            "You are a helpful, concise assistant.",
            &[
                "Hi! My name is Stella and I am building a 100 MB local AI engine in Rust. Say hello in one short sentence!",
                "What is my name and what programming language am I using?",
            ],
        ),
        (
            "You are a helpful, concise assistant.",
            &[
                "Remember these two facts: my GPU is an RX 6600 and my VRAM budget is 4 GB.",
                "What GPU and VRAM budget did I just tell you?",
            ],
        ),
        (
            "You are a helpful, concise assistant. Show brief step-by-step reasoning.",
            &[
                "Alice is taller than Bob, and Bob is taller than Cara. Who is the tallest? Explain in two short steps.",
                "And who is the shortest of the three?",
            ],
        ),
        (
            "You are a helpful, concise assistant. Show brief step-by-step reasoning.",
            &[
                "A batch takes 12 ms for 4 sequences. Roughly how many ms is that per sequence? Show your step.",
                "If we double the throughput, what is the new time per sequence?",
            ],
        ),
        (
            "You are a helpful, concise assistant.",
            &[
                "Explain what a KV cache does in a Transformer in two short sentences.",
                "What is the main memory trade-off of using a KV cache?",
            ],
        ),
        (
            "You are a helpful, concise assistant.",
            &[
                "Explain ternary weight quantization (-1, 0, +1) in two short sentences.",
                "Why is it useful on an 8 GB consumer GPU?",
            ],
        ),
        (
            "You are a helpful, concise assistant.",
            &[
                "Explain the difference between latency and throughput in two short sentences.",
                "Which one usually improves when you increase batch size?",
            ],
        ),
        (
            "You are a helpful, concise assistant.",
            &[
                "Why is Rust a strong choice for a zero-dependency inference engine? Answer in two short sentences.",
                "How does memory mapping (mmap) help startup time?",
            ],
        ),
        (
            "You are a helpful, concise assistant who knows when to answer directly vs delegate to a math, code, or architecture specialist.",
            &[
                "If a user just says 'Hello, how are you?', should you call a specialist tool or answer directly?",
                "What kinds of tasks should be delegated to a math or code specialist instead?",
            ],
        ),
        (
            "You are a helpful, concise assistant.",
            &[
                "What is assistant-only loss masking when fine-tuning a chat model? Answer in two short sentences.",
                "Why do we mask out the user prompt tokens?",
            ],
        ),
    ];

    let ws = BatchWorkspace::new(&ctx, &model.cfg, 1)?;
    let mut emb = vec![0.0f32; model.cfg.d_model];
    let trie = CompactTrie::p0_default();

    let mut teacher_samples: Vec<PackedSample> = Vec::new();
    let mut total_gen_tokens = 0usize;
    let mut total_gen_s = 0.0f64;
    let mut total_turns = 0usize;

    for (d_idx, (sys_prompt, user_turns)) in scripts.iter().enumerate() {
        let mut kv = KvCache::new(&ctx, &model.cfg, 768)?;
        let mut pos = 0usize;
        let mut dialogue_turns: Vec<ChatTurn> = Vec::with_capacity(user_turns.len());

        println!("\n--- Distilling Dialogue {}/{} ---", d_idx + 1, scripts.len());
        for (t_idx, &user_msg) in user_turns.iter().enumerate() {
            let prompt = if t_idx == 0 {
                format!(
                    "<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            } else {
                format!(
                    "\n<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
                )
            };
            let prompt_ids = tok.encode(&prompt);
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
                if let Some(pred) =
                    forward_token_kv(&ctx, &mut shaders, &model, &ws, &mut kv, pos, is_last)?
                {
                    next_tok = pred;
                }
                pos += 1;
            }

            let mut gen_ids = Vec::new();
            let t_gen = Instant::now();
            for _ in 0..max_new_tokens {
                if tok.is_eos(next_tok) {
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

            let raw_reply = tok.decode(&gen_ids);
            let reply = clean_teacher_reply(&raw_reply);
            println!("  [T{}] User: {}", t_idx + 1, user_msg);
            println!(
                "  [T{}] Bonsai-8B ({} tok, {:.1} tok/s): {}",
                t_idx + 1,
                gen_ids.len(),
                gen_ids.len() as f64 / gen_s.max(1e-6),
                reply
            );
            if reply.is_empty() {
                return Err(format!(
                    "teacher produced empty reply on dialogue {} turn {}",
                    d_idx + 1,
                    t_idx + 1
                ));
            }
            dialogue_turns.push(ChatTurn {
                user: user_msg.to_string(),
                assistant: reply,
                call: None,
            });
            total_turns += 1;
        }

        teacher_samples.push(encode_dialogue(&trie, &dialogue_turns, SampleKind::ChatMultiTurn));
    }

    // Split teacher dialogues: 80% train (repeated `teacher_repeat` times), 20% val
    let val_teacher_count = (teacher_samples.len() / 5).max(1);
    let train_teacher_count = teacher_samples.len() - val_teacher_count;

    let mut train_samples =
        Vec::with_capacity(train_teacher_count * teacher_repeat + programmatic_train);
    for _ in 0..teacher_repeat {
        train_samples.extend_from_slice(&teacher_samples[..train_teacher_count]);
    }
    let mut gen_train = DatasetGenerator::new(&trie, 2026_0001);
    train_samples.extend(gen_train.gen_chat_100m_corpus(programmatic_train));
    shuffle_deterministic(&mut train_samples, 0xCAFE_BABE_1001);

    let mut val_samples = Vec::with_capacity(val_teacher_count * 4 + programmatic_val);
    for _ in 0..4 {
        val_samples.extend_from_slice(&teacher_samples[train_teacher_count..]);
    }
    let mut gen_val = DatasetGenerator::new(&trie, 2026_9999);
    val_samples.extend(gen_val.gen_chat_100m_corpus(programmatic_val));
    shuffle_deterministic(&mut val_samples, 0xCAFE_BABE_2002);

    let train_shard = PackedShard::pack(&train_samples, seq_len);
    let val_shard = PackedShard::pack(&val_samples, seq_len);

    if let Some(parent) = train_out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all train: {e}"))?;
        }
    }
    if let Some(parent) = val_out.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all val: {e}"))?;
        }
    }

    let train_bytes = train_shard.to_bytes();
    let val_bytes = val_shard.to_bytes();
    fs::write(train_out, &train_bytes).map_err(|e| format!("write {}: {e}", train_out.display()))?;
    fs::write(val_out, &val_bytes).map_err(|e| format!("write {}: {e}", val_out.display()))?;

    // Verify roundtrip on disk
    let train_check = PackedShard::from_bytes(
        &fs::read(train_out).map_err(|e| format!("readback train: {e}"))?,
    )?;
    let val_check =
        PackedShard::from_bytes(&fs::read(val_out).map_err(|e| format!("readback val: {e}"))?)?;
    if train_check != train_shard || val_check != val_shard {
        return Err("MEIS shard disk roundtrip verification failed".into());
    }

    let train_active = train_shard.masks.iter().filter(|&&m| m == 1).count();
    let val_active = val_shard.masks.iter().filter(|&&m| m == 1).count();

    println!("\n=== DISTILL-CHAT SUMMARY ===");
    println!(
        "Teacher: {} dialogues ({} turns) | {} gen tokens | avg {:.2} tok/s",
        teacher_samples.len(),
        total_turns,
        total_gen_tokens,
        total_gen_tokens as f64 / total_gen_s.max(1e-6),
    );
    println!(
        "Train MEIS: {} | samples={} (teacher_weighted={} + prog={}) | seqs={}x{} | total_tokens={} | active_asst_tokens={} | bytes={}",
        train_out.display(),
        train_samples.len(),
        train_teacher_count * teacher_repeat,
        programmatic_train,
        train_shard.num_seqs,
        train_shard.seq_len,
        train_shard.tokens.len(),
        train_active,
        train_bytes.len(),
    );
    println!(
        "Val   MEIS: {} | samples={} (teacher_weighted={} + prog={}) | seqs={}x{} | total_tokens={} | active_asst_tokens={} | bytes={}",
        val_out.display(),
        val_samples.len(),
        val_teacher_count * 4,
        programmatic_val,
        val_shard.num_seqs,
        val_shard.seq_len,
        val_shard.tokens.len(),
        val_active,
        val_bytes.len(),
    );
    Ok(())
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
    let mut kv = KvCache::new(&ctx, &model.cfg, 512)?;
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
