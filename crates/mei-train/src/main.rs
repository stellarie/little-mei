//! `mei-train`: Zero-Python native Rust + `little-vk` Looped `t2` QAT Trainer.
//!
//! Supports:
//! - `--arch micro | blt-compact | 100m`
//! - `--blt-chat` (trains `chat.mei` in BLT latent patch space using `mei-blt::patcher::EntropyPatcher`
//!   over `target/bonsai_chat_distill.jsonl` + programmatic multi-turn chat)
//! - `--loop-bptt <N>` (`0` = full BPTT, `1` = forward-only early loops + backprop final loop)
//! - `--ram-budget-mb <100|300>` (`<= 100`: single-buffer streaming; `> 100`: double-buffered async prefetcher)
//! - `--batch <N>`, `--seq-len <N>`, `--steps <N>`, `--lr <F>`, `--log-every <N>`, `--out <path.mei>`

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use little_vk::host::VkCtx;
use mei_core::{CompactTrie, DatasetGenerator, PackedShard};
use mei_train::blt_corpus::{prepare_batch_from_u16, AsyncBatchPrefetcher, BltChatCorpus};
use mei_train::mem::self_rss;
use mei_train::model::{LoopedT2Trainer, TrainConfig};
use mei_train::public_chat::build_public_chat_shards;
use mei_train::shard::ShardSource;

struct CliArgs {
    arch: String,
    blt_chat: bool,
    public_chat: Option<PathBuf>,
    build_only: bool,
    jsonl_path: Option<PathBuf>,
    train_shard: Option<PathBuf>,
    val_shard: Option<PathBuf>,
    out_path: Option<PathBuf>,
    steps: Option<usize>,
    lr: Option<f64>,
    log_every: Option<usize>,
    loop_bptt: Option<usize>,
    ram_budget_mb: usize,
    batch_size: Option<usize>,
    seq_len: Option<usize>,
    save_ckpt: Option<PathBuf>,
    resume: Option<PathBuf>,
    ckpt_every: usize,
    init_mei: Option<PathBuf>,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli = CliArgs {
        arch: "micro".to_string(),
        blt_chat: false,
        public_chat: None,
        build_only: false,
        jsonl_path: None,
        train_shard: None,
        val_shard: None,
        out_path: None,
        steps: None,
        lr: None,
        log_every: None,
        loop_bptt: None,
        ram_budget_mb: 100,
        batch_size: None,
        seq_len: None,
        save_ckpt: None,
        resume: None,
        ckpt_every: 0,
        init_mei: None,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" => {
                i += 1;
                cli.arch = args.get(i).ok_or("--arch requires a value")?.clone();
            }
            "--blt-chat" => {
                cli.blt_chat = true;
            }
            "--public-chat" => {
                i += 1;
                cli.public_chat = Some(PathBuf::from(
                    args.get(i).ok_or("--public-chat requires a directory path")?,
                ));
            }
            "--build-only" => {
                cli.build_only = true;
            }
            "--jsonl" => {
                i += 1;
                cli.jsonl_path = Some(PathBuf::from(args.get(i).ok_or("--jsonl requires a path")?));
            }
            "--train-shard" => {
                i += 1;
                cli.train_shard = Some(PathBuf::from(
                    args.get(i).ok_or("--train-shard requires a path")?,
                ));
            }
            "--val-shard" => {
                i += 1;
                cli.val_shard = Some(PathBuf::from(
                    args.get(i).ok_or("--val-shard requires a path")?,
                ));
            }
            "--out" => {
                i += 1;
                cli.out_path = Some(PathBuf::from(args.get(i).ok_or("--out requires a path")?));
            }
            "--steps" => {
                i += 1;
                let s = args.get(i).ok_or("--steps requires a number")?;
                cli.steps = Some(s.parse::<usize>().map_err(|e| format!("invalid --steps: {e}"))?);
            }
            "--lr" => {
                i += 1;
                let s = args.get(i).ok_or("--lr requires a float")?;
                cli.lr = Some(s.parse::<f64>().map_err(|e| format!("invalid --lr: {e}"))?);
            }
            "--log-every" => {
                i += 1;
                let s = args.get(i).ok_or("--log-every requires a number")?;
                cli.log_every = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("invalid --log-every: {e}"))?,
                );
            }
            "--loop-bptt" => {
                i += 1;
                let s = args.get(i).ok_or("--loop-bptt requires a number")?;
                cli.loop_bptt = Some(
                    s.parse::<usize>()
                        .map_err(|e| format!("invalid --loop-bptt: {e}"))?,
                );
            }
            "--ram-budget-mb" => {
                i += 1;
                let s = args.get(i).ok_or("--ram-budget-mb requires a number")?;
                cli.ram_budget_mb = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --ram-budget-mb: {e}"))?;
            }
            "--batch" => {
                i += 1;
                let s = args.get(i).ok_or("--batch requires a number")?;
                cli.batch_size = Some(s.parse::<usize>().map_err(|e| format!("invalid --batch: {e}"))?);
            }
            "--seq-len" => {
                i += 1;
                let s = args.get(i).ok_or("--seq-len requires a number")?;
                cli.seq_len = Some(s.parse::<usize>().map_err(|e| format!("invalid --seq-len: {e}"))?);
            }
            "--save-ckpt" => {
                i += 1;
                cli.save_ckpt = Some(PathBuf::from(
                    args.get(i).ok_or("--save-ckpt requires a path")?,
                ));
            }
            "--resume" => {
                i += 1;
                cli.resume = Some(PathBuf::from(
                    args.get(i).ok_or("--resume requires a path")?,
                ));
            }
            "--ckpt-every" => {
                i += 1;
                let s = args.get(i).ok_or("--ckpt-every requires a number")?;
                cli.ckpt_every = s
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --ckpt-every: {e}"))?;
            }
            "--init-mei" => {
                i += 1;
                cli.init_mei = Some(PathBuf::from(
                    args.get(i).ok_or("--init-mei requires a path")?,
                ));
            }
            "--help" | "-h" => {
                println!(
                    "Usage: mei-train [--arch micro|blt-compact|100m] [--blt-chat] [--jsonl <path>] \
                     [--train-shard <path.meis>] [--val-shard <path.meis>] [--out <path.mei>] \
                     [--steps N] [--lr F] [--log-every N] [--loop-bptt N] [--ram-budget-mb 100|300] \
                     [--batch N] [--seq-len N] [--save-ckpt <path.mchk>] [--resume <path.mchk>] \
                     [--ckpt-every N] [--init-mei <path.mei>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }
    Ok(cli)
}

fn main() -> Result<(), String> {
    let t_start = Instant::now();
    let cli = parse_args()?;

    let (mut cfg, default_steps, default_lr, default_log_every, default_out) =
        match cli.arch.as_str() {
            "micro" => (
                TrainConfig::micro(),
                200usize,
                1.5e-3f64,
                50usize,
                "trained_specialist.mei",
            ),
            "blt-fast" | "fast" => (
                TrainConfig::blt_fast(),
                100usize,
                8.0e-4f64,
                25usize,
                "chat.mei",
            ),
            "blt-compact" | "compact" | "18m" => (
                TrainConfig::blt_compact(),
                100usize,
                6.0e-4f64,
                25usize,
                "chat.mei",
            ),
            "100m" | "100M" => (
                TrainConfig::arch_100m(),
                100usize,
                3.0e-4f64,
                25usize,
                "chat_100m.mei",
            ),
            other => {
                return Err(format!(
                    "unsupported --arch '{other}' (use 'micro', 'blt-compact', or '100m')"
                ))
            }
        };

    if let Some(lb) = cli.loop_bptt {
        cfg.loop_bptt = lb;
    }
    if let Some(bs) = cli.batch_size {
        cfg.batch_size = bs;
    }
    if let Some(sl) = cli.seq_len {
        cfg.seq_len = sl;
    }

    let total_steps = cli.steps.unwrap_or(default_steps);
    let base_lr = cli.lr.unwrap_or(default_lr);
    let min_lr = base_lr * 0.1;
    let log_every = cli.log_every.unwrap_or(default_log_every).max(1);

    let repo_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..");
    let out_path = cli.out_path.unwrap_or_else(|| {
        repo_root
            .join("target")
            .join(if cli.blt_chat || cli.public_chat.is_some() {
                "chat.mei"
            } else {
                default_out
            })
    });

    // If --public-chat <dir> is given, build (or reuse) target/public_chat_train.meis & public_chat_val.meis
    let mut effective_train_shard = cli.train_shard.clone();
    let mut effective_val_shard = cli.val_shard.clone();
    if let Some(ref datasets_dir) = cli.public_chat {
        let train_meis = repo_root.join("target").join("public_chat_train.meis");
        let val_meis = repo_root.join("target").join("public_chat_val.meis");
        let bonsai_path = cli
            .jsonl_path
            .clone()
            .unwrap_or_else(|| repo_root.join("target").join("bonsai_chat_distill.jsonl"));
        if cli.build_only || !train_meis.exists() || !val_meis.exists() {
            let stats = build_public_chat_shards(
                datasets_dir,
                Some(&bonsai_path),
                &train_meis,
                &val_meis,
                cfg.seq_len,
            )?;
            println!(
                "[public-chat] built shards: {} convs, {} total tokens ({} assistant), train_seqs={}, val_seqs={}",
                stats.num_conversations,
                stats.total_tokens,
                stats.assistant_tokens,
                stats.train_seqs,
                stats.val_seqs
            );
            if cli.build_only {
                return Ok(());
            }
        }
        effective_train_shard = Some(train_meis);
        effective_val_shard = Some(val_meis);
    }

    let trie = CompactTrie::p0_default();
    let vulkan_root = repo_root.join("..").join("little-infer").join("vulkan");

    let ctx = VkCtx::new(0, 0, true)?;
    let dev_info = ctx.info()?;
    let mut trainer = LoopedT2Trainer::new(&ctx, &vulkan_root, cfg, 42)?;

    let mut start_step = 0usize;
    if let Some(ref ckpt_path) = cli.resume {
        start_step = trainer.load_checkpoint(ckpt_path)?;
        println!(
            "[ckpt] resumed from {} at step {}",
            ckpt_path.display(),
            start_step
        );
    } else if let Some(ref mei_path) = cli.init_mei {
        trainer.load_mei_weights(mei_path)?;
        println!("[init-mei] warm-started weights from {}", mei_path.display());
    }

    println!("=== mei-train: Native Rust + little-vk Single-VkCmd Looped t2 QAT Trainer ===");
    println!("Arch:       {} (blt_chat={}, loop_bptt={}, ram_budget={} MiB)", cli.arch, cli.blt_chat, cfg.loop_bptt, cli.ram_budget_mb);
    println!("GPU:        {}", dev_info.name);
    println!(
        "Model:      V={}, D={}, F={}, H={}, KV_H={}, layers={}+{}+{} ({} loops, {} eff), seq_len={}, batch={}, M={}, params={}",
        cfg.vocab_size,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.n_prelude,
        cfg.n_core,
        cfg.n_coda,
        cfg.n_loops,
        cfg.effective_layers(),
        cfg.seq_len,
        cfg.batch_size,
        cfg.m(),
        trainer.param_count()
    );
    println!(
        "Optimizer:  GPU-resident Lion Slim (lion_slim.comp, state = {:.2} MB, {:.3} B/param)",
        trainer.optim_state_bytes() as f64 / (1024.0 * 1024.0),
        trainer.optim_state_bytes() as f64 / trainer.param_count() as f64
    );

    let m = cfg.m();
    let warmup_steps = 50usize.min((total_steps / 5).max(1));
    let mut avg_bytes_per_patch = 1.0f64;
    let init_loss: f64;
    let final_loss: f64;
    let train_secs: f64;
    let steps_to_run = total_steps.saturating_sub(start_step);
    let total_patches_processed = steps_to_run * m;

    if cli.blt_chat {
        let jsonl_path = cli
            .jsonl_path
            .unwrap_or_else(|| repo_root.join("target").join("bonsai_chat_distill.jsonl"));
        let corpus = BltChatCorpus::build(Some(&jsonl_path), cfg.seq_len, cfg.vocab_size, 256)?;
        avg_bytes_per_patch = corpus.stats.avg_bytes_per_patch;
        println!(
            "BLT Corpus: {} convs, {} raw bytes -> {} patches (avg_bytes_per_patch={:.3}, {} seqs)",
            corpus.stats.num_conversations,
            corpus.stats.total_bytes,
            corpus.stats.total_patches,
            avg_bytes_per_patch,
            corpus.num_seqs
        );

        let eval_batch = corpus.prepare_batch(0, cfg.batch_size);
        let (l0, _) = trainer.evaluate_batch(&eval_batch)?;
        init_loss = l0;
        println!("Step    0 | train_loss={:.4}", init_loss);

        let use_async = cli.ram_budget_mb > 100;
        println!(
            "Prefetch:   {}",
            if use_async {
                "double-buffered AsyncBatchPrefetcher (std::thread ring)"
            } else {
                "single-buffer streaming (<= 100 MiB RSS mode)"
            }
        );

        let train_t0 = Instant::now();
        if use_async {
            let prefetcher = AsyncBatchPrefetcher::spawn(corpus.clone(), cfg.batch_size, total_steps, 4);
            for step in 1..=total_steps {
                let lr = cosine_lr_with_warmup(step, total_steps, base_lr, min_lr, warmup_steps);
                let batch = prefetcher.next_batch()?;
                let read_loss = step % log_every == 0 || step == total_steps;
                let metrics = trainer.train_step_gpu(&batch, lr, read_loss)?;
                if read_loss {
                    let elapsed = train_t0.elapsed().as_secs_f64();
                    let patch_tok_s = (step * m) as f64 / elapsed.max(1e-6);
                    let eff_byte_tok_s = patch_tok_s * avg_bytes_per_patch;
                    let rss = self_rss();
                    println!(
                        "Step {:4} | lr={:.5} | loss={:.4} | patch={:.0} tok/s | eff_byte={:.0} tok/s | PeakRSS={:.2} MiB",
                        step,
                        lr,
                        metrics.loss,
                        patch_tok_s,
                        eff_byte_tok_s,
                        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
            }
        } else {
            let n_batches = (corpus.num_seqs / cfg.batch_size).max(1);
            for step in 1..=total_steps {
                let lr = cosine_lr_with_warmup(step, total_steps, base_lr, min_lr, warmup_steps);
                let bi = (step - 1) % n_batches;
                let batch = corpus.prepare_batch(bi * cfg.batch_size, cfg.batch_size);
                let read_loss = step % log_every == 0 || step == total_steps;
                let metrics = trainer.train_step_gpu(&batch, lr, read_loss)?;
                if read_loss {
                    let elapsed = train_t0.elapsed().as_secs_f64();
                    let patch_tok_s = (step * m) as f64 / elapsed.max(1e-6);
                    let eff_byte_tok_s = patch_tok_s * avg_bytes_per_patch;
                    let rss = self_rss();
                    println!(
                        "Step {:4} | lr={:.5} | loss={:.4} | patch={:.0} tok/s | eff_byte={:.0} tok/s | PeakRSS={:.2} MiB",
                        step,
                        lr,
                        metrics.loss,
                        patch_tok_s,
                        eff_byte_tok_s,
                        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
            }
        }
        train_secs = train_t0.elapsed().as_secs_f64();
        let (lf, _) = trainer.evaluate_batch(&eval_batch)?;
        final_loss = lf;
    } else {
        let mut train_shard = match &effective_train_shard {
            Some(p) => ShardSource::open_file(p)?,
            None => {
                let mut gen = DatasetGenerator::new(&trie, 2026_01);
                let samples = gen.gen_mixed_batch(256);
                ShardSource::InMemory(PackedShard::pack(&samples, cfg.seq_len))
            }
        };
        let mut val_shard = match &effective_val_shard {
            Some(p) => Some(ShardSource::open_file(p)?),
            None => None,
        };
        let (l0, _, _) = trainer.evaluate_source(&mut train_shard, 2)?;
        init_loss = l0;
        if let Some(ref mut vs) = val_shard {
            let (v0, _, _) = trainer.evaluate_source(vs, 4)?;
            println!("Step    0 | train_loss={:.4} | val_loss={:.4}", init_loss, v0);
        } else {
            println!("Step    0 | train_loss={:.4}", init_loss);
        }

        let mut batch_toks = vec![0u16; m];
        let mut batch_masks = vec![0u8; m];
        let n_train_batches = (train_shard.num_seqs() / cfg.batch_size).max(1);
        let train_t0 = Instant::now();
        let mut val_eval_secs = 0.0f64;

        for step in (start_step + 1)..=total_steps {
            let lr = cosine_lr_with_warmup(step, total_steps, base_lr, min_lr, warmup_steps);
            let bi = (step - 1) % n_train_batches;
            train_shard.read_batch(
                bi * cfg.batch_size,
                cfg.batch_size,
                cfg.seq_len,
                &mut batch_toks,
                &mut batch_masks,
            )?;
            let batch = prepare_batch_from_u16(
                &batch_toks,
                &batch_masks,
                cfg.batch_size,
                cfg.seq_len,
                cfg.vocab_size,
            );
            let read_loss = step % log_every == 0 || step == total_steps;
            let metrics = trainer.train_step_gpu(&batch, lr, read_loss)?;
            if read_loss {
                let elapsed = (train_t0.elapsed().as_secs_f64() - val_eval_secs).max(1e-6);
                let tok_s = ((step - start_step) * m) as f64 / elapsed;
                let rss = self_rss();
                if let Some(ref mut vs) = val_shard {
                    let vt0 = Instant::now();
                    let (vl, _, _) = trainer.evaluate_source(vs, 4)?;
                    val_eval_secs += vt0.elapsed().as_secs_f64();
                    println!(
                        "Step {:4} | lr={:.5} | loss={:.4} | val_loss={:.4} | {:.0} tok/s | PeakRSS={:.2} MiB",
                        step,
                        lr,
                        metrics.loss,
                        vl,
                        tok_s,
                        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
                    );
                } else {
                    println!(
                        "Step {:4} | lr={:.5} | loss={:.4} | {:.0} tok/s | PeakRSS={:.2} MiB",
                        step,
                        lr,
                        metrics.loss,
                        tok_s,
                        rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
                    );
                }
            }
            if cli.ckpt_every > 0 && step % cli.ckpt_every == 0 {
                if let Some(ref ckpt_path) = cli.save_ckpt {
                    let bytes = trainer.save_checkpoint(ckpt_path, step)?;
                    println!(
                        "[ckpt] saved {} ({:.2} MiB) at step {}",
                        ckpt_path.display(),
                        bytes as f64 / (1024.0 * 1024.0),
                        step
                    );
                }
            }
        }
        train_secs = (train_t0.elapsed().as_secs_f64() - val_eval_secs).max(1e-6);
        let (lf, _, _) = trainer.evaluate_source(&mut train_shard, 2)?;
        final_loss = lf;
        if let Some(ref mut vs) = val_shard {
            let (vf, _, _) = trainer.evaluate_source(vs, 8)?;
            println!("Final val_loss={:.4}", vf);
        }
    }

    let patch_tok_s = total_patches_processed as f64 / train_secs.max(1e-6);
    let eff_byte_tok_s = patch_tok_s * avg_bytes_per_patch;

    // Save final checkpoint if requested
    if let Some(ref ckpt_path) = cli.save_ckpt {
        let bytes = trainer.save_checkpoint(ckpt_path, total_steps)?;
        println!(
            "[ckpt] saved final {} ({:.2} MiB) at step {}",
            ckpt_path.display(),
            bytes as f64 / (1024.0 * 1024.0),
            total_steps
        );
    }

    // Stream trained weights into MEI1 cartridge on disk
    let mei_bytes = trainer.export_mei_cartridge_to_file(&trie, &out_path)?;

    let peak_vram_bytes = trainer.peak_vram_bytes();
    let peak_vram_mib = peak_vram_bytes as f64 / (1024.0 * 1024.0);
    let rss = self_rss();
    let peak_rss_bytes = rss.peak_working_set_bytes;
    let peak_rss_mib = peak_rss_bytes as f64 / (1024.0 * 1024.0);

    println!("\n=== Final Training Summary ===");
    println!("Loss:                 {:.4} -> {:.4}", init_loss, final_loss);
    println!("patch_tok_per_sec:    {:.1}", patch_tok_s);
    println!("avg_bytes_per_patch:  {:.3}", avg_bytes_per_patch);
    println!("effective_byte_tok/s: {:.1}", eff_byte_tok_s);
    println!(
        "peak_host_rss_bytes:  {} B ({:.2} MiB, budget <= {} MiB)",
        peak_rss_bytes, peak_rss_mib, cli.ram_budget_mb
    );
    println!(
        "peak_vram_bytes:      {} B ({:.2} MiB, limit < 1024 MiB)",
        peak_vram_bytes, peak_vram_mib
    );
    println!(
        "MEI1 Export:          {} ({:.2} MiB, CRC32 verified, total {:.2}s)",
        out_path.display(),
        mei_bytes as f64 / (1024.0 * 1024.0),
        t_start.elapsed().as_secs_f64()
    );

    let budget_bytes = (cli.ram_budget_mb as u64) * 1024 * 1024;
    if peak_rss_bytes > budget_bytes {
        return Err(format!(
            "Peak Host RSS gate failed: {peak_rss_bytes} B ({peak_rss_mib:.2} MiB) > {} MiB",
            cli.ram_budget_mb
        ));
    }
    if peak_vram_bytes >= 1024 * 1024 * 1024 {
        return Err(format!(
            "Peak VRAM gate failed: {peak_vram_bytes} B ({peak_vram_mib:.2} MiB) >= 1024 MiB"
        ));
    }

    println!("TRAINING COMPLETE!");
    Ok(())
}

fn cosine_lr_with_warmup(
    step: usize,
    total_steps: usize,
    base_lr: f64,
    min_lr: f64,
    warmup_steps: usize,
) -> f64 {
    if total_steps <= 1 {
        return base_lr;
    }
    let warmup = warmup_steps.min(total_steps / 2);
    if warmup > 0 && step <= warmup {
        return base_lr * (step as f64 / warmup as f64);
    }
    let decay_steps = (total_steps - warmup).max(1);
    let progress = (step - warmup) as f64 / decay_steps as f64;
    min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
}
