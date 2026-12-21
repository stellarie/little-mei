//! `mei-train`: Zero-Python native Rust + `little-vk` Looped `t2` QAT Trainer.
//!
//! Supports:
//! - `--arch micro` (fast unit/smoke tests) and `--arch 100m` (`107.1M`, `d=1024, f=3072,
//!   n_heads=16, n_kv_heads=1, head_dim=64, 1+7+1, 2 loops, V=2048`)
//! - `--train-shard <path.meis>` / `--val-shard <path.meis>` (disk-streaming `MEIS` shards,
//!   O(batch) Host RSS)
//! - `--out <path.mei>` (streaming `MEI1` cartridge export, `~31 MB` for `107.1M`)
//! - `--steps N`, `--lr <f64>`, `--log-every N`

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use little_vk::host::VkCtx;
use mei_core::{CompactTrie, DatasetGenerator, PackedShard};
use mei_train::mem::self_rss;
use mei_train::model::{LoopedT2Trainer, TrainConfig};
use mei_train::shard::ShardSource;

struct CliArgs {
    arch: String,
    train_shard: Option<PathBuf>,
    val_shard: Option<PathBuf>,
    out_path: Option<PathBuf>,
    steps: Option<usize>,
    lr: Option<f64>,
    log_every: Option<usize>,
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut cli = CliArgs {
        arch: "micro".to_string(),
        train_shard: None,
        val_shard: None,
        out_path: None,
        steps: None,
        lr: None,
        log_every: None,
    };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" => {
                i += 1;
                cli.arch = args.get(i).ok_or("--arch requires a value")?.clone();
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
            "--help" | "-h" => {
                println!(
                    "Usage: mei-train [--arch micro|100m] [--train-shard <path.meis>] \
                     [--val-shard <path.meis>] [--out <path.mei>] [--steps N] [--lr F] [--log-every N]"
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

    let (cfg, default_steps, default_lr, default_log_every, default_out) = match cli.arch.as_str() {
        "micro" => (
            TrainConfig::micro(),
            400usize,
            1.5e-3f64,
            50usize,
            "trained_specialist.mei",
        ),
        "100m" | "100M" => (
            TrainConfig::arch_100m(),
            200usize,
            3.0e-4f64,
            10usize,
            "chat_100m.mei",
        ),
        other => return Err(format!("unsupported --arch '{other}' (use 'micro' or '100m')")),
    };

    let total_steps = cli.steps.unwrap_or(default_steps);
    let base_lr = cli.lr.unwrap_or(default_lr);
    let min_lr = base_lr * 0.1;
    let log_every = cli.log_every.unwrap_or(default_log_every).max(1);

    let out_path = cli.out_path.unwrap_or_else(|| {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("target")
            .join(default_out)
    });

    let trie = CompactTrie::p0_default();

    let mut train_shard = match &cli.train_shard {
        Some(p) => ShardSource::open_file(p)?,
        None => {
            let mut gen = DatasetGenerator::new(&trie, 2026_01);
            let samples = gen.gen_mixed_batch(256);
            ShardSource::InMemory(PackedShard::pack(&samples, cfg.seq_len))
        }
    };

    let mut val_shard = match &cli.val_shard {
        Some(p) => Some(ShardSource::open_file(p)?),
        None => {
            let mut gen = DatasetGenerator::new(&trie, 2026_99);
            let samples = gen.gen_mixed_batch(64);
            Some(ShardSource::InMemory(PackedShard::pack(&samples, cfg.seq_len)))
        }
    };

    let vulkan_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("little-infer")
        .join("vulkan");

    let ctx = VkCtx::new(0, 0, true)?;
    let dev_info = ctx.info()?;
    let mut trainer = LoopedT2Trainer::new(&ctx, &vulkan_root, cfg, 42)?;

    println!("=== mei-train: Native Rust + little-vk Looped t2 QAT Trainer ===");
    println!("Arch: {}", cli.arch);
    println!("GPU:  {}", dev_info.name);
    println!(
        "Model: V={}, D={}, F={}, H={}, KV_H={}, layers={}+{}+{} ({} loops, {} eff), seq_len={}, batch={}, params={}",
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
        trainer.param_count()
    );
    println!(
        "Optimizer: DeviceSlimOptim (lion_slim.comp, state = {:.2} MB, {:.3} B/param)",
        trainer.optim_state_bytes() as f64 / (1024.0 * 1024.0),
        trainer.optim_state_bytes() as f64 / trainer.param_count() as f64
    );
    println!(
        "Train shard: {} seqs (seq_len={})",
        train_shard.num_seqs(),
        train_shard.seq_len()
    );
    if let Some(vs) = &val_shard {
        println!("Val shard:   {} seqs (seq_len={})", vs.num_seqs(), vs.seq_len());
    }

    let (init_train_loss, init_train_acc, _) = trainer.evaluate_source(&mut train_shard, 2)?;
    let (init_val_loss, init_val_acc) = if let Some(vs) = val_shard.as_mut() {
        let (l, a, _) = trainer.evaluate_source(vs, 2)?;
        (l, a)
    } else {
        (init_train_loss, init_train_acc)
    };
    println!(
        "Step    0 | train_loss={:.4} train_acc={:5.2}% | val_loss={:.4} val_acc={:5.2}%",
        init_train_loss,
        init_train_acc * 100.0,
        init_val_loss,
        init_val_acc * 100.0
    );

    let m = cfg.m();
    let mut batch_toks = vec![0u16; m];
    let mut batch_masks = vec![0u8; m];
    let n_train_batches = (train_shard.num_seqs() / cfg.batch_size).max(1);

    let train_t0 = Instant::now();
    let mut total_tokens_processed = 0usize;

    for step in 1..=total_steps {
        let progress = (step - 1) as f64 / total_steps.max(1) as f64;
        let lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos());

        let bi = (step - 1) % n_train_batches;
        train_shard.read_batch(
            bi * cfg.batch_size,
            cfg.batch_size,
            cfg.seq_len,
            &mut batch_toks,
            &mut batch_masks,
        )?;

        let metrics = trainer.train_step(&batch_toks, &batch_masks, lr, 1.0)?;
        total_tokens_processed += m;

        if step % log_every == 0 || step == total_steps {
            let (val_loss, val_acc) = if let Some(vs) = val_shard.as_mut() {
                let (l, a, _) = trainer.evaluate_source(vs, 2)?;
                (l, a)
            } else {
                (metrics.loss, metrics.acc)
            };
            let elapsed = train_t0.elapsed().as_secs_f64();
            let tok_s = total_tokens_processed as f64 / elapsed.max(1e-6);
            let rss = self_rss();
            println!(
                "Step {:4} | lr={:.5} | train_loss={:.4} train_acc={:5.2}% | val_loss={:.4} val_acc={:5.2}% | {:.0} tok/s | PeakRSS={:.2} MB",
                step,
                lr,
                metrics.loss,
                metrics.acc * 100.0,
                val_loss,
                val_acc * 100.0,
                tok_s,
                rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0)
            );
        }
    }

    let train_secs = train_t0.elapsed().as_secs_f64();
    let train_tok_s = total_tokens_processed as f64 / train_secs.max(1e-6);

    let (final_train_loss, final_train_acc, _) = trainer.evaluate_source(&mut train_shard, 4)?;
    let (final_val_loss, final_val_acc, val_active) = if let Some(vs) = val_shard.as_mut() {
        trainer.evaluate_source(vs, 4)?
    } else {
        (final_train_loss, final_train_acc, 0)
    };

    // Stream trained weights into MEI1 cartridge on disk (O(1) extra host RAM)
    let mei_bytes = trainer.export_mei_cartridge_to_file(&trie, &out_path)?;

    let peak_vram_bytes = ctx.peak_device_bytes();
    let peak_vram_mb = peak_vram_bytes as f64 / (1024.0 * 1024.0);
    let rss = self_rss();
    let peak_rss_mb = rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0);

    println!("\n=== Final Training Summary ===");
    println!(
        "Loss:       train {:.4} -> {:.4} | val {:.4} -> {:.4}",
        init_train_loss, final_train_loss, init_val_loss, final_val_loss
    );
    println!(
        "Accuracy:   train {:.2}% -> {:.2}% | val {:.2}% -> {:.2}% ({} active tokens)",
        init_train_acc * 100.0,
        final_train_acc * 100.0,
        init_val_acc * 100.0,
        final_val_acc * 100.0,
        val_active
    );
    println!(
        "Throughput: {:.1} tok/s ({:.2}s total)",
        train_tok_s,
        t_start.elapsed().as_secs_f64()
    );
    println!("Peak VRAM:  {:.2} MB", peak_vram_mb);
    println!("Peak RSS:   {:.2} MB (limit <= 100 MB)", peak_rss_mb);
    println!(
        "MEI1 Export: {} ({:.2} MB, CRC32 verified)",
        out_path.display(),
        mei_bytes as f64 / (1024.0 * 1024.0)
    );

    if peak_rss_mb > 100.0 {
        return Err(format!(
            "Peak Host RSS gate failed: {peak_rss_mb:.2} MB > 100 MB"
        ));
    }

    println!("TRAINING COMPLETE!");
    Ok(())
}
