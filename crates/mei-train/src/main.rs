//! `mei-train`: Zero-Python native Rust + `little-vk` Looped `t2` QAT Specialist Trainer.
//!
//! Streams verified packed shards from `mei_core::DatasetGenerator` (`V=2,048`, assistant-only
//! loss masks), trains a compact looped `t2` QAT transformer using `little-vk` (`t2_qat_quant`,
//! `DeviceSlimOptim` 8-bit Lion, per-loop checkpointing) until training & held-out loss `< 1.0`
//! and high held-out accuracy, measures Peak VRAM `< 1 GB` and Peak Host RSS `<= 100 MB`,
//! exports `target/trained_specialist.mei`, and verifies round-trip load + generation.

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use little_vk::host::VkCtx;
use mei_core::{CompactTrie, DatasetGenerator, MeiCartridgeRef, PackedShard, TOK_ASSISTANT};
use mei_train::mem::self_rss;
use mei_train::model::{roundtrip_generate_from_mei, LoopedT2Trainer, TrainConfig};

fn main() -> Result<(), String> {
    let t_start = Instant::now();
    let cfg = TrainConfig::compact_specialist();
    let trie = CompactTrie::p0_default();

    // Generate deterministic training & held-out verification shards (zero Python)
    let mut train_gen = DatasetGenerator::new(&trie, 2026_01);
    let train_samples = train_gen.gen_mixed_batch(512);
    let train_shard = PackedShard::pack(&train_samples, cfg.seq_len);

    let mut val_gen = DatasetGenerator::new(&trie, 2026_99);
    let val_samples = val_gen.gen_mixed_batch(128);
    let val_shard = PackedShard::pack(&val_samples, cfg.seq_len);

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
    println!("GPU: {}", dev_info.name);
    println!(
        "Model: V={}, D={}, F={}, H={}, loops={}, seq_len={}, batch={}, params={}",
        cfg.vocab_size,
        cfg.d_model,
        cfg.d_ff,
        cfg.n_heads,
        cfg.n_loops,
        cfg.seq_len,
        cfg.batch_size,
        trainer.param_count()
    );
    println!(
        "Optimizer: DeviceSlimOptim (lion_slim.comp, state = {:.2} KB, {:.3} B/param)",
        trainer.optim_state_bytes() as f64 / 1024.0,
        trainer.optim_state_bytes() as f64 / trainer.param_count() as f64
    );
    println!(
        "Shards: train={} seqs ({} tokens), val={} seqs ({} tokens)",
        train_shard.num_seqs,
        train_shard.tokens.len(),
        val_shard.num_seqs,
        val_shard.tokens.len()
    );

    let (init_train_loss, init_train_acc, _) = trainer.evaluate_shard(&train_shard, 4)?;
    let (init_val_loss, init_val_acc, _) = trainer.evaluate_shard(&val_shard, 4)?;
    println!(
        "Step    0 | train_loss={:.4} train_acc={:5.2}% | val_loss={:.4} val_acc={:5.2}%",
        init_train_loss,
        init_train_acc * 100.0,
        init_val_loss,
        init_val_acc * 100.0
    );

    let total_steps = 400usize;
    let base_lr = 1.5e-3f64;
    let min_lr = 1.5e-4f64;
    let m = cfg.m();
    let n_train_batches = (train_shard.num_seqs / cfg.batch_size).max(1);

    let train_t0 = Instant::now();
    let mut total_tokens_processed = 0usize;

    for step in 1..=total_steps {
        let progress = (step - 1) as f64 / total_steps as f64;
        let lr = min_lr + 0.5 * (base_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos());

        let bi = (step - 1) % n_train_batches;
        let start = bi * m;
        let toks = &train_shard.tokens[start..start + m];
        let masks = &train_shard.masks[start..start + m];

        let metrics = trainer.train_step(toks, masks, lr, 1.0)?;
        total_tokens_processed += m;

        if step % 50 == 0 || step == total_steps {
            let (val_loss, val_acc, _) = trainer.evaluate_shard(&val_shard, 4)?;
            let elapsed = train_t0.elapsed().as_secs_f64();
            let tok_s = total_tokens_processed as f64 / elapsed;
            println!(
                "Step {:4} | lr={:.5} | train_loss={:.4} train_acc={:5.2}% | val_loss={:.4} val_acc={:5.2}% | {:.0} tok/s",
                step,
                lr,
                metrics.loss,
                metrics.acc * 100.0,
                val_loss,
                val_acc * 100.0,
                tok_s
            );
        }
    }

    let train_secs = train_t0.elapsed().as_secs_f64();
    let train_tok_s = total_tokens_processed as f64 / train_secs;

    let (final_train_loss, final_train_acc, _) = trainer.evaluate_shard(&train_shard, 8)?;
    let (final_val_loss, final_val_acc, val_active) = trainer.evaluate_shard(&val_shard, 8)?;

    // Export trained weights into MEI1 cartridge
    let out_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("trained_specialist.mei");
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
    }
    let mei_blob = trainer.export_mei_cartridge(&trie)?;
    fs::write(&out_path, &mei_blob).map_err(|e| format!("write MEI1 failed: {e}"))?;

    // Verify round-trip parse + greedy generation from exported MEI1 cartridge
    let disk_blob = fs::read(&out_path).map_err(|e| format!("read MEI1 failed: {e}"))?;
    let parsed = MeiCartridgeRef::parse(&disk_blob).map_err(|e| format!("MEI1 parse: {e}"))?;

    // Pick a held-out sample prompt up to TOK_ASSISTANT
    let sample = &val_samples[0];
    let assist_pos = sample
        .tokens
        .iter()
        .position(|&t| t == TOK_ASSISTANT)
        .unwrap_or(8);
    let prompt_toks = &sample.tokens[..=assist_pos];
    let gen_toks = roundtrip_generate_from_mei(&disk_blob, prompt_toks, 32)?;

    let peak_vram_bytes = ctx.peak_device_bytes();
    let peak_vram_mb = peak_vram_bytes as f64 / (1024.0 * 1024.0);
    let rss = self_rss();
    let peak_rss_mb = rss.peak_working_set_bytes as f64 / (1024.0 * 1024.0);

    println!("\n=== Final Verification Summary ===");
    println!(
        "Loss:       train {:.4} -> {:.4} | held-out {:.4} -> {:.4}",
        init_train_loss, final_train_loss, init_val_loss, final_val_loss
    );
    println!(
        "Accuracy:   train {:.2}% -> {:.2}% | held-out {:.2}% -> {:.2}% ({} active tokens)",
        init_train_acc * 100.0,
        final_train_acc * 100.0,
        init_val_acc * 100.0,
        final_val_acc * 100.0,
        val_active
    );
    println!("Throughput: {:.1} tok/s ({:.2}s total)", train_tok_s, t_start.elapsed().as_secs_f64());
    println!("Peak VRAM:  {:.2} MB (limit < 1024 MB)", peak_vram_mb);
    println!("Peak RSS:   {:.2} MB (limit <= 100 MB)", peak_rss_mb);
    println!(
        "MEI1 Export: {} ({} bytes, {} sections, CRC32 verified)",
        out_path.display(),
        disk_blob.len(),
        parsed.entries().len()
    );
    println!(
        "Round-trip Prompt: {}",
        trie.decode_to_string(prompt_toks)
    );
    println!(
        "Round-trip Output: {}",
        trie.decode_to_string(&gen_toks)
    );

    // Enforce acceptance gates
    if final_train_loss >= 1.0 || final_val_loss >= 1.0 {
        return Err(format!(
            "Loss gate failed: train={final_train_loss:.4}, val={final_val_loss:.4} (must be < 1.0)"
        ));
    }
    if final_val_acc < 0.85 {
        return Err(format!(
            "Held-out accuracy gate failed: {:.2}% (must be >= 85%)",
            final_val_acc * 100.0
        ));
    }
    if peak_vram_mb >= 1024.0 {
        return Err(format!("Peak VRAM gate failed: {peak_vram_mb:.2} MB >= 1024 MB"));
    }
    if peak_rss_mb > 100.0 {
        return Err(format!("Peak Host RSS gate failed: {peak_rss_mb:.2} MB > 100 MB"));
    }

    println!("ALL GATES PASSED!");
    Ok(())
}
