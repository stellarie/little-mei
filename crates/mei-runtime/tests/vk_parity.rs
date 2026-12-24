//! Integration test for Vulkan GPU-resident decode parity (separate process so loading
//! the Vulkan ICD does not pollute the CPU `P5` `<= 90 MiB` PeakWorkingSetSize unit tests).

use std::path::PathBuf;

use little_vk::host::VkCtx;
use mei_core::format::{write_cartridge, MeiCartridgeRef, MeiFlags, SectionId};
use mei_core::trie::CompactTrie;
use mei_runtime::cpu::CpuRuntime;
use mei_runtime::model::{compact_4m_config, write_synthetic_cartridge, MeiModel};
use mei_runtime::vk::VkRuntime;

fn cosine_sim(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot += (x as f64) * (y as f64);
        na += (x as f64) * (x as f64);
        nb += (y as f64) * (y as f64);
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-12)
}

#[test]
fn vk_gpu_resident_matches_cpu_on_640m_flags_0x7b() {
    let vk_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("..")
        .join("little-infer")
        .join("vulkan");
    let ctx = match VkCtx::new(0, 0, true) {
        Ok(c) => c,
        Err(_) => return, // Skip gracefully on headless machines without Vulkan GPU
    };

    // Build a synthetic 4M cartridge upgraded with full 640M flags=0x7b:
    // Q8_KV_CACHE | QK_NORM | UNTIED_LOOP_NORMS | LEARNED_LOOP_ALPHA + rope_theta=50000
    let cfg = compact_4m_config();
    let tmp_path = std::env::temp_dir().join("mei_vk_parity_4m.mei");
    write_synthetic_cartridge(&cfg, &tmp_path).expect("write 4m");
    let bytes = std::fs::read(&tmp_path).expect("read 4m");
    let _ = std::fs::remove_file(&tmp_path);

    let cart = MeiCartridgeRef::parse(&bytes).expect("parse 4m");
    let mut cfg7b = cfg;
    cfg7b.flags |= MeiFlags::Q8_KV_CACHE
        | MeiFlags::QK_NORM
        | MeiFlags::UNTIED_LOOP_NORMS
        | MeiFlags::LEARNED_LOOP_ALPHA;
    cfg7b.default_loops = 4;
    cfg7b.max_loops = 4;
    cfg7b.rope_theta_bits = 50000.0f32.to_bits();

    let d = cfg7b.d_model as usize;
    let hd = cfg7b.head_dim as usize;
    let total_layers = (cfg7b.n_prelude + cfg7b.n_core + cfg7b.n_coda) as usize;
    let mut rms_bytes = cart.section(SectionId::RmsNormF32).unwrap().to_vec();
    for l in 0..total_layers {
        for j in 0..hd {
            let qv = 0.85 + 0.005 * ((l + j) % 20) as f32;
            rms_bytes.extend_from_slice(&qv.to_le_bytes());
        }
        for j in 0..hd {
            let kv = 1.10 - 0.004 * ((l + j) % 20) as f32;
            rms_bytes.extend_from_slice(&kv.to_le_bytes());
        }
    }
    for lp in 1..(cfg7b.max_loops as usize) {
        for j in 0..d {
            let nv = 0.90 + 0.05 * (lp as f32) + 0.001 * (j % 17) as f32;
            rms_bytes.extend_from_slice(&nv.to_le_bytes());
        }
    }
    for &a in &[1.0f32, 0.72, 0.58, 0.41] {
        rms_bytes.extend_from_slice(&a.to_le_bytes());
    }

    let trie_b = CompactTrie::p0_default().to_bytes();
    let blob7b = write_cartridge(
        &cfg7b,
        &[
            (SectionId::Trie, &trie_b),
            (SectionId::TiedQ8Embed, cart.section(SectionId::TiedQ8Embed).unwrap()),
            (SectionId::PreludeT2, cart.section(SectionId::PreludeT2).unwrap()),
            (SectionId::CoreT2, cart.section(SectionId::CoreT2).unwrap()),
            (SectionId::CodaT2, cart.section(SectionId::CodaT2).unwrap()),
            (SectionId::RmsNormF32, &rms_bytes),
        ],
    );

    let model = MeiModel::from_cartridge_bytes(&blob7b).expect("parse 0x7b model");
    let loops = cfg7b.default_loops as usize;
    let mut cpu = CpuRuntime::new(&model, 1, loops);
    let mut vk = VkRuntime::new(&ctx, &vk_root, &model, 1, loops).expect("init VkRuntime");

    let prompt = [1u32, 5, 17, 42, 100];
    let cpu_tok0 = cpu.prefill(&prompt);
    let vk_tok0 = vk.prefill(&prompt).expect("vk prefill");
    assert_eq!(cpu_tok0, vk_tok0, "prefill argmax mismatch on flags=0x7b");

    let cos = cosine_sim(cpu.last_logits(), vk.last_logits());
    assert!(cos > 0.999, "prefill logits cosine_sim too low: {cos}");

    let mut c_cur = cpu_tok0;
    let mut v_cur = vk_tok0;
    let mut c_next = [0u32; 1];
    let mut v_next = [0u32; 1];
    for step in 0..8 {
        cpu.decode_step(&[c_cur], &mut c_next);
        vk.decode_step(&[v_cur], &mut v_next).expect("vk decode_step");
        let step_cos = cosine_sim(cpu.last_logits(), vk.last_logits());
        assert!(
            step_cos > 0.998,
            "decode step {step} logits cosine_sim too low: {step_cos}"
        );
        assert_eq!(
            c_next[0], v_next[0],
            "decode step {step} argmax mismatch: cpu={} vk={}",
            c_next[0], v_next[0]
        );
        c_cur = c_next[0];
        v_cur = v_next[0];
    }
}
