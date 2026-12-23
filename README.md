<div align="center">

# ♡ little-mei ♡

**Modular sub-100 MB ternary specialist models on little-stack~**

English · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-mei` (≧∀≦)

</div>

> Read the full architecture and engineering specification in **[docs/PLAN.md](docs/PLAN.md)**.

## What is this?

`little-mei` is a modular, zero-Python inference and specialist-training workspace built on [little-stack](https://github.com/stellarie/little-stack).

It combines two parts:

- **Rust workspace + native kernels (`little-mei`).** Runs one `mmap`-mapped `.mei` cartridge at a time under a `<= 100 MB` resident RAM ceiling using `little-gemm` (`t2`/`q8`) C kernels on CPU and `little-vk` (Vulkan 1.3 SPIR-V) on GPU.
- **Swappable `.mei` specialist cartridges.** Independent domain models (`chat.mei`, `math.mei`, `code.mei`, `logic.mei`, `arch.mei`) with per-specialist 2,048-token compact tries or BLT entropy patches, routed over `<|call:name|>` tags with zero-overlap `mmap` swapping.

You chat with `chat.mei` as the front door, and the orchestrator swaps in specialist cartridges or deterministic verifiers on demand ♡

<p align="center"><img src="docs/full_pipeline.png" alt="End-to-end little-stack and little-mei pipeline from dataset retrieval and training through zero-overlap cartridge routing and native CPU or Vulkan decoding." width="860"></p>

<p align="center"><img src="docs/architecture.png" alt="Architecture of little-mei showing the native orchestrator at the top, a 100 MB resident RAM box containing L1 circular KV, L2 summary state, one active mmap-mapped .mei cartridge, and little-gemm C kernels in the middle, and on-disk specialist cartridges chat.mei, math.mei, code.mei, arch.mei, plus tools and L3 external memory at the bottom." width="860"></p>

## Workspace crates

| Crate | Role |
|---|---|
| `mei-core` | `MEI1` 128-byte aligned cartridge format (CRC32, `mmap`), 2,048-token compact trie with byte fallback, and deterministic dataset generator. |
| `mei-runtime` | CPU (`little-gemm` `t2`/`q8`, AVX2+FMA Q8 KV attention, chunked prefill GEMM) and Vulkan (`little-vk`) cartridge runtime and chat CLI. |
| `mei-train` | Zero-Python Rust + `little-vk` looped `t2` QAT trainer (`micro`, `blt-compact`, `100m`, `--blt-chat`, `--loop-bptt`, `--ram-budget-mb`). |
| `mei-bonsai` | Native Rust + `little-vk` runner and batched distillation benchmark for `Ternary-Bonsai-8B-PQ2_0.gguf` with Vulkan GPU KV cache, GQA prefill/decode/verify kernels, and in-RAM GGUF tensor caching. |
| `mei-blt` | ~100M Byte Latent Transformer (BLT) with looped `t2` backbone, entropy patcher, O(1) hierarchical memory (L1/L2/L3), and cartridge swapper. |
| `mei-distill` | Concurrent HTTP distillation and evaluation harness for teacher-generated datasets. |
| `mei-gguf` | Streaming GGUF metadata and tensor inspector CLI. |

## Cartridge & training design

Each `.mei` cartridge pairs a compact 2,048-token longest-match trie (`<= 512 KiB`) with a tied `q8` embedding/head and a looped `t2` ternary backbone (`1` prelude, `6` shared core blocks looped `2–4` times, `1` coda).

<p align="center"><img src="docs/cartridge.png" alt="Diagram of a .mei cartridge forward pass from UTF-8 input through a compact 2K trie, tied q8 embedding, prelude, looped 6-block ternary core, coda, and tied q8 output head, above the offline staged training pipeline from verified data and teacher distillation through progressive QAT, cartridge export, and parity plus RSS gate checks." width="860"></p>

## Target budget (212M reference)

| Allocation | 2-loop default | 4-loop max | Notes |
|---|---:|---:|---|
| Ternary backbone (`209.19M` params) | `55.57 MB` | `55.57 MB` | `little_t2_gemm` (`2.125 bpw`) |
| Tied `q8` embed/head (`3.15M` params) | `3.34 MB` | `3.34 MB` | `little_q8_gemv` (`8.5 bpw`) |
| FP32 RMSNorm gains (`27.6K` params) | `0.11 MB` | `0.11 MB` | `2` per block + final + `loop_norm` |
| Compact 2K trie tokenizer | `0.52 MB` | `0.52 MB` | Exact byte fallback |
| L1 FP16 circular MQA KV (`W=2048`) | `7.34 MB` | `13.63 MB` | `1` KV head, `head_dim=64` |
| RoPE, scratch, L2/L3, Rust/C runtime est. | `16.20 MB` | `16.20 MB` | Preallocated native buffers |
| **Estimated peak RSS** | **~83.08 MB** | **~89.37 MB** | Strict `<= 100,000,000 B` ceiling |

## Validation ladder (´ ˘ `)

| Gate | Milestone | Pass condition |
|---|---|---|
| `P0` | Compact 2K trie tokenizer | Exact byte round-trip, `<= 4 MB` combined, `>= 2.0 B/token` on target domain |
| `P1–P3` | `18.75M` POC (`dense -> loops -> t2 QAT`) | Loops beat 1-loop baseline; `<= 10%` relative bpb regression on QAT |
| `P4–P5` | Rust + `little-gemm` runtime + synthetic `212M` RSS | `>= 98%` argmax parity; Windows `PeakWorkingSetSize <= 90 MB` |
| `P6–P9` | Verified distillation, O(1) context, `212M` trial | Held-out test gains, flat RSS over `100K` tokens, verified consumer VRAM fit |

## Verified 212M benchmarks

Measured on Windows with `mei-runtime` (`little-gemm` AVX2+FMA CPU backend) using `56.35 MB` `MEI1` cartridges and zero-overlap `mmap` specialist swapping:

| Metric | Verified result | Notes |
|---|---|---|
| `chat_212m.mei` | `56.35 MB`, `val_loss=0.6039` | Front-door chat + tool-routing orchestrator |
| `math_212m.mei` | `56.35 MB`, `val_loss=0.0273` | Word-problem -> symbolic expression specialist |
| `code_212m.mei` | `56.35 MB`, `val_loss=0.9500` | Python / Rust / C code specialist |
| Peak RSS (`PeakWorkingSetSize`) | **`66–70 MiB`** | Holds even across live zero-overlap specialist swaps (`<= 90 MiB` gate) |
| CPU decode speed | **`166–212 tok/s`** | `little_t2_gemm` + `little_q8_gemv` with single-load CRC32 verification |
| Tool routing & execution | **`5/5`** triggers · **`4/4`** exact Python/Rust/C · **`4/4`** live 6-turn chained-tool swaps | Two-tier symbolic math + `$ans` register + zero-overlap swap |

## Phase 1–2 runtime & training additions

- **`MeiLogic` deterministic verifier (`crates/mei-runtime/src/logic.rs`).** Zero-dependency 3-valued open-world (`YES` / `NO` / `UNKNOWN` / `CONFLICT`) Horn-clause + Modus Tollens verifier with classical negation, strict resource caps, and a pre-seeded FDA Big-9 allergen & dietary taxonomy micro-KB (`<|call:logic|>` / `--logic <logic.mei>`).
- **`640K` 4-tier `ContextManager` (`crates/mei-runtime/src/context.rs`).** L0 active KV (`85% -> 60%` hysteresis), L1 typed pinned facts + auto-pinner, L2 rolling episodic summary, L3 BM25-indexed archive, and a 3-slot `$ans` (`$ans`, `$ans1`, `$ans2`) numeric register for chained multi-turn math.
- **Vulkan GPU runtime (`crates/mei-runtime/src/vk.rs`).** Fixed causal GQA/MQA attention over the GPU KV cache with half-split RoPE parity.
- **640M & logic training (`colab/train_mei_cuda.py`).** Added `--arch 640m` (4-loop `t2` backbone) and `--stage logic` specialist training support.

## Interactive REPL

```powershell
$env:PATH = "e:\projects\little-stack\little-infer\gemm\build;e:\projects\little-stack\little-infer\vulkan\build;$env:PATH"
.\target\release\mei-runtime.exe `
  --chat target\chat_212m.mei `
  --math target\math_212m.mei `
  --code target\code_212m.mei `
  --max-tokens 160
```

## Develop

```bash
cargo check
cargo test
```

## License

MIT © stellarie. Made with ♡ (≧∀≦)
