<div align="center">

# ♡ little-mei ♡

**Modular sub-100 MB ternary specialist models on little-stack~**

`stellarie/little-mei` (≧∀≦)

</div>

> Architecture and design prototype. No runnable binary or training code is committed yet.
> Read the full master architecture & engineering specification in **[docs/PLAN.md](docs/PLAN.md)**.

## What is this?

`little-mei` is a modular, zero-Python inference and specialist-training design built on [little-stack](https://github.com/stellarie/little-stack).

It combines two parts:

- **Rust orchestrator + C/SPIR-V kernels (`little-mei`).** Runs one `mmap`-mapped `.mei` cartridge at a time under a hard `<= 100 MB` resident RAM ceiling using `little-gemm` (`t2`/`q8`) C kernels for inference and `little-vk` (Vulkan 1.3 SPIR-V) for zero-Python training.
- **Swappable `.mei` specialist cartridges.** Independent domain models (`chat.mei`, `math.mei`, `code.mei`, `arch.mei`) with per-specialist 2,048-token compact tries, routed over `<|call:name|>` tags.

You chat with `chat.mei` as the front door, and the Rust orchestrator swaps in specialist cartridges or deterministic tools on demand ♡

<p align="center"><img src="docs/architecture.png" alt="Architecture of little-mei showing the native C orchestrator at the top, a 100 MB resident RAM box containing L1 circular KV, L2 summary state, one active mmap-mapped .mei cartridge, and little-gemm C kernels in the middle, and on-disk specialist cartridges chat.mei, math.mei, code.mei, arch.mei, plus tools and L3 external memory at the bottom." width="860"></p>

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

## License

MIT © stellarie. Made with ♡ (≧∀≦)
