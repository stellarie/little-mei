# AGENTS.md — little-mei

Working rules for all contributors and agents operating in `little-mei`.

## 1. Hard Technical Guardrails

- **Hard Resident RAM Ceiling (Inference & Training)**: Total host process RSS must stay `<= 100,000,000 bytes` (`95.37 MiB`) at all times (inference weights + tokenizer + KV + scratch + binary/heap, and training shard streaming + staging buffers). Target `<= 90 MB` on Windows `PeakWorkingSetSize` (`P5` gate) to preserve `>= 10 MB` safety margin.
- **Ambitious Training VRAM Ceiling**: Keep native `little-mei-train` + `little-vk` training `<= 1 GB VRAM` (and `<= 100 MB` host RAM) via streaming `mmap` shards, microbatch 1 + gradient accumulation, per-loop activation checkpointing, slim 8-bit/1-moment optimizer state, and (for `212M` target) fused in-place updates or block-streaming updates.
- **Zero Python / PyTorch / ONNX**: No Python interpreter, PyTorch, NumPy, or ONNX in inference, data tooling, or training. Use **Rust** for orchestration, `mmap` cartridge loading, tokenization, data generation/packing, and trainer control, calling existing **C / SPIR-V** kernels (`little-gemm`, `little-vk`) over `extern "C"` FFI.
- **CPU & Kernel Discipline**:
  - Keep all `t2` linear input dimensions `K` divisible by `128` (`little_t2_gemm` block size, zero padding waste).
  - Default to `threads = 1` on Windows MinGW CPU decode to avoid OpenMP fork-join overhead unless higher thread counts are benchmarked faster at target shapes.
  - Preallocate scratch buffers; never allocate per-token in the decode hot loop; never materialize full dense attention score matrices in RAM.
  - Keep crate dependencies minimal so builds stay fast and the static binary stays small.
- **One Active Cartridge in RAM**: Only one `.mei` cartridge may be resident in RAM at a time; swap specialists on `<|call:name|>` boundaries via lifetime-safe `mmap`.
- **`little-vk` Issues (Fail Fast & Hand Off)**: If any bug, missing shader/op, or driver/build issue is hit in `little-vk`, surface it immediately (exact error, failing op/shape, and root cause) instead of working around it silently, and suggest starting a dedicated session in `little-vk` with a ready-to-paste prompt.

## 2. Living Docs & Progress Hygiene

- **Keep Docs True in the Same Change**: Whenever a milestone completes, a dimension/format changes, or a gate (`P0`–`P9`) passes/fails, update `docs/PLAN.md` and `README.md` in the same commit.
- **Track Completed vs. Remaining Work**: Record completed gates, measured RSS/throughput numbers, and open decisions in `docs/PLAN.md` rather than relying on chat history.
- **Keep Diagrams Synced**: When architecture or pipeline stages change, update `docs/architecture.svg` / `docs/cartridge.svg`, re-render 2x PNGs (`--force-device-scale-factor=2`), and visually inspect the PNGs before committing.
- **No Unverified Claims**: Never document a command, benchmark, or RSS number unless it was actually run and observed.

## 3. Code, Testing & Git Standards

- **Deterministic Tests Only**: Every test (trie round-trip, `MEI1` header/CRC, circular KV wraparound, `t2`/`q8` numerical parity `>= 98%` argmax / `<= 1e-3` loss delta, RSS enforcement) must be deterministic and reproducible.
- **Branches**: Use `feat/<kebab>`, `bug/<kebab>`, or `hotfix/<kebab>`.
- **Commit Identity**: Author and commit solely as `stellarie <76443517+stellarie@users.noreply.github.com>` with no AI or tool attribution.
- **Never Commit Scratch**: Keep scratch notes, transcripts, and temporary binaries out of git.
