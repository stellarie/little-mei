# little-mei — Master Architecture & Engineering Plan

> **Status:** Design & specification phase. No runnable `little-mei` binary, `.mei` cartridge, or training driver is committed yet.
>
> **Existing `little-stack` components referenced by this plan:** `little-gemm` (C ternary/int8 GEMM/GEMV kernels), `little-vk` (Vulkan 1.3 SPIR-V training shaders and runtime), `little-infer` (existing inference workspace housing `gemm/` and `mimi-chess/`), `little-ocr`, and `mimi-chess`. Everything specific to `little-mei` (Rust workspace, `.mei` format, compact trie, looped backbone, training driver, and specialist cartridges) is **planned**.

---

## 1. Vision & Hard Constraints

`little-mei` is a modular cognitive runtime built from swappable, domain-specialist `.mei` cartridges (`chat.mei`, `math.mei`, `code.mei`, `arch.mei`, plus deterministic native tools) orchestrated by a single native executable. Rather than loading one monolithic general-purpose model into gigabytes of RAM, `little-mei` keeps **exactly one** `mmap`-mapped cartridge resident at a time and swaps specialists on demand through a structured routing protocol.

### Hard Engineering Constraints

| Constraint | Requirement | Rationale |
|---|---|---|
| **Resident RAM ceiling** | Inference: `<= 100,000,000 bytes` (`95.37 MiB`) peak RSS; Training: `<= 300 MiB` (`<= 100 MiB` single-buffer mode supported) | Enforces true edge/desktop-background inference footprint while allowing double-buffered async BLT shard prefetching during training. |
| **Zero Python at inference** | No Python interpreter, NumPy, PyTorch, or ONNX Runtime in the inference path | Eliminates interpreter RSS overhead (~40–100+ MB) and copy-heavy FP32 tensor paths. |
| **Zero Python at training** | Rust training driver (`little-mei-train`) + existing `little-vk` Vulkan 1.3 SPIR-V shaders | Keeps the entire stack self-contained, deterministic, and free of Python/CUDA lock-in. |
| **Single-cartridge residency** | At most one `.mei` file mapped into the process working set at any instant | Bounds worst-case memory to the largest single cartridge + fixed runtime buffers. |
| **Deterministic memory** | Preallocated static/arena buffers for KV cache, scratchpad, and L2 summary | Guarantees `O(1)` memory over arbitrarily long multi-turn sessions (`100K+` tokens). |
| **Exact byte-level lossless I/O** | Every valid UTF-8 / raw byte sequence round-trips through the tokenizer with zero `<unk>` | Required for code, diffs, math notation, and arbitrary tool payloads. |

---

## 2. Language & Stack Split (Rust + C + SPIR-V)

`little-mei` splits responsibilities cleanly across three layers so that high-level orchestration gets memory safety and zero-cost abstractions, while inner-loop math reuses battle-tested C and SPIR-V kernels from `little-stack`.

### 2.1 Rust (`little-mei` Workspace, Minimal Crates)

Planned Cargo workspace (`little-mei/`) with minimal external dependencies:

- **`little-mei-core`**: `.mei` header/section parser, lifetime-safe `mmap` cartridge loader (raii unmap on cartridge swap), 2,048-token compact hybrid trie tokenizer, and routing tag parser (`<|call:name|>...<|end|>`).
- **`little-mei-runtime`**: Single-cartridge forward pass, looped core execution, L1/L2/L3 memory manager, deterministic tool dispatcher, and FFI bindings (`extern "C"`) to `little-gemm`.
- **`little-mei-cli`**: Interactive front-door binary (`little-mei`) that boots `chat.mei`, manages turns, and enforces working-set limits.
- **`little-mei-data`**: Programmatic data generators and verifiers (math solver/checker, code compiler/test runner), packed binary shard writer, assistant/routing loss-mask builder, and lightweight HTTP client for seed phrasing generation (e.g., local `Momo` endpoint).
- **`little-mei-train`**: Zero-Python training driver orchestrating staged training (`A` through `E`), shard streaming, activation checkpointing, and FFI dispatch to `little-vk`.

### 2.2 Existing C Kernels via `extern "C"` FFI (`little-gemm`)

Reused directly from `little-stack` (`little-infer/gemm/`):

- **`little_t2_gemm`**: 2-bit ternary weights with per-128-element scale (`2.125 bpw`, i.e. 34 bytes per 128 weights). Used for all linear projections in the prelude, looped core, and coda.
- **`little_q8_gemv`**: 8-bit symmetric quantized weights with per-32-element scale (`8.5 bpw`, i.e. 34 bytes per 32 weights). Used for the tied embedding/output head (and optional selective K/V escape hatch).
- **Threading policy**: Default `threads=1` on Windows MinGW builds to avoid the measured `41–95 us` OpenMP fork-join overhead per matvec on small decode GEMVs. Multi-threading is opt-in only for prefill batches where arithmetic intensity amortizes dispatch cost.

### 2.3 Existing GPU Kernels (`little-vk`)

Reused from `little-stack`:

- **Vulkan 1.3 SPIR-V shaders**: `TrainStep` forward/backward compute pipelines and `DeviceAdamW` optimizer step shaders.
- **Role in `little-mei`**: Executes dense pretraining, loop unrolling, ternary QAT, and distillation on consumer 8 GB GPUs without PyTorch or CUDA.

### 2.4 Why Python / NumPy Was Rejected

A Python/NumPy prototype (`GemmBackend`) fails the `100 MB` constraint structurally before a single user token is generated:

1. **FP32 weight/head copies**: Materializing tied embeddings and LM head in FP32 (`2,048 x 1,536 x 4 B` each) plus FP32 KV caches and dense attention score matrices exceeds **`108 MB`** on its own.
2. **Interpreter & runtime RSS**: CPython + NumPy shared libraries add another `35–70 MB` of resident pages that cannot be reclaimed during decode.
3. **GC / allocator fragmentation**: Unpredictable heap growth violates the `O(1)` multi-turn RSS invariant.

Moving orchestration to Rust and keeping math in `little-gemm` C kernels eliminates all three failure modes.

---

## 3. Modular Cartridge Brain & Routing Protocol

Instead of forcing one 212M-parameter model to memorize prose, algebra, Rust/C syntax, and system architecture simultaneously, `little-mei` separates **conversation/routing** from **specialist execution**.

### 3.1 Execution Flow

```text
User Input
   │
   ▼
[ chat.mei (mmap resident) ]
   │  Generates response tokens directly, OR emits:
   │  <|call:math|>solve: 3x^2 - 12x + 9 = 0<|end|>
   ▼
[ Rust Orchestrator ]
   │  1. Pauses chat.mei (preserves L1/L2 state in preallocated arena)
   │  2. Unmaps chat.mei weight pages
   │  3. Maps math.mei (or invokes deterministic native tool)
   │  4. Runs specialist in a bounded, fresh L1 context
   │  5. Unmaps math.mei; remaps chat.mei
   │  6. Injects <|result:math|>x = 1, x = 3<|end|> into chat.mei
   ▼
[ chat.mei resumes and answers user ]
```

### 3.2 Cartridge Roster (Planned)

| Cartridge / Tool | Role | Notes |
|---|---|---|
| `chat.mei` | Front-door conversationalist & router | Always loaded at turn start; decides when to answer directly vs delegate. |
| `math.mei` | Symbolic & step-by-step mathematical reasoning | Paired with deterministic Rust arithmetic/CAS verifier tool. |
| `code.mei` | Code synthesis, refactoring, and debugging | Tailored 2K code vocabulary (indent/operator/keyword heavy). |
| `arch.mei` | Systems design, specs, and tradeoff analysis | Tailored for technical prose and structured architecture diagrams. |
| Native tools (`calc`, `fs_read`, `ast_search`, `test_run`) | Deterministic execution outside neural weights | Zero neural RAM cost; returns bounded text payloads. |

### 3.3 Why Flat Tag Payloads Instead of JSON

Small models (`18M–212M`) waste capacity and suffer high syntax-error rates on strict JSON escaping (nested quotes, backslashes in code/LaTeX, trailing commas). `little-mei` uses flat, unambiguous control tokens:

- Call: `<|call:name|>payload<|end|>`
- Result: `<|result:name|>payload<|end|>`
- Error: `<|error:name|>reason<|end|>`

Because `<|call:*|>`, `<|result:*|>`, `<|error:*|>`, and `<|end|>` are dedicated single-token IDs in the control block (`slots 256..287`), the Rust orchestrator can detect a tool/cartridge boundary in `O(1)` by inspecting the emitted token ID—no string regex or JSON parser required.

### 3.4 Per-Specialist 2,048-Token Vocabularies

Each `.mei` cartridge carries its own 2,048-token compact trie. `chat.mei` spends its 1,184 domain slots on conversational English subwords; `code.mei` spends them on indentation, operators, and language keywords; `math.mei` spends them on LaTeX/symbolic fragments. This eliminates the classic small-vocabulary trade-off between natural prose and code/math compression.

---

## 4. `.mei` Binary Format Specification (Draft v1)

A `.mei` file is a single, self-contained, little-endian binary designed for zero-copy `mmap` loading. All tensor and table sections are **128-byte aligned** to satisfy SIMD vector alignment (`AVX2`/`AVX-512`/`NEON`) directly on mapped pages.

### 4.1 Layout Overview

```text
+---------------------------------------------------+ offset 0
| Fixed Header (128 bytes)                          | magic "MEI1", version, flags, config, section_count
+---------------------------------------------------+ offset 128
| Section Table (N * 32 bytes, padded to 128 B)     | { section_id, offset, byte_len, checksum_crc32 }
+---------------------------------------------------+ 128-byte aligned
| Section 0: Compact 2K Trie Tokenizer (<= 512 KiB) | node array + token strings + byte fallback table
+---------------------------------------------------+ 128-byte aligned
| Section 1: Tied q8 Embed / LM Head                | little_q8_gemv packed blocks (34 B / 32 elems)
+---------------------------------------------------+ 128-byte aligned
| Section 2: Prelude t2 Weights                     | little_t2_gemm packed blocks (34 B / 128 elems)
+---------------------------------------------------+ 128-byte aligned
| Section 3: Shared Core t2 Weights (6 blocks)      | little_t2_gemm packed blocks (looped 2–4x)
+---------------------------------------------------+ 128-byte aligned
| Section 4: Coda t2 Weights                        | little_t2_gemm packed blocks
+---------------------------------------------------+ 128-byte aligned
| Section 5: FP32 RMSNorm Gains                     | pre-attn, pre-ffn, loop_norm, final_norm
+---------------------------------------------------+ EOF
```

### 4.2 Header Fields (Draft v1)

| Field | Type | Description |
|---|---|---|
| `magic` | `[u8; 4]` | ASCII `"MEI1"` |
| `version` | `u16` | Format version (`1`) |
| `flags` | `u16` | Bit 0: `loop_norm`, Bit 1: `loop_inject`, Bit 2: `q8_kv_proj`, Bit 3: `q8_kv_cache` |
| `vocab_size` | `u32` | `2048` |
| `d_model` | `u32` | `512` (POC) or `1536` (target) |
| `d_ff` | `u32` | `1536` (POC) or `4608` (target) |
| `n_heads` | `u16` | `8` (POC) or `24` (target) |
| `n_kv_heads` | `u16` | `1` (MQA) |
| `head_dim` | `u16` | `64` |
| `n_prelude` / `n_core` / `n_coda` | `u8 x 3` | `1, 4, 1` (POC) or `1, 6, 1` (target) |
| `default_loops` / `max_loops` | `u8 x 2` | `2` / `4` |
| `context_window` | `u32` | `2048` |
| `section_count` | `u32` | Number of entries in Section Table |
| `header_crc32` | `u32` | CRC32 of header bytes preceding checksum |

---

## 5. Pillar 1 — Non-BPE Compact Hybrid Trie (`V = 2,048`, `<= 4 MB`)

Standard 32K–128K BPE vocabularies consume `50–200+ MB` in the embedding/head matrix alone, which is incompatible with a `100 MB` total RSS budget. `little-mei` uses a fixed `V = 2,048` deterministic longest-match trie per cartridge.

### 5.1 Slot Allocation (`2,048` Total)

| Slot Range | Count | Purpose |
|---|---:|---|
| `0..255` | `256` | Raw single bytes (`0x00`–`0xFF`) — guarantees 100% lossless byte fallback, zero `<unk>` |
| `256..287` | `32` | Control & routing tokens (`<|bos|>`, `<|eos|>`, `<|user|>`, `<|asst|>`, `<|call:*|>`, `<|result:*|>`, `<|error:*|>`, `<|end|>`, reserved) |
| `288..415` | `128` | Operators, punctuation, and multi-char delimiters (`->`, `::`, `==`, `!=`, `<=`, `>=`, `&&`, `||`, etc.) |
| `416..799` | `384` | Domain keywords, common identifiers, and symbols |
| `800..863` | `64` | Whitespace, indentation runs (`2/4/8` spaces, tabs, `\r\n`, `\n\n`) |
| `864..2047` | `1,184` | Domain-specific high-frequency fragments (mined per cartridge) |

### 5.2 Memory & Algorithmic Properties

- **Trie data structure**: Flat double-array or compact child-offset trie stored directly in Section 0 (`<= 512 KiB`). Encoding is deterministic `O(N)` greedy longest-match with single-byte fallback.
- **Tied `q8` embedding/head**: At `V = 2,048` and `d = 1,536`, the tied matrix has `3,145,728` parameters, occupying **`3.34 MB`** at `8.5 bpw`. Combined trie (`<= 0.52 MB`) + tied `q8` (`3.34 MB`) = **`3.86 MB <= 4 MB`**.
- **Numeric boundary isolation**: Numbers are isolated at token boundaries so digits never merge into arbitrary prose fragments. `P0` benchmarks **atomic single-digit tokenization** (`0`–`9`) against **3-digit right-aligned chunks** (`123,456` -> `123` + `456`) on arithmetic carry accuracy and bytes/token before locking the `math.mei` trie.

### 5.3 Deferred Alternatives

- **BLT / H-Net dynamic patching**: Adds an extra byte-level encoder/decoder network and dynamic patch-boundary compute; deferred until the fixed 2K trie baseline is proven.
- **In-tokenizer AST parsing**: Couples the tokenizer to language-specific grammars and breaks on partial/malformed code during editing; AST indexing belongs in L3 external memory instead.

---

## 6. Pillar 2 — Looped `t2` Backbone (`18.75M` POC -> `212.36M` Target) & Exact RAM Math

To maximize effective depth per byte of RAM, `little-mei` uses a **looped transformer** architecture: a `1`-block prelude, a shared core of `4` (POC) or `6` (target) blocks executed `2` times by default (up to `4` times for harder prompts), and a `1`-block coda.

### 6.1 Architecture Dimensions

| Parameter | `18.75M` POC | `212.36M` Target | Notes |
|---|---:|---:|---|
| `V` (vocab) | `2,048` | `2,048` | Compact hybrid trie |
| `d_model` | `512` | `1,536` | Hidden width |
| `d_ff` (SwiGLU) | `1,536` | `4,608` | `3 * d_model`, 3 projections (`gate`, `up`, `down`) |
| `n_heads` | `8` | `24` | Query heads |
| `n_kv_heads` | `1` | `1` | Multi-Query Attention (MQA) for minimal KV RAM |
| `head_dim` | `64` | `64` | `d_model / n_heads` |
| Block topology (`pre + core + coda`) | `1 + 4 + 1` (`6` unique) | `1 + 6 + 1` (`8` unique) | Core blocks share weights across loops |
| Loop count (`default / max`) | `2 / 4` | `2 / 4` | Effective depth: `10 / 18` (POC), `14 / 26` (target) |
| `loop_norm` | `True` | `True` | Dedicated RMSNorm applied at each loop boundary |
| `loop_inject` | `True` | `True` | Residual injection of prelude output into each loop iteration |

### 6.2 Exact Target (`212.36M`) Parameter & Weight Breakdown

Per unique transformer block at `d = 1,536`, `d_ff = 4,608`, `n_heads = 24`, `n_kv_heads = 1`, `head_dim = 64`:

- **Attention (`Q`, `K`, `V`, `O`)**:
  - `Q`: `1,536 x 1,536 = 2,359,296`
  - `K`: `1,536 x 64 = 98,304`
  - `V`: `1,536 x 64 = 98,304`
  - `O`: `1,536 x 1,536 = 2,359,296`
  - Attention subtotal: `4,915,200` params/block
- **SwiGLU FFN (`gate`, `up`, `down`)**:
  - `3 x (1,536 x 4,608) = 21,233,664` params/block
- **Total ternary params per block**: `26,148,864`
- **Total ternary params (`8` unique blocks)**: `8 x 26,148,864 = 209,190,912` params
  - At `2.125 bpw` (`little_t2_gemm`): `209,190,912 * 2.125 / 8 = 55,566,336 B` (**`55.57 MB`**)
- **Tied `q8` embed/head**: `2,048 x 1,536 = 3,145,728` params
  - At `8.5 bpw` (`little_q8_gemv`): `3,145,728 * 8.5 / 8 = 3,342,336 B` (**`3.34 MB`**)
- **FP32 RMSNorm gains**: `(2 * 8 + 1 + 1) * 1,536 = 27,648` params (`2` per block + `final_norm` + `loop_norm`)
  - At `4 B/param`: `110,592 B` (**`0.11 MB`**)
- **Grand total parameters**: `209,190,912 + 3,145,728 + 27,648 = 212,364,288` params (**`59.02 MB`** on disk / mapped weights)

### 6.3 Full `<= 100 MB` Resident RAM Budget (Target `212.36M`)

| Component | 2-Loop Default (`14` eff. layers) | 4-Loop Max (`26` eff. layers) | Calculation / Notes |
|---|---:|---:|---|
| Ternary backbone (`t2`, `209.19M`) | `55.57 MB` | `55.57 MB` | `mmap` read-only pages |
| Tied `q8` embed/head (`3.15M`) | `3.34 MB` | `3.34 MB` | `mmap` read-only pages |
| FP32 RMSNorm gains (`27.6K`) | `0.11 MB` | `0.11 MB` | `mmap` read-only pages |
| Compact 2K trie tokenizer | `0.52 MB` | `0.52 MB` | `<= 512 KiB` |
| L1 FP16 circular MQA KV (`W = 2048`) | `7.34 MB` | `13.63 MB` | `eff_layers * 2 (K,V) * 2048 * 64 * 2 B` |
| RoPE tables, scratch, L2/L3, Rust/C runtime | `16.20 MB` | `16.20 MB` | Preallocated static/arena buffers + binary pages |
| **Estimated Peak RSS** | **~83.08 MB** | **~89.37 MB** | **Headroom: `16.92 MB` / `10.63 MB` under `100.00 MB`** |

### 6.4 Compute Cost (`MAC / token`, Decode)

| Configuration | Effective Blocks | Linear MACs / Token | Notes |
|---|---:|---:|---|
| `212.36M`, **2-loop default** | `14` (`1 + 6*2 + 1`) | **~457M MAC/tok** | `14 * 26.15M` + `3.15M` head + attention/norms |
| `212.36M`, **4-loop max** | `26` (`1 + 6*4 + 1`) | **~847M MAC/tok** | `26 * 26.15M` + `3.15M` head + attention/norms |

### 6.5 Selective `q8` K+V Projection Escape Hatch

Because MQA uses only `1` KV head (`head_dim = 64`), `K` and `V` projections are tiny (`2 * 98,304 = 196,608` params/block; `1,572,864` params across all `8` blocks). If ternary quantization of `K`/`V` degrades long-context retrieval during `P3` QAT, upgrading `K` and `V` projections from `t2` (`2.125 bpw`) to `q8` (`8.5 bpw`) costs only **`+1.25 MB`** total—preserving the `<= 90 MB` RSS target while restoring full-precision attention key/value fidelity.

---

## 7. Pillar 3 — 20/80 Fast Distill & Zero-Python Rust + `little-vk` Training

`little-mei` avoids scraping noisy web dumps in favor of a **20/80 verified-data + targeted distillation** pipeline implemented entirely in Rust + `little-vk`.

### 7.1 Data Strategy

1. **Programmatic & verified generators first**:
   - `math.mei`: Rust symbolic/numeric problem generators paired with exact ground-truth solvers and step verifiers.
   - `code.mei`: Synthetic and repo-derived tasks filtered by actual compilation and unit-test execution.
2. **Natural phrasing & routing seeds**:
   - A local teacher endpoint (e.g., `Momo` via `little-mei-data` HTTP client) is used **only** to generate natural conversational phrasing, routing examples (`<|call:name|>`), and explanation diversity—never as an unverified oracle for math or code correctness.
3. **Packed binary shards & loss masking**:
   - Pre-tokenized into packed fixed-length binary shards with explicit token-level loss masks so gradients flow **only** on assistant and routing tokens (never on user prompts or tool outputs).
   - Curriculum ordering: start at `ctx = 256–512` for rapid convergence, then extend to `ctx = 1024–2048`.

### 7.2 Staged Training Pipeline (`A`–`E`)

| Stage | Objective | Details |
|---|---|---|
| **Stage A** | Dense pretraining | Train `1`-loop FP32/BF16 weights on packed shards to establish basic syntax and representations. |
| **Stage B** | Loop unrolling | Enable `2`–`4` core loops with `loop_norm` and `loop_inject`; train with randomized loop depth (`2..=4`) so the model works at both default and max depth. |
| **Stage C** | `t2` QAT + `q8` head calibration | Progressive straight-through ternary quantization-aware training (`little_t2_gemm` block-128 scales) + tied `q8` embedding/head calibration. |
| **Stage D** | Verified distillation | Fine-tune on verified specialist traces and routing dialogues with assistant/routing-only loss masking. |
| **Stage E** *(optional)* | JEPA cosine predictor | Optional latent-space cosine prediction head for planning stability; **defer MTP and VICReg** unless representation collapse is directly measured. |

### 7.3 Sub-1 GB VRAM & <= 100 MB Host RAM Training Target (`little-vk`)

Ambitious native training target: **`<= 1 GB` device VRAM** and **`<= 100 MB` host RSS** (zero Python/PyTorch bureaucracy).

- **Host RAM (`<= 100 MB`)**: Stream `mmap`'d packed binary shards through a fixed staging ring buffer (`<= 16–32 MB`); no full-dataset host copies.
- **`18.75M` POC (`~200–305 MB` VRAM)**: Fits `<= 1 GB` easily with FP32 weights (`75 MB`) + grads (`75 MB`) + slim 8-bit/1-moment optimizer (`19–75 MB`) + checkpointed microbatch-1 activations (`30–80 MB`).
- **`60M–90M` Specialists (`~400–650 MB` VRAM)**: FP16 master weights + FP16 grads + 8-bit/1-moment optimizer + per-loop activation checkpointing fits `<= 1 GB` directly.
- **`212.36M` Target (`<= 1 GB` VRAM)**: Requires either (a) **fused in-place FP16 weights + 8-bit 1-moment optimizer + rematerialized activations** (`~787–950 MB`, tight) or (b) **block-streaming updates** (only 1 physical block's `26.15M` master/grad/optimizer state resident in VRAM at a time, `~150–250 MB`), with `little-vk` kernel support.
- **Shared-weight reuse**: Core block weights are stored once on device and bound across loop iterations without duplication.

---

## 8. Pillar 4 — O(1) Multi-Turn Context (`L1 + L2 + L3`)

Long conversations must never grow resident RAM past `100 MB`. `little-mei` partitions memory into three bounded tiers:

| Tier | Mechanism | RAM Budget | Behavior |
|---|---|---:|---|
| **L1 (Active Window)** | Circular FP16 MQA KV ring buffer (`W = 2,048`) | `7.34 MB` (2-loop) / `13.63 MB` (4-loop) *(or `3.90 / 7.24 MB` with `q8` KV)* | Preallocated once; overwrites oldest slots in `O(1)` with RoPE position shifting. |
| **L2 (Session Summary)** | Tiny gated decaying state vector / rolling structured summary | `<= 1 MiB` | Updated at turn boundaries to retain active goals, variables, and recent tool results after they age out of L1. |
| **L3 (External Memory)** | On-disk SQLite / AST / document index | `~0 MB` during decode | Queried **once per turn outside the decode loop**; top-k snippets are injected into the prompt before generation starts. |

### Deferred Context Mechanisms

- **MLA (Multi-head Latent Attention)**: Reconstructing full `K`/`V` from compressed latents adds **`+872M MAC/tok`** on CPU decode, violating latency budgets.
- **DeepSelect / sparse attention masks**: Requires materializing dense selection scores that complicate static memory bounds.
- **Full-width TTT (Test-Time Training)**: Fast-weight state at `d = 1,536` consumes **`9.44 MB`** per layer/head configuration and adds backward-pass compute inside decode.

---

## 9. Pillar 5 — Minimal POC Validation Ladder (`P0`–`P9`) & Native Windows RSS Test

No target-scale (`212.36M`) training run starts until the architecture and runtime pass every preceding gate.

| Gate | Milestone | Concrete Pass / Fail Threshold |
|---|---|---|
| **`P0`** | Compact 2K trie tokenizer | `100%` exact byte round-trip on fuzz corpus; trie + `q8` table `<= 4 MB`; `>= 2.0 B/token` on target domain; atomic digits vs 3-digit right-aligned benchmarked. |
| **`P1`** | `18.75M` POC Stage A (dense, 1-loop) | Converges cleanly on `little-vk` with deterministic loss curve; zero NaNs. |
| **`P2`** | `18.75M` POC Stage B (looped core `2–4x`) | `2`-loop and `4`-loop validation bpb strictly beats `1`-loop baseline at equal parameter count. |
| **`P3`** | `18.75M` POC Stage C (`t2` QAT + `q8` head) | `<= 10%` relative bpb regression vs dense `P2`; if `> 10%`, test selective `q8` K+V escape hatch (`+1.25 MB`). |
| **`P4`** | Native Rust + `little-gemm` runtime parity | `>= 98%` argmax token parity against `little-vk` reference forward pass on held-out prompts; `.mei` v1 `mmap` loader verified. |
| **`P5`** | **Synthetic `212.36M` Windows RSS gate** | Load a synthetic random-weight `212.36M` `.mei` cartridge in Rust runtime, run `2,048+` decode steps, and verify Windows `GetProcessMemoryInfo().PeakWorkingSetSize <= 90 MB` (and test hard cap enforcement via `SetProcessWorkingSetSizeEx`). **Hard blocker before `P9`.** |
| **`P6`** | Verified distillation & routing (`18.75M` POC) | Held-out math/code pass rate improves over Stage C; `<|call:name|>` routing precision `>= 95%` with zero malformed tags. |
| **`P7`** | O(1) multi-turn context (`L1 + L2 + L3`) | Flat RSS (`< 1 MB` drift) over `100,000` continuous generated/ingested tokens; L3 retrieval latency bounded outside decode. |
| **`P8`** | Consumer 8 GB VRAM dry-run (`212.36M`) | `little-mei-train` + `little-vk` completes `100` optimizer steps at `212.36M` with peak VRAM `< 7.5 GB` (checkpointing + slim optimizer). |
| **`P9`** | Target `212.36M` specialist cartridge trial | First end-to-end `212.36M` cartridge (`chat.mei` or `math.mei`) exported to `.mei`, passing `P4` parity, `P5` RSS (`<= 90 MB`), and held-out domain eval. |

---

## 10. Risk Register & Mitigations

| Risk | Severity | Mitigation |
|---|---|---|
| **Windows `mmap` working-set bloat** (OS paging in more than active pages or DLL overhead) | High | Gate `P5` tests real `PeakWorkingSetSize` early with synthetic `212.36M` weights + `SetProcessWorkingSetSizeEx` before any expensive training. |
| **Ternary QAT degradation on MQA `K`/`V`** | Medium | Selective `q8` K+V projection escape hatch (`+1.25 MB`, `flags` bit 2). |
| **Loop instability / gradient explosion in Stage B** | Medium | `loop_norm=True` + `loop_inject=True` + randomized loop depth (`2..=4`) + gradient clipping. |
| **Small-model routing syntax failures** | Medium | Flat `<|call:name|>payload<|end|>` control tokens instead of JSON; grammar-constrained decoding on `<|call:` prefix if needed. |
| **OpenMP thread-pool latency spikes on Windows MinGW** | Low | Default `threads=1` in `little-gemm` FFI calls during single-token decode. |
| **8 GB VRAM OOM during `212.36M` training** | High | Slim 1-moment/8-bit `DeviceAdamW` + per-loop activation checkpointing + `P8` dry-run gate. |

---

## 11. Multi-Session Execution Roadmap

- **Session 1 — Workspace, `.mei` v1 & `P0` Tokenizer**:
  - Scaffold Rust workspace (`little-mei-core`, `little-mei-runtime`, `little-mei-cli`, `little-mei-data`, `little-mei-train`).
  - Implement `.mei` v1 header/section reader/writer and `P0` compact 2K trie + atomic vs 3-digit benchmark.
- **Session 2 — `little-gemm` FFI, Runtime & `P5` Synthetic `212M` RSS Gate**:
  - Wire `extern "C"` FFI to `little_t2_gemm` and `little_q8_gemv` (`threads=1` default).
  - Implement looped forward pass, circular FP16 MQA KV cache, and synthetic `212.36M` `.mei` generator.
  - Run `P5` native Windows `PeakWorkingSetSize <= 90 MB` verification.
- **Session 3 — `little-vk` Training Driver & `18.75M` POC (`P1`–`P4`)**:
  - Build `little-mei-train` + `little-mei-data` packed shard pipeline.
  - Execute `P1` (dense), `P2` (loops), `P3` (`t2` QAT + `q8` head), and `P4` (`>= 98%` parity).
- **Session 4 — Routing, Distillation & O(1) Context (`P6`–`P7`)**:
  - Implement `<|call:name|>` orchestrator cartridge swapper, deterministic tools, L2 summary, and L3 external index.
  - Pass `P6` routing/distill gate and `P7` `100K`-token flat-RSS soak test.
- **Session 5+ — Target `212.36M` Specialists (`P8`–`P9`)**:
  - Pass `P8` 8 GB VRAM dry-run on `little-vk`.
  - Train, export, and evaluate `chat.mei`, `math.mei`, `code.mei`, and `arch.mei`.

---

## 10. Measured Single-`VkCmd` BLT Training Benchmarks (AMD Radeon RX 6600)

Measured with `mei-train --blt-chat --loop-bptt 1` (zero external crates, zero Python, single-`VkCmd` GPU-resident forward + backward + `lion_slim` update, `mei-blt::patcher::EntropyPatcher` over `target/bonsai_chat_distill.jsonl` + programmatic multi-turn chat):

| Stage / Mode | Arch | Params | `M` (`B x T`) | `patch_tok/s` | `avg_bytes/patch` | `effective_byte_tok/s` | Peak Host RSS | Peak VRAM | Loss (`init -> step80`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Stage 2 (`<= 100 MiB` RSS, single-buffer)** | `blt-fast` (`d=384, f=1024, 1+2+1, 2L`) | `6.88M` | `2048` (`16x128`) | `19,403.4` | `4.906` | **`95,189.1`** | `59.29 MiB` (`62,169,088 B`) | `200.22 MiB` | `7.7987 -> 0.8323` |
| **Stage 3 (`<= 300 MiB` RSS, async prefetcher)** | `blt-fast` (`d=384, f=1024, 1+2+1, 2L`) | `6.88M` | `4096` (`32x128`) | `21,936.7` | `4.906` | **`107,616.9`** | `59.76 MiB` (`62,660,608 B`) | `335.36 MiB` | `7.7991 -> 0.5993` |
| **Stage 3 (`<= 300 MiB` RSS, 18.75M compact)** | `blt-compact` (`d=512, f=1536, 1+4+1, 2L`) | `18.74M` | `4096` (`32x128`) | `10,046.8` | `4.039` | `40,576.9` | `62.34 MiB` (`65,363,968 B`) | `601.02 MiB` | `7.8218 -> 0.9408` |
| **Stage 3 (`<= 300 MiB` RSS, 100M BLT)** | `100m` (`d=1024, f=3072, 1+7+1, 2L`) | `107.09M` | `128` (`1x128`) | `353.4` | `4.906` | `1,733.9` | `98.43 MiB` (`103,215,104 B`) | `998.47 MiB` | `8.2184 -> 5.1650` (10 steps) |
