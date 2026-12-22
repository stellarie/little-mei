<div align="center">

# ♡ little-mei ♡

**基於 little-stack 的模組化百 MB 內三值專家模型~**

[English](README.md) · [简体中文](README.zh-CN.md) · 繁體中文 · [日本語](README.ja.md)

`stellarie/little-mei` (≧∀≦)

</div>

> 完整架構與工程規範請參閱 **[docs/PLAN.md](docs/PLAN.md)**。

## 這是什麼？

`little-mei` 是基於 [little-stack](https://github.com/stellarie/little-stack) 建置的模組化、零 Python 推論與專家模型訓練工作區。

它由兩部分組成：

- **Rust 工作區與原生算子（`little-mei`）。** 在 `<= 100 MB` 常駐記憶體上限內按需執行單一 `mmap` 對應的 `.mei` 卡匣，CPU 端使用 `little-gemm`（`t2`/`q8`）C 算子，GPU 端使用 `little-vk`（Vulkan 1.3 SPIR-V）。
- **可熱切換的 `.mei` 專家卡匣。** 獨立領域模型（`chat.mei`、`math.mei`、`code.mei`、`arch.mei`），配備各自的 2,048 權杖精簡字典樹或 BLT 熵分塊器，透過 `<|call:name|>` 標籤路由。

使用者以 `chat.mei` 作為對話入口，編排器按需切換專家卡匣或呼叫工具 ♡

<p align="center"><img src="docs/architecture.png" alt="little-mei 架構圖：頂部為原生編排器，中部為 100 MB 常駐記憶體盒，包含 L1 循環 KV、L2 摘要狀態、單一作用中的 mmap 對應 .mei 卡匣與 little-gemm C 算子，底部為磁碟上的 chat.mei、math.mei、code.mei、arch.mei 專家卡匣以及工具與 L3 外部記憶。" width="860"></p>

## 工作區 Crate

| Crate | 職責 |
|---|---|
| `mei-core` | 128 位元組對齊的 `MEI1` 卡匣格式（CRC32、`mmap`）、帶位元組回退的 2,048 權杖精簡字典樹與確定性資料集產生器。 |
| `mei-runtime` | CPU（`little-gemm` `t2`/`q8`、AVX2+FMA Q8 KV 注意力、分塊預填充 GEMM）與 Vulkan（`little-vk`）卡匣執行時期及對話 CLI。 |
| `mei-train` | 零 Python 的 Rust + `little-vk` 循環 `t2` QAT 訓練器（支援 `micro`、`blt-compact`、`100m`、`--blt-chat`、`--loop-bptt`、`--ram-budget-mb`）。 |
| `mei-bonsai` | 面向 `Ternary-Bonsai-8B-PQ2_0.gguf` 的原生 Rust + `little-vk` 執行器與批次蒸餾基準，支援 Vulkan GPU KV 快取、GQA 預填充/解碼/驗證算子與記憶體內 GGUF 張量快取。 |
| `mei-blt` | 約 100M 參數的位元組潛變數 Transformer（BLT），包含循環 `t2` 主幹、熵分塊器、O(1) 分層記憶（L1/L2/L3）與卡匣切換器。 |
| `mei-distill` | 面向教師模型產生資料的並行 HTTP 蒸餾與評測工具。 |
| `mei-gguf` | 串流 GGUF 中繼資料與張量檢查 CLI。 |

## 卡匣與訓練設計

每個 `.mei` 卡匣將精簡的 2,048 權杖最長比對字典樹（`<= 512 KiB`）、權重共享的 `q8` 嵌入/輸出頭，以及循環 `t2` 三值主幹（`1` 個前置塊、`6` 個循環 `2–4` 次的共享核心塊、`1` 個尾聲塊）結合在一起。

<p align="center"><img src="docs/cartridge.png" alt=".mei 卡匣前向傳播示意圖：UTF-8 輸入經由精簡 2K 字典樹、共享 q8 嵌入、前置塊、循環 6 塊三值核心、尾聲塊與共享 q8 輸出頭；下方為離線分階段訓練管線，涵蓋驗證資料與教師蒸餾、漸進式 QAT、卡匣匯出及一致性與 RSS 門控檢查。" width="860"></p>

## 目標記憶體預算（212M 參考規格）

| 分配項 | 2 次循環預設 | 4 次循環上限 | 說明 |
|---|---:|---:|---|
| 三值主幹（`209.19M` 參數） | `55.57 MB` | `55.57 MB` | `little_t2_gemm`（`2.125 bpw`） |
| 共享 `q8` 嵌入/輸出頭（`3.15M` 參數） | `3.34 MB` | `3.34 MB` | `little_q8_gemv`（`8.5 bpw`） |
| FP32 RMSNorm 增益（`27.6K` 參數） | `0.11 MB` | `0.11 MB` | 每塊 `2` 個 + 最終 + `loop_norm` |
| 精簡 2K 字典樹分詞器 | `0.52 MB` | `0.52 MB` | 精確位元組回退 |
| L1 FP16 循環 MQA KV（`W=2048`） | `7.34 MB` | `13.63 MB` | `1` 個 KV 頭，`head_dim=64` |
| RoPE、暫存緩衝、L2/L3、Rust/C 執行時期估算 | `16.20 MB` | `16.20 MB` | 預配置原生緩衝區 |
| **估算峰值 RSS** | **~83.08 MB** | **~89.37 MB** | 嚴格滿足 `<= 100,000,000 B` 上限 |

## 驗證階梯 (´ ˘ `)

| 門控 | 里程碑 | 通過條件 |
|---|---|---|
| `P0` | 精簡 2K 字典樹分詞器 | 精確位元組往返，合計 `<= 4 MB`，目標領域 `>= 2.0 B/token` |
| `P1–P3` | `18.75M` 概念驗證（`dense -> loops -> t2 QAT`） | 循環優於單循環基線；QAT 相對 bpb 回退 `<= 10%` |
| `P4–P5` | Rust + `little-gemm` 執行時期 + 合成 `212M` RSS | argmax 一致性 `>= 98%`；Windows `PeakWorkingSetSize <= 90 MB` |
| `P6–P9` | 驗證蒸餾、O(1) 上下文、`212M` 試訓 | 留出集提升，`100K` 權杖下 RSS 平穩，適配消費級顯存 |

## 開發

```bash
cargo check
cargo test
```

## 授權條款

MIT © stellarie. Made with ♡ (≧∀≦)
