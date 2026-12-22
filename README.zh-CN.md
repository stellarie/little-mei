<div align="center">

# ♡ little-mei ♡

**基于 little-stack 的模块化百兆内三值专家模型~**

[English](README.md) · 简体中文 · [繁體中文](README.zh-TW.md) · [日本語](README.ja.md)

`stellarie/little-mei` (≧∀≦)

</div>

> 完整架构与工程规范请参阅 **[docs/PLAN.md](docs/PLAN.md)**。

## 这是什么？

`little-mei` 是基于 [little-stack](https://github.com/stellarie/little-stack) 构建的模块化、零 Python 推理与专家模型训练工作区。

它由两部分组成：

- **Rust 工作区与原生算子（`little-mei`）。** 在 `<= 100 MB` 常驻内存上限内按需运行单个 `mmap` 映射的 `.mei` 卡带，CPU 端使用 `little-gemm`（`t2`/`q8`）C 算子，GPU 端使用 `little-vk`（Vulkan 1.3 SPIR-V）。
- **可热切换的 `.mei` 专家卡带。** 独立领域模型（`chat.mei`、`math.mei`、`code.mei`、`arch.mei`），配备各自的 2,048 词元紧凑字典树或 BLT 熵分块器，通过 `<|call:name|>` 标签路由。

用户以 `chat.mei` 作为对话入口，编排器按需切换专家卡带或调用工具 ♡

<p align="center"><img src="docs/architecture.png" alt="little-mei 架构图：顶部为原生编排器，中部为 100 MB 常驻内存盒，包含 L1 循环 KV、L2 摘要状态、单个活跃的 mmap 映射 .mei 卡带与 little-gemm C 算子，底部为磁盘上的 chat.mei、math.mei、code.mei、arch.mei 专家卡带以及工具与 L3 外部记忆。" width="860"></p>

## 工作区 Crate

| Crate | 职责 |
|---|---|
| `mei-core` | 128 字节对齐的 `MEI1` 卡带格式（CRC32、`mmap`）、带字节回退的 2,048 词元紧凑字典树与确定性数据集生成器。 |
| `mei-runtime` | CPU（`little-gemm` `t2`/`q8`、AVX2+FMA Q8 KV 注意力、分块预填充 GEMM）与 Vulkan（`little-vk`）卡带运行时及对话 CLI。 |
| `mei-train` | 零 Python 的 Rust + `little-vk` 循环 `t2` QAT 训练器（支持 `micro`、`blt-compact`、`100m`、`--blt-chat`、`--loop-bptt`、`--ram-budget-mb`）。 |
| `mei-bonsai` | 面向 `Ternary-Bonsai-8B-PQ2_0.gguf` 的原生 Rust + `little-vk` 运行器与批处理蒸馏基准，支持 Vulkan GPU KV 缓存、GQA 预填充/解码/校验算子与内存内 GGUF 张量缓存。 |
| `mei-blt` | 约 100M 参数的字节潜变量 Transformer（BLT），包含循环 `t2` 主干、熵分块器、O(1) 分层记忆（L1/L2/L3）与卡带切换器。 |
| `mei-distill` | 面向教师模型生成数据的并发 HTTP 蒸馏与评测工具。 |
| `mei-gguf` | 流式 GGUF 元数据与张量检查 CLI。 |

## 卡带与训练设计

每个 `.mei` 卡带将紧凑的 2,048 词元最长匹配字典树（`<= 512 KiB`）、权重共享的 `q8` 嵌入/输出头，以及循环 `t2` 三值主干（`1` 个前置块、`6` 个循环 `2–4` 次的共享核心块、`1` 个尾声块）结合在一起。

<p align="center"><img src="docs/cartridge.png" alt=".mei 卡带前向传播示意图：UTF-8 输入经由紧凑 2K 字典树、共享 q8 嵌入、前置块、循环 6 块三值核心、尾声块与共享 q8 输出头；下方为离线分阶段训练流水线，涵盖校验数据与教师蒸馏、渐进式 QAT、卡带导出及一致性与 RSS 门控检查。" width="860"></p>

## 目标内存预算（212M 参考规格）

| 分配项 | 2 次循环默认 | 4 次循环上限 | 说明 |
|---|---:|---:|---|
| 三值主干（`209.19M` 参数） | `55.57 MB` | `55.57 MB` | `little_t2_gemm`（`2.125 bpw`） |
| 共享 `q8` 嵌入/输出头（`3.15M` 参数） | `3.34 MB` | `3.34 MB` | `little_q8_gemv`（`8.5 bpw`） |
| FP32 RMSNorm 增益（`27.6K` 参数） | `0.11 MB` | `0.11 MB` | 每块 `2` 个 + 最终 + `loop_norm` |
| 紧凑 2K 字典树分词器 | `0.52 MB` | `0.52 MB` | 精确字节回退 |
| L1 FP16 循环 MQA KV（`W=2048`） | `7.34 MB` | `13.63 MB` | `1` 个 KV 头，`head_dim=64` |
| RoPE、临时缓冲、L2/L3、Rust/C 运行时估算 | `16.20 MB` | `16.20 MB` | 预分配原生缓冲区 |
| **估算峰值 RSS** | **~83.08 MB** | **~89.37 MB** | 严格满足 `<= 100,000,000 B` 上限 |

## 验证阶梯 (´ ˘ `)

| 门控 | 里程碑 | 通过条件 |
|---|---|---|
| `P0` | 紧凑 2K 字典树分词器 | 精确字节往返，合计 `<= 4 MB`，目标领域 `>= 2.0 B/token` |
| `P1–P3` | `18.75M` 概念验证（`dense -> loops -> t2 QAT`） | 循环优于单循环基线；QAT 相对 bpb 回退 `<= 10%` |
| `P4–P5` | Rust + `little-gemm` 运行时 + 合成 `212M` RSS | argmax 一致性 `>= 98%`；Windows `PeakWorkingSetSize <= 90 MB` |
| `P6–P9` | 校验蒸馏、O(1) 上下文、`212M` 试训 | 留出集提升，`100K` 词元下 RSS 平稳，适配消费级显存 |

## 开发

```bash
cargo check
cargo test
```

## 许可证

MIT © stellarie. Made with ♡ (≧∀≦)
