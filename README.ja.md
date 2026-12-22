<div align="center">

# ♡ little-mei ♡

**little-stack 上で動く 100 MB 未満のモジュラー三値スペシャリストモデル~**

[English](README.md) · [简体中文](README.zh-CN.md) · [繁體中文](README.zh-TW.md) · 日本語

`stellarie/little-mei` (≧∀≦)

</div>

> 完全なアーキテクチャおよび設計仕様は **[docs/PLAN.md](docs/PLAN.md)** をご覧ください。

## これは何ですか？

`little-mei` は、[little-stack](https://github.com/stellarie/little-stack) 上に構築されたモジュラー型・ゼロ Python の推論およびスペシャリスト学習ワークスペースです。

次の 2 つの要素で構成されています：

- **Rust ワークスペース + ネイティブカーネル（`little-mei`）。** 常駐メモリ `<= 100 MB` の上限内で `mmap` された `.mei` カートリッジを 1 つずつ実行します。CPU 推論には `little-gemm`（`t2`/`q8`）C カーネル、GPU には `little-vk`（Vulkan 1.3 SPIR-V）を使用します。
- **ホットスワップ可能な `.mei` スペシャリストカートリッジ。** 独立したドメインモデル（`chat.mei`、`math.mei`、`code.mei`、`arch.mei`）がそれぞれ 2,048 トークンのコンパクトトライまたは BLT エントロピーパッチを持ち、`<|call:name|>` タグでルーティングされます。

ユーザーは窓口となる `chat.mei` と対話し、オーケストレーターが必要に応じてスペシャリストカートリッジやツールを切り替えます ♡

<p align="center"><img src="docs/architecture.png" alt="little-mei のアーキテクチャ図：上部にネイティブオーケストレーター、中央に L1 循環 KV・L2 要約状態・アクティブな mmap 済み .mei カートリッジ・little-gemm C カーネルを収めた 100 MB 常駐 RAM ボックス、下部にディスク上の chat.mei・math.mei・code.mei・arch.mei カートリッジとツールおよび L3 外部メモリを配置しています。" width="860"></p>

## ワークスペース Crate

| Crate | 役割 |
|---|---|
| `mei-core` | 128 バイト境界の `MEI1` カートリッジ形式（CRC32、`mmap`）、バイトフォールバック付き 2,048 トークンコンパクトトライ、決定論的データセット生成器。 |
| `mei-runtime` | CPU（`little-gemm` `t2`/`q8`、AVX2+FMA Q8 KV アテンション、チャンク化プリフィル GEMM）および Vulkan（`little-vk`）カートリッジランタイムとチャット CLI。 |
| `mei-train` | ゼロ Python の Rust + `little-vk` ループ型 `t2` QAT トレーナー（`micro`、`blt-compact`、`100m`、`--blt-chat`、`--loop-bptt`、`--ram-budget-mb`）。 |
| `mei-bonsai` | `Ternary-Bonsai-8B-PQ2_0.gguf` 向けのネイティブ Rust + `little-vk` ランナーおよびバッチ蒸留ベンチマーク。Vulkan GPU KV キャッシュ、GQA プリフィル/デコード/検証カーネル、RAM 内 GGUF テンソルキャッシュを搭載。 |
| `mei-blt` | 約 100M パラメータの Byte Latent Transformer（BLT）。ループ型 `t2` バックボーン、エントロピーパッチャー、O(1) 階層メモリ（L1/L2/L3）、カートリッジスワッパーを提供。 |
| `mei-distill` | 教師モデル生成データセット向けの並列 HTTP 蒸留・評価ハーネス。 |
| `mei-gguf` | ストリーミング GGUF メタデータ・テンソル検査 CLI。 |

## カートリッジと学習設計

各 `.mei` カートリッジは、2,048 トークンの最長一致コンパクトトライ（`<= 512 KiB`）、重み共有 `q8` 埋め込み/出力ヘッド、ループ型 `t2` 三値バックボーン（プレリュード `1` 層、`2–4` 回ループする共有コア `6` ブロック、コーダ `1` 層）を組み合わせます。

<p align="center"><img src="docs/cartridge.png" alt=".mei カートリッジの順伝播図：UTF-8 入力からコンパクト 2K トライ、共有 q8 埋め込み、プレリュード、ループ型 6 ブロック三値コア、コーダ、共有 q8 出力ヘッドを経て出力され、下部に検証済みデータと教師蒸留から段階的 QAT、カートリッジ出力、一致率・RSS ゲート検査までのオフライン学習パイプラインを示しています。" width="860"></p>

## 目標メモリ予算（212M リファレンス）

| 割り当て | 2 ループ標準 | 4 ループ上限 | 備考 |
|---|---:|---:|---|
| 三値バックボーン（`209.19M` パラメータ） | `55.57 MB` | `55.57 MB` | `little_t2_gemm`（`2.125 bpw`） |
| 共有 `q8` 埋め込み/ヘッド（`3.15M` パラメータ） | `3.34 MB` | `3.34 MB` | `little_q8_gemv`（`8.5 bpw`） |
| FP32 RMSNorm ゲイン（`27.6K` パラメータ） | `0.11 MB` | `0.11 MB` | ブロック毎に `2` + 最終 + `loop_norm` |
| コンパクト 2K トライ トークナイザー | `0.52 MB` | `0.52 MB` | 完全バイトフォールバック |
| L1 FP16 循環 MQA KV（`W=2048`） | `7.34 MB` | `13.63 MB` | KV ヘッド `1`、`head_dim=64` |
| RoPE、スクラッチ、L2/L3、Rust/C ランタイム推定 | `16.20 MB` | `16.20 MB` | 事前確保ネイティブバッファ |
| **推定ピーク RSS** | **~83.08 MB** | **~89.37 MB** | 厳格な `<= 100,000,000 B` 上限 |

## 検証ラダー (´ ˘ `)

| ゲート | マイルストーン | 合格条件 |
|---|---|---|
| `P0` | コンパクト 2K トライ トークナイザー | 完全バイト往復、合計 `<= 4 MB`、対象ドメインで `>= 2.0 B/token` |
| `P1–P3` | `18.75M` POC（`dense -> loops -> t2 QAT`） | ループが 1 ループ基準を上回ること；QAT の相対 bpb 劣化 `<= 10%` |
| `P4–P5` | Rust + `little-gemm` ランタイム + 合成 `212M` RSS | argmax 一致率 `>= 98%`；Windows `PeakWorkingSetSize <= 90 MB` |
| `P6–P9` | 検証済み蒸留、O(1) コンテキスト、`212M` 試験学習 | ホールドアウト改善、`100K` トークンで RSS 平坦、民生 GPU VRAM 適合 |

## 開発

```bash
cargo check
cargo test
```

## ライセンス

MIT © stellarie. Made with ♡ (≧∀≦)
