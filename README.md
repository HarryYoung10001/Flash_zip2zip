# Zip2Zip++ 与 Phi-3.5 推理优化：裁空、词表策略、共享前缀 KV 与投机解码

[H100 单卡复测](docs/h100-inference.md) 在 E3 的 192 个请求上测得动态移除加速 **1.53×**，移除并补位加速 **2.15×**。**两种调度都会改变 BF16 输出。** 与静态批次相比，最终文本分别有 168/192、138/192 题相同。[调度、离线重评与压缩指标](docs/training-free.md)记录复测方法及评分口径。

[Zip2Zip++ 改进方法与实验进展](docs/zip2zip-improvements.md) 汇总推理加速、回答质量和能力恢复实验。E1–E3 均已完成 8,000 步训练。E2 相对发布版综合分提高 6.80 个百分点，但 RULER 4K 检索从 15/25 降至 3/25，三组均未通过完整验收。
[第二阶段验证](docs/recovery-validation.md) 提供 E0、E4–E8 的数据准备、预实验、训练、评测与配对报告入口。

[Zip2Zip++ 能力恢复实验](docs/recovery.md) 从原始 Phi 出发，比较常规选题、压缩感知选题和按输入类型门控的 LoRA。文档包含数据审计、独立训练环境、后台队列和验收方法。

原版 Phi 的[投机解码单卡复测](docs/h100-inference.md#原始-phi-的单请求投机解码)覆盖 32 对请求，加速 **1.35×**，15 对完整生成序列一致。[历史全量对照](docs/recovery-eval.md#分层词典投机解码对照)覆盖 2,483 对，后段有同卡争用，1,087 对完整序列一致。两批 CUDA 测时、CPU 回放与下方 Apple M5 的 64 题结果分别报告。

[微调后的能力损失与研究优先级](docs/quality-research-priorities.md) 对照论文和本地评测，列出代码生成与复杂数学推理的首批排查任务，以及长文、指令跟随和压缩收益的验收方式。

[论文 GSM8K 复核](docs/quality-paper-gsm.md) 使用官方 1,319 道测试题、两示例和 256 个模型输出单元。Zip2Zip++ 本地答对 891 题，作者报告 894 题。下面两轮质量实验采用零示例和不同的生成预算，成绩需分开解读。

[答完一题为何继续出题](docs/quality-continuation.md) 核对了数学训练语料中的题间边界，并用相同训练输入、只改一个监督标签的对照实验验证其影响。报告分别统计首题答案与续题行为。

[Zip2Zip++ 质量实验](docs/quality-experiments.md) 包含分布蒸馏、词内监督、自适应拆分，以及数学、代码和长文回归检查。[首轮结果](docs/quality-results.md) 显示候选通过压缩约束，留出集未达到提升门槛，默认推理仍使用原版。可从仓库根目录运行 `.venv/bin/python -m quality --help`。

[第二轮实验和单题推理示例](docs/quality-transfer.md) 记录数学停止规则、主干插值、Python 静态修复和函数续写。新增 256 道数学题中，只在完整数值答案处停止就让主评分从 15 题提升到 210 题，严格格式匹配仍为 2 题。代码收益和压缩约束需分别检查，所有策略均需显式启用。

本仓库研究在线词典如何加速 **Zip2Zip++** 和原版 **Phi-3.5** 的推理，包含四个核心模块。

1. **裁空更新（`TrimUpdates`）** 跳过首步 4,096 行词典更新表中的尾部空行，减少组合器冗余计算。已测短答样本逐单元一致。
2. **动态词表策略探索接口**：完整覆盖 `q1` / `q2` / 非对称准入、边界过滤、满载叶子淘汰、参考答案/自采样静态预热（`SeededCodec` + `SeedWeights`）以及无压缩基线（`no_compression`）对照。
3. **共享前缀 KV + 分层词典引擎（`PrefixCacheEngine` / `PrefixSnapshot`）**：面向 Zip2Zip++“KV Cache 与动态在线词典强耦合”特性，将前缀压缩 KV、分层词典只读区 `[0, M)` 与两套组合器前 `M` 行权重联合快照复用，支持深拷贝与只读浅共享两种恢复模式。
4. **分层在线词典投机解码（Speculative Decoding）** 用请求私有词典和只读前缀词典提出候选，由冻结的原版 Phi-3.5 并行验证，无需额外草稿模型。

在 4-shot GSM8K 的 **64 题四组对比**中，分层词典投机解码用时 **1,060.68 s**，比开启前缀缓存的原版 Phi-3.5 少 **39.2%**，比优化后的 Zip2Zip++ 少 **23.7%**。人工复核后答对 **55/64** 题。

> 安装依赖后可直接运行两项 CPU 自检。仓库不附带模型、数据集或实验输出，完整评测的下载命令和运行顺序见下文。

---

## 核心实测结论一览（Apple M5 24 GB · MPS BF16）

| 优化方向 | 核心机制 | 关键实测结果 | 正确性 / 无损性 |
|---|---|---|---|
| **① 裁空（`TrimUpdates`）** | 仅向输入/输出组合器送入有效新建词条行（而非固定 4,096 行） | 短答 E2E **−69.26%**（TTFT **−78.32%**），长答 TTFT **−91.55%** | 所测样例逐 token 一致，logits 差 `0` |
| **② 单请求词表策略探索** | 对比 `q2`、非对称准入、边界过滤、满载叶子淘汰、静态预热（参考答案/自采样） | 单请求常规长度下**无策略能稳定超越原版 `q1` + `trim`**（`warmstart_ngram_128` 15 题配对 E2E 仅 −1.24% 且 20 题正确率 75%→70%） | 改变 `q1` 分布均伴随轨迹偏移风险 |
| **③ 共享前缀 KV + 分层词典** | 联合缓存前缀 KV + 分层词典 `[0, M)` + 前 `M` 行组合器向量（`cached_shallow`） | 真实学术论文 TTFT **−91.3%（11.5×）**、真实 Python 源码 TTFT **−83.3%（6.0×）**、首步组合器行数 **−98.7%–99.1%**、代码前缀 KV 体积比无压缩省 **37.9%**；复用 ≥ 2 次即回本 | **结构/词典/RoPE/首输出 100% 一致**，余弦相似度 `0.999995–1.000000`，快照零污染 |
| **④ 分层在线词典投机解码（Speculative Decoding）** | 私有层优先，前缀层回退，原版 Phi-3.5 并行验证最多 5 个候选 | **1.669 token/前向**，总耗时 **1,060.68 s**，相对 Phi-3.5 前缀缓存加速 **1.64×** | CPU FP32 自检生成 ID 全等。MPS BF16 答对 **55/64**，与基线完整序列相同 **31/64** |

### 4-shot GSM8K 64 题四组对比

用 test 第 64–67 题作示例，第 0–63 题作评测，固定 769 个前缀 token，贪心解码上限为 512 个基础 token。总时间为逐题 E2E 之和，包含反分词，排除加载、预热、快照构建、判分和写盘。

| 实测指标 | Phi-3.5 + 前缀 KV | Zip2Zip++ 原生 | Zip2Zip++ 裁空 + 前缀 KV | Phi-3.5 + 分层词典投机 |
|---|---:|---:|---:|---:|
| 正确率（人工复核） | 54/64（84.38%） | 46/64（71.88%） | 50/64（78.13%） | **55/64（85.94%）** |
| 脚本严格数值匹配 | 54/64 | 43/64 | 46/64 | **55/64** |
| 总推理时间（s） | 1,743.23 | 2,922.28 | 1,389.74 | **1,060.68** |
| 单题 E2E 中位数（s） | 24.83 | 32.60 | 20.34 | **15.55** |
| TTFT 中位数（ms） | 499.2 | 4,696.6 | 934.7 | **373.5** |
| 每个基础 token 耗时中位数（ms） | 149.22 | 169.22 | 123.50 | **95.29** |
| 每次前向平均生成的基础 token 数（含首步） | 1.000 | 1.251 | 1.252 | **1.669** |

脚本提取首题显式数值答案。人工复核补回了因单位、百分号等格式漏判的答案，详见 [三组性能研究](docs/性能研究.md)。投机组使用 `tiered_lzw_ngram`、`draft_k=5`，草稿触发率 **90.64%**、接受率 **21.22%**，私有层与前缀层分别占命中的 **82.1%** 和 **17.9%**。

“无损”指在相同历史下目标模型给出相同 argmax 时，验证器严格复现其贪心选择。MPS BF16 下并行验证与单步解码的浮点舍入可能不同，本次有 **31/64** 题逐 token 完全一致。多答对 1 题不能据此推断普遍的精度提升。详见 [分层词典无损投机解码](docs/分层词典无损投机解码.md)。

---

## 仓库目录结构

```text
.
├── runtime/                                  # 模型加载与请求状态隔离校验
│   ├── request_state_setup.py                # Zip2Zip++ 本地权重加载、设备/精度与环境采集
│   ├── request_state_probes.py               # 动态词典、组合器缓存与 KV 状态探针
│   ├── request_state_inputs.py               # 请求状态校验输入构造
│   ├── check_request_state.py                # 串行重置与批内词典隔离验证脚本
│   ├── request-state-requirements.txt        # 核心依赖清单
│   └── request-state-validation.md           # 请求状态验证说明
│
├── tokenization/                             # 裁空、增量 BPE 与词表策略调用接口
│   ├── run_model_eval.py                     # TrimUpdates 核心实现与正式模型评测入口
│   ├── admission_probe.py                    # ProbeBook（可配置准入/边界规则的在线词典）
│   ├── vocab_strategy_screen.py              # 非对称准入、边界过滤与满载叶子淘汰离线快筛
│   ├── screen_warmstart.py                   # 零泄露前缀闭包种子词典构造与离线快筛
│   ├── eval_warmstart_model.py               # SeededCodec / SeedWeights 静态预热真机接口
│   ├── eval_warmstart_128_15q.py             # 15 题扩大样本配对评测（baseline_q1 vs K=128）
│   ├── eval_self_warmstart_and_nocomp.py     # 自采样预热与无压缩对照（no_compression）接口
│   ├── phi_incremental.py                    # 增量 BPE Python 封装
│   ├── phi_bpe_rust/                         # Phi 特化 Rust 增量 BPE 源码
│   ├── bench_combined*.py / batch_prefill.py # 组合路径（trim + 增量 BPE）与批处理评测
│   └── profile_stages.py                     # 首步与解码分阶段耗时拆账
│
├── prefix_cache/                             # 共享前缀 KV + 分层词典核心引擎
│   ├── prefix_snapshot.py                    # PrefixSnapshot & PrefixCacheEngine（核心接口）
│   ├── eval_prefix_cache_phase1.py           # 4-shot GSM8K / 长文档 / 多轮对话三场景评测
│   ├── eval_real_docs_phase1.py              # 真实论文散文 vs Python 源码对照与摊销分析
│   └── eval_gsm64_three_way.py               # 原版 Phi-3.5 与两组 Zip2Zip++ 对照，生成 64 题基线
│
├── speculative_decoding/                     # 分层在线词典投机解码
│   ├── __init__.py
│   ├── tiered_dict_spec.py                   # TieredDraftIndex、Phi35SpeculativeEngine 与 CPU 自检
│   └── eval_tiered_dict_spec_gsm.py          # 64 题基线离线回放及 MPS 第四组评测
│
└── docs/                                     # 完整技术方案与实验总结文档
    ├── Zip2Zip分词策略优化总结.md            # trim / q2 / 基础 BPE 加速总结
    ├── 词表策略探索.md                       # 六大词表策略离线快筛 + 20 题真机实测总报告
    ├── 共享前缀KV与分层词典方案.md           # 源码摸底、联合快照设计与真实文档实测报告
    ├── 性能研究.md                           # 64 题三组对比与判分复核
    ├── 分层词典无损投机解码.md               # 草稿验证机制与 64 题四组对比
    └── kv_management可执行策略.md            # 面向有限容量缓存池的后续 KV 驱逐策略调研
```

---

## 核心调用机制说明

### 1. 裁空更新（`TrimUpdates`）
实现位于 `tokenization/run_model_eval.py`。
原生 `zip2zip` 在首步 Prefill 时固定构造 4,096 行更新张量送入输入/输出两套组合器。`TrimUpdates` 拦截 `internal_codebook_manager` 的更新缓冲，在送入设备前裁掉全批共有的尾部空行，仅对实际新建的 `m` 个词条执行组合器前向，再按原槽号写回 4,096 槽缓存，与原生计算完全数学等价。

### 2. 静态预热与无压缩对照接口
- **`SeededCodec` & `SeedWeights`**（`tokenization/eval_warmstart_model.py`）：离线对满足 LZW 前缀闭包的 `K` 个高频种子词预计算一次输入/输出组合器向量；请求开始时写入动态词典前 `[0, K)` 槽，在线新建词从槽位 `K` 顺延，兼容 `TrimUpdates`。
- **`no_compression`**（`tokenization/eval_self_warmstart_and_nocomp.py`）：绕过在线词典与组合器，直接调用 Phi-3 主干与前 32,064 行基础词表投影逐基础 token 推理，用于量化开启压缩的净加速与质量收益。

### 3. 共享前缀 KV + 分层词典引擎（`PrefixCacheEngine`）
实现位于 `prefix_cache/prefix_snapshot.py`，核心设计针对 Zip2Zip++ 的四个耦合状态：

```python
# 1. 构建不可变前缀快照（前缀必须结束在普通受保护特殊 token，如 <|end|>=32007，保证零跨界 LZW 合并）
snapshot = engine.build_snapshot(prefix_base_ids)
# 快照内打包：
#   - 32 层前缀压缩 KV 张量（只读）
#   - 分层词典只读区 [0, M) 定义 + 压缩单元序列 + 基础 token 偏移 base_offset_P
#   - 输入/输出组合器前 M 行权重缓存 hyper_embed_prefix / hyper_lm_head_prefix 与跨度

# 2. 命中快照执行增量后缀 Prefill + Greedy Decode（kv_copy_mode 支持 "deep" / "shallow"）
result = engine.run_with_snapshot(
    snapshot,
    full_base_ids,
    max_new_base_tokens=64,
    kv_copy_mode="shallow",
)
```

关键工程保证：
- **100% 忠于原版 `q1` 分布**：切分点严格校验为普通 `disabled_ids`（排除兼作 pad/EOS 的 `32000`），后缀新建词条顺延写入私有区 `[M, M + m_i)`，仅对后缀 `m_i` 行运行组合器。
- **独立 `DynamicCache` 零污染**：`Phi3Attention` 会原地 `update()` 传入的 cache 对象，引擎为每次请求新建独立 `DynamicCache` 与独立 `DynamicLayer`，`shallow` 模式下只读共享前缀张量并严禁调用会 `zero_()` 的 `reset()`。
- **显式二维 `attention_mask` + 自有循环**：绕过 `Zip2ZipModel.generate()` 入口的强制 `reset()`，并防止 Transformers 将跳跃的 `base_token_end` RoPE 位置误判为 packed sequence。

### 4. 分层在线词典投机解码（Speculative Decoding）

实现位于 `speculative_decoding/tiered_dict_spec.py`。以 `draft_k=5` 为例，每轮按以下顺序生成。

1. `TieredDraftIndex` 为共享前缀建立只读 LZW 和 N-gram 索引。每个请求单独学习题目后缀与已确认的生成 token，优先从私有层找续写，未命中时查前缀层。每层先匹配较长的后缀，长度相同时优先 LZW。
2. `Phi35SpeculativeEngine.generate()` 复用前缀 KV，将上一枚待写入 KV 的 token 和最多 5 枚候选一起送入原版 Phi-3.5。若前两枚匹配、第三枚不匹配，就提交前两枚和目标模型在第三个位置的纠正 token。全部匹配时额外提交模型预测的下一枚，遇 EOS 或达到预算即停止。
3. `DynamicCache.crop()` 裁去未提交的候选，最后一枚已输出 token 留给下一轮输入。每轮推进 1–6 枚基础 token，共享前缀保持只读。

---

## 环境准备与快速运行

### 1. 安装依赖并跑 CPU 自检

以下命令在仓库根目录执行，推荐 Python 3.12。可编辑安装会读取 `pyproject.toml` 中的依赖，无需配置 `PYTHONPATH`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

python speculative_decoding/tiered_dict_spec.py --self-test
python -m prefix_cache.eval_gsm64_three_way --self-test
python -m speculative_decoding.eval_tiered_dict_spec_gsm --help
```

两项自检均使用 CPU FP32 随机小模型。第一项检查贪心输出、部分或全部接受、EOS、KV 回滚与快照隔离。第二项在新克隆且未指定输入时使用临时 tokenizer 和合成 ID，检查三组生成、快照和断点续跑。准备好真实输入后可加 `--gsm8k-path data/gsm8k-test.jsonl` 复测。

### 2. 准备模型和数据

已有本地文件时可跳过下载。两份模型使用实验固定版本，GSM8K 使用原始 test JSONL。

```bash
hf download microsoft/Phi-3.5-mini-instruct \
  --revision 2fe192450127e6a83f7441aef6e3ca586c338b77 \
  --local-dir models/microsoft/Phi-3.5-mini-instruct
hf download epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct \
  --revision 6531c3c9490e4510c6fc9101d806e4ffa945f5bb \
  --local-dir models/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct
mkdir -p data
curl -fLsS https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data/test.jsonl \
  -o data/gsm8k-test.jsonl
```

两个 GSM64 评测脚本都按 **命令行参数 > 环境变量 > 仓库内默认位置** 选择模型。默认路径相对仓库根目录解析。使用外部目录时，将 `PHI35_BASE_MODEL_DIR` 和 `ZIP2ZIP_MODEL_DIR` 分别设为相应的本地模型目录。

| 输入 | 默认路径 | 命令行覆盖 | 环境变量 |
|---|---|---|---|
| 原版 Phi-3.5 | `models/microsoft/Phi-3.5-mini-instruct` | `--base-model-dir` | `PHI35_BASE_MODEL_DIR` |
| Zip2Zip++ | `models/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct` | `--zip2zip-model-dir` 或 `--model-dir` | `ZIP2ZIP_MODEL_DIR` |
| GSM8K | `data/gsm8k-test.jsonl` | `--gsm8k-path` 或 `--gsm8k` | — |
| 投机评测用的 64 题基线 | `outputs/gsm64_three_way/phi35_base_prefix_cache.jsonl` | `--baseline-jsonl` | — |

脚本校验 GSM8K 文件的 SHA-256 为 `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14`。可先核对全部 64 条提示词的基础 ID，此步骤只需两套 tokenizer 和数据集。

```bash
# 使用其他模型目录时可修改以下两行。按默认位置下载时可省略。
export PHI35_BASE_MODEL_DIR="$PWD/models/microsoft/Phi-3.5-mini-instruct"
export ZIP2ZIP_MODEL_DIR="$PWD/models/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct"
python prefix_cache/eval_gsm64_three_way.py --check-tokenizers --gsm8k-path data/gsm8k-test.jsonl
```

### 3. 生成三组结果及基线（MPS）

正式评测需要支持 BF16 的 Apple MPS 和 macOS 14 或更高版本。表中数据来自 Apple M5。为复现实验，关闭 MPS 的 CPU 回退。

```bash
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m prefix_cache.eval_gsm64_three_way --max-cases 64
```

默认写入 `outputs/gsm64_three_way/`，每组一个 JSONL，另有 `summary.json`。只需基线时可加 `--arms phi35_base_prefix_cache`。三组脚本构造评测协议时会核对两套模型的权重文件。若用 `--output-dir` 更改目录，下一步请通过 `--baseline-jsonl` 指向生成的基线。

### 4. 回放基线（CPU）与运行第四组（MPS）

两种运行方式都需要完整的 64 题 Phi-3.5 基线。已有基线时可直接做 CPU 回放，需两套 tokenizer、Zip2Zip++ 压缩配置和 GSM8K 文件，无需加载模型权重。

```bash
python -m speculative_decoding.eval_tiered_dict_spec_gsm --offline \
  --baseline-jsonl outputs/gsm64_three_way/phi35_base_prefix_cache.jsonl

python speculative_decoding/eval_tiered_dict_spec_gsm.py \
  --mode tiered_lzw_ngram --draft-k 5 --max-cases 64
```

`--offline` 在终端报告 `tiered_lzw_ngram` 和 `lzw_only` 各自取 `k=3, 5, 8` 的六组统计。MPS 投机评测默认跑前 10 题，上例显式跑满 64 题，输出至 `outputs/tiered_dict_spec/tiered_dict_spec_tiered_lzw_ngram_k5.jsonl`。两个评测脚本均支持 `--output-dir` 和同一协议下的断点续跑。

### 5. 其他实验入口

```bash
python -m runtime.check_request_state --experiment inputs
python -m prefix_cache.eval_prefix_cache_phase1 --gsm8k data/gsm8k-test.jsonl
python prefix_cache/eval_prefix_cache_phase1.py --help
python -m prefix_cache.eval_real_docs_phase1 --help
```

真实文档评测通过 `--paper-pdf` 指定论文 PDF、`--code-file` 指定源码。其他评测的完整选项见各自的 `--help`。
