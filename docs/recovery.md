# Zip2Zip++ 能力恢复实验

[首轮运行记录](recovery-run.md) · [数据构建](recovery-data.md) · [难度筛选](recovery-selection.md) · [评测及验收](recovery-eval.md) · [模型与数据摘要](../recovery/experiment.lock.json)

本文记录首轮无缩放实验。当前底模使用[原生 LongRoPE 重训的 E3](recovery-longrope.md)。

首轮从原始 Phi-3.5-mini-instruct 出发，验证三个问题。修复混合语料中的题间边界并加入独立任务能否恢复解题和编程能力？同等训练预算下按压缩难度选题是否有额外收益？把部分低秩更新限制到已消费的 HyperToken，是否能在保留压缩收益的同时减少基础能力损失？

| 组 | 数据 | 主干 | 对照含义 |
|---|---|---|---|
| R0 | 无额外训练 | 原始 Phi | 原模型参考 |
| R0-greedy / R0-spec | 无额外训练 | 同一份原始 Phi 和前缀快照 | 单请求贪心与分层词典投机解码配对，单独报告 |
| R2 | 作者发布 | 发布的 Zip2Zip++ | 验收基准 |
| E1 | 修复后的混合语料，新增任务分桶随机抽取 | 每个投影共享秩 32 | 与 R2 比较整套重训配方 |
| E2 | 混合窗口与 E1 相同，独立任务一半随机、两种高损失差各四分之一 | 同 E1 | 与 E1 隔离选题效果 |
| E3 | 直接读取 E2 的同一批文件和行号 | 共享秩 8，动态词专用秩 24 | 与 E2 隔离门控效果 |

E1 与 R2 的差异还包括样本归一化、训练输出掩码与运行时。不要把 E1 相对 R2 的变化全部归因于某一种题源。所有 E 组都保留未合并的适配器，原始权重和既有默认推理入口不变。

E1–E3 报告全部生成后，队列在评测卡上追加一次[分层词典投机解码对照](recovery-eval.md#分层词典投机解码对照)。比较两种解码方法的质量、耗时和逐题序列一致率，并与已完成的 R0、R2、E1–E3 配对比较得分。投机组每个基础 token 仍占一个模型位置，单独统计前向次数。E1–E3 继续按 R2 的压缩节省量验收。

## 原版语料诊断

[审计脚本](../recovery/audit.py)复查了原始 432,630 条训练记录。按数据源分别把原文加 BOS/EOS 后连续切成 4,096 个基础 ID 的窗口，使用发布的 Phi 分词器、保护集合和 Rust LZW 编码器。一个窗口至少需要 2,049 个单元才能得到 2,048 组输入和右移标签。每 4,096 条文档重置一次各来源缓冲，尾部不满窗口的 ID 单列。这里估算分领域的过滤暴露程度，实际混合训练窗口会跨来源。

| 来源 | 完整窗口 | 压缩后不足 2,049 单元 | 占比 |
|---|---:|---:|---:|
| Stack | 59,237 | 15,977 | 26.97% |
| NuminaMath | 47,130 | 47 | 0.10% |
| UltraChat | 47,117 | 16 | 0.03% |
| FineWeb-2 | 35,365 | 0 | 0 |
| FineWeb-Edu | 54,173 | 0 | 0 |

Stack 的 26,744 篇文档中，Magika 1.0.3 将 10,324 篇识别为 HTML，9,363 篇为 Java，2,606 篇为 JavaScript，1 篇为 Python。直接对全部文档运行 Python 3.12 的 `ast.parse`，54 篇整篇解析成功，其中 1 篇含函数定义。语言识别和整篇解析都可能漏掉混合语言中的局部代码。原混合流继续采用官方窗口过滤，新增 KodCode 与数学任务各自独占一个窗口，不受这个阈值影响。

## 研究依据

- [Zip2Zip++ 表 5](https://arxiv.org/pdf/2610.13605v1#page=18)和[作者训练仓库](https://github.com/epfl-dlab/zip2zip-plus-plus/tree/e4125ad10b51419104cf648998aec0640f520560)提供训练配置。[Rho-1](https://arxiv.org/abs/2404.07965)对参考损失差的使用和 [LESS](https://arxiv.org/abs/2402.04333) 的能力定向选择启发了两个诊断量。这里按整题抽样，监督保留整个回答。
- [SelfCodeAlign](https://arxiv.org/abs/2410.24198) 使用执行反馈。这里对独立实现重新运行隔离测试。[Shorthand for Thought](https://arxiv.org/abs/2604.26355)区分可压缩的重复结构和高信息内容，因此按结构报告评分，不能仅由整体压缩率推断信息损失。
- [CogVLM](https://arxiv.org/abs/2311.03079) 和 [Image-LoRA](https://arxiv.org/abs/2512.19219) 探索按输入类型分配更新。[U-LoRA](https://arxiv.org/abs/2610.05800) 讨论条件门控。本轮固定二值门，不训练路由器。
- [KaVa](https://arxiv.org/abs/2510.02312) 和 [Byte-Prefix Marginalization](https://arxiv.org/abs/2607.22334) 分别提供后续 KV 表示分析和跨词表监督线索。本轮只对合法的下一单元按首个基础 ID 汇总概率，不能据此声称已对完整字符串做边缘化。

## 训练实现与边界

本机为 CUDA 12.4、PyTorch 2.5.1。上游项目配置依赖 CUDA 13 夜间版与 TorchTitan。[加载器](../recovery/setup.py)按提交和文件摘要直接接入官方 `Zip2ZipDataset` 与 `LoRALinear`，避开对完整集群运行环境的依赖。解码器使用 Transformers 的 Phi，组合器使用 zip2zip 0.2.0 的兼容实现，训练循环采用 DDP 与 SDPA。未运行原仓库的整套集群脚本。

- [窗口](../recovery/windows.py)用种子 42 打乱修复后文档，划分 24 个独立片段，按轮转顺序取 96,000 个不重复的混合窗口。Numina 和 UltraChat 只监督助手内容、结束标记和文档结束，普通文档监督正文和结束。新增任务独立构词典，提示和预填不计损失，末尾监督 `<|end|>`。跨掩码边界的合并只有全部子词均可监督时才计入。补齐仅在当前微批内实现，省去整批末尾全为 padding 的计算。
- [训练](../recovery/train.py)每步固定混合 12、数学 2、代码 2，按样本对有效位置求均值后再对全局 16 个窗口等权求均值。每组 8,000 步，名义 262,144,000 个位置。BF16 前向、FP32 可训练参数与 AdamW 状态，β 为 0.9 与 0.999，权重衰减 0.01，梯度裁剪 1。800 步线性预热至 0.0003，余弦降至 0.00001。沿用发布元数据的下一单元类型辅助损失，系数 0.05。类型预测头不参与推理或路由。
- [模型](../recovery/model.py)冻结原始 Phi，沿用作者未缩放的训练 RoPE，使用展开跨度末端下标。保护特殊 ID 与十个数字，最大长度 4，容量 4,096。两套独立组合器以首词残差开始，同宽时将末层 LayerNorm 权重和偏置置零。训练时按窗口实际可用行数裁剪词典，至多 2,048 行。
- 发布版本按压缩位置近似输出词典的行数。三组训练统一按已消费前缀安装行数精确掩码。LZW 每次失配在读到下个单元首 ID 时安装一行，保护 ID 和已达合并上限的短语会重置缓冲。少量目标恰好是尚未安装的下一行，会单独计数并跳过损失。单元测试对照 Rust 逐步重放。此选择与作者 v0.6.4 有差异。
- 每层 Q、K、V、O、gate、up、down 各有独立的 A 和 B。Phi 的两个融合投影内部仍分开计算各块。E3 在 A 的 32 维输出上保留前 8 维，仅当本位置输入 ID ≥ 32,064 时保留其余 24 维，再乘 B，两支缩放均为 1。原生 `forward`、`generate` 和前缀快照从本次输入取门控。批量嵌入路径显式传入布尔掩码。无压缩路径只用共享分支。激活重计算重新绑定同一掩码，不把前次请求或未来标签带入门控。
- 日志累计报告 `base`（展开的完整窗口，含最后一个标签）、`units`（非填充输入单元）、`supervised`（有效目标单元）、`unavailable`（无法从活跃词典生成的目标）和 `dynamic`（动态输入单元）。每 1,000 步按每域 128 条独立样本检查损失，开发集不参与评分和选题。

## 环境与重建

从仓库根目录运行。使用 Python 3.12、tmux 及支持 BF16 的 NVIDIA 卡。模型默认位置见 [quality 实验说明](quality-experiments.md)。也可以提前配置 `PHI_MODEL_DIR` 和 `ZIP2ZIP_MODEL_DIR`，分别指向原始 Phi 和已发布 Zip2Zip++。清单记录两份模型的版本、权重与配置文件 SHA-256。

```bash
python3.12 -m venv .train
.train/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu124 torch==2.5.1+cu124
.train/bin/python -m pip install -r recovery/requirements-cu124.txt
.train/bin/python -m pip install -e '.[recovery]'
.train/bin/python -m pip check
.train/bin/python -m recovery.setup --models --papers
.train/bin/python -m quality prepare
```

按[数据构建](recovery-data.md)准备评测、去重和示例排除文件，然后运行[筛选](recovery-selection.md)。下载原始混合语料后可用 `.train/bin/python -m recovery.audit` 复查原版语料统计。论文位于 `papers/recovery/`，官方源码位于 `data/recovery/official/`。训练数据、评分明细、模型和日志仅在 Git 忽略目录内写入。请留出足够的存储空间，每个完整恢复点约 5.8 GiB。

```bash
OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES='' .train/bin/python -m pytest -q recovery quality
.train/bin/python -m recovery.evaluate audit
mkdir -p outputs/recovery/eval
tmux new-session -d -s z2z-eval-supervisor '.train/bin/python -u -m recovery.eval_queue --gpus 2,6 >>outputs/recovery/eval/supervisor.log 2>&1'
tmux new-session -d -s z2z-recovery '.train/bin/python -u -m recovery.queue run --gpus 0,1,4,5 --eval-gpus 2,6 >>outputs/recovery/queue.log 2>&1'
.train/bin/python -m recovery.queue status
```

[调度器](../recovery/queue.py)接受明确分配的 GPU 列表。附加 `--wait` 可在另行启动的数据处理和难度筛选完成前排队。三个两步预实验分别写到 `outputs/recovery/pilot/`，第 1 步实际重载参数与优化器后继续，最后再检查原生推理、批量推理和共享前缀 KV 缓存。正式训练重新从原始 Phi 初始化。每组优先 4 卡，显存紧张时启用激活重计算并可降至 2 或 1 卡，单卡微批为 1，全局窗口不变。分配八张训练卡时可同时运行 E1 和 E2。单组训练结束后自动在独立评测卡上运行开关压缩两种模式，并生成配对报告。最终评测等候三套基线齐全。

- 使用 `tmux list-sessions` 和 `tail -f outputs/recovery/queue.log` 检查队列。子会话名形如 `z2z-pilot-E3`、`z2z-train-E1`、`z2z-eval-E1-off`，各自的日志和退出码在 `outputs/recovery/queue/`。进度看 `outputs/recovery/train/E1/metrics.jsonl`，基线见 `outputs/recovery/eval/supervisor.json`。
- 第 200 步额外保存并重载一次，之后每 500 步保存。每个恢复点核对权重、优化器和步数，最后才写 `verified.json`。中断后重启相同队列命令即可从最后一个完整恢复点恢复。样本索引由全局步数决定，重启后的历史日志保留，以最近的 `start` 区分尝试。重新划分设备可能改变浮点归约顺序。不要对 E3 使用普通 LoRA 合并。
- `outputs/recovery/eval/E1.json` 等报告列出分项、配对区间、六项绝对节省量和回归风险。只有正式结果齐全才能判断是否达到相对 R2 提升 2 点的门槛及 5 点的目标。

```python
from recovery.model import load_candidate

model = load_candidate("outputs/recovery/train/E3/step-08000", "cuda")
```
