# 性能恢复评测

[批量推理与评分复核](training-free.md) 说明新建评测和历史静态批次之间的区别、独立数学复核列及效率指标。下文原始分数保留历史口径。

每个模型使用同一份输入和评分脚本。R0 为原始 Phi，R2 为已发布的 Zip2Zip++。R2、E1、E2、E3 各跑两遍，第二遍加 `--off`，直接使用对应模型的基础词表和主干。关闭压缩时 E3 的专用分支始终关闭。每道题重新创建 KV 缓存与词典。模型使用 BF16、SDPA 和贪心解码。

## 复跑

先准备两份模型、独立的训练环境和 [quality 资源](quality-experiments.md)。从仓库根目录执行。完整命令如下，若后台队列已经启动，请避免对正在写入的同一批题重复发起评测。

```bash
export OMP_NUM_THREADS=3 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
.train/bin/python -m recovery.evaluate prepare
.train/bin/python -m recovery.evaluate audit
CUDA_VISIBLE_DEVICES='' .train/bin/python -m pytest -q recovery/test_eval.py quality/test_pipeline.py

export CUDA_VISIBLE_DEVICES=0
.train/bin/python -m recovery.evaluate run --arm R0
.train/bin/python -m recovery.evaluate run --arm R2
.train/bin/python -m recovery.evaluate run --arm R2 --off
for arm in E1 E2 E3; do
  checkpoint=outputs/recovery/train/$arm/step-08000
  .train/bin/python -m recovery.evaluate run --arm "$arm" --checkpoint "$checkpoint"
  .train/bin/python -m recovery.evaluate run --arm "$arm" --checkpoint "$checkpoint" --off
  .train/bin/python -m recovery.evaluate report --arm "$arm"
done
```

- [准备脚本](../recovery/eval_data.py) 校验下载文件和分词器摘要，在 `data/recovery/eval/` 写入 `cases.jsonl`、去重用的 `exclude.jsonl` 和 `manifest.json`。完整评测每组 6,169 条，排除索引有 4,878 条，包括本地开发集和历史题。准备阶段以相同的在线词典计算固定参考开销。
- [执行脚本](../recovery/evaluate.py) 默认批量 32，IFEval 至多 8，RULER 至多 2，语料文档逐篇评分。题目按任务、输入长度、ID 排序。可用 `--tasks humaneval,mbpp,math500` 选任务，或用 `--shard 0 --shards 2` 等参数按固定批次分片。并行工作进程必须使用相同任务列表和分片数，并分配不同的分片编号。用 `--limit 2` 可在独立目录预跑每项前两条。
- `outputs/recovery/eval/full/<组名>/rows/` 按题追加，保留输入 ID 摘要、生成 ID、展开 ID、截断、评分和位置统计。重启时忽略末行不完整的记录，补算缺失的题目，批次划分不变。`settings.json` 固定模型路径、数据摘要、候选权重摘要、精度、后端、批量和软件版本。更改这些设置需要选择新的 `--output`。切换压缩开关的两组权重必须一致。
- [报告](../recovery/eval_report.py) 检查结果是否齐全、题号和输入摘要是否一致、输出预算和开销是否合法，写入 `outputs/recovery/eval/<组名>.json`。E2 与 E1、E3 与 E2 的额外配对要求前一组已有完整结果。单独运行 `report --arm R2` 可检查基线。

## 协议

主要模板来自[作者的 postsft 配置](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/docs/evaluation.md)。作者模板的生成预算按模型直接输出的单元数计。每个 HyperToken 在此预算中占一项，其展开位置仍计入 4,096 位置的上下文上限。起始空格通过在换行 ID 后解码保留。生成遇 EOS 或指定文本停止，评分截去停止串，已生成的完整单元仍计费。所有输入都能完整放入指定窗口。

| 项目 | 题数 | 条件与计分 |
|---|---:|---|
| HumanEval | 164 | [官方围栏模板](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/scripts/lm_eval_tasks/humaneval_instruct_fence.yaml)，预填助手函数头，最多 1,024 单元，首个结束围栏或指定顶层语句停止。每题一个程序，在隔离 WASI Python 中执行，报告 pass@1 |
| MBPP | 500 | ID 11–510，沿用本地函数签名提示、WASI 和最多 512 个展开 ID。失败和超时保留在分母中 |
| MATH-500 | 500 | [固定版本](https://huggingface.co/datasets/HuggingFaceH4/MATH-500/tree/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be)，四组固定 Minerva 多轮示例，最多 1,024 单元或生成 `Problem:` 时停止。采用 [lm-eval 0.4.9 原始评分函数](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.9/lm_eval/tasks/minerva_math/utils.py) 的 `math_verify`，另列严格句式分 |
| IFEval | 541 | 全部提示，最多 1,280 单元，按题严格通过率 |
| RULER | 100 | 本地已锁定的 `niah_single_1`，4K、8K、16K、32K 各 25 题，最多 128 个展开 ID。检查七位目标串是否出现。保留各模型的默认 RoPE，单针结果不能代表完整 RULER |
| GSM8K | 1,319 × 2 | [论文两示例](quality-paper-gsm.md) 用种子 1234 选示例，最多 256 单元，严格提取优先并单列宽松分。零示例使用本地提示与 512 个展开 ID，同时统计换行续题及其出现在明确数值答案之后的比例 |
| WikiText、Pile | 62、1,000 篇 | [WikiText-2 原始测试集文档](https://huggingface.co/datasets/EleutherAI/wikitext_document_level/tree/647234772b9554e208af6c826f23b99e3cac88c8) 和 [Pile 验证集](https://huggingface.co/datasets/mit-han-lab/pile-val-backup/tree/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4) 的作者固定子集，种子 1234，窗口 1,024 |
| 本地辅助比较 | 164、500 | HumanEval 沿用历史零示例补全提示。仓库没有旧的全量 MATH-500 成绩，此处增加零示例框选答案提示。两项均限制 512 个展开 ID，分开报告 |

零示例续题通过行首 `Given the function`、`Question:`、`Problem:` 或 `A certain number of bricks` 识别。这是基于既有实验的诊断，可能漏掉其他续题。原始输出保留供复查。

[字节困惑度](../recovery/eval_ppl.py) 使用不重叠的评分目标，最后一个不足窗口向左补上下文。给定已消费前缀，选择已激活动态词的最长匹配，逐一更新词典，校验 Rust 展开与词典，并屏蔽尚未安装的槽。该口径完整覆盖目标基础 ID，避免跨边界合并和未激活目标。它计算单一可生成切分的负对数似然，不对所有切分求和，不能直接对照作者历史切分的绝对数值。最终取 `exp(总负对数似然 / 总字节数)`。WikiText 按 lm-eval 使用还原标点后的正文评分、原始页面字节数作分母。已核查 2,546 个窗口、1,970,755 个目标基础 ID 全部可展开。

## 评分器复核与验收

本次 `audit` 用标准解本身做输入，HumanEval 164/164、MBPP 500/500 通过。Minerva 的标准化数学答案为裸字符串。使用 math-verify 0.9.0 时，官方评分器只接受 402/500 个原始标准解。例如 `11\sqrt{2}` 单独解析时可能只取 11。给同一标准答案加 LaTeX 数学定界符后接受 483/500。此差异会影响对数学能力的估计。原始结果写入 `references.json`。[辅助评分](../recovery/eval_math.py) 对所有组复读相同生成文本，把定界符版本单列为 `delimited_pct`，不参与主验收。

主分按 MATH-500 50%、HumanEval 25%、MBPP 25% 加权。提升 2 点为最低门槛，5 点为主要目标。数学使用 MATH-500，代码合并两项程序任务，分别对输入、固定参考、自由生成计算基础 ID 数减模型单元数，六项绝对节省量各需达到 R2 的 90%。IFEval、RULER 总体与各长度层下降超过 2 点均列入回归风险。R2 正确数为零的长度层单列为地板项。报告按题配对，种子 42，10,000 次 bootstrap，综合分按任务分层重采样，困惑度按文档配对。区间不包含多种子波动。

## 基线后台任务

本次后台任务由 `z2z-eval-r2` 在卡 2 执行 R2，`z2z-eval-base` 在卡 6 依次执行 R0 和 R2-off。[守护脚本](../recovery/eval_queue.py) 识别这两个会话。前一个会话未退出时，脚本不会在该设备上重复启动对应的任务。若遇显存不足等临时故障，脚本在指定设备中等待空闲显存，按原批次重跑未完成的题目。同一进度最多重试四次，非临时错误写入 `failed`。所有进度留在 `outputs/recovery/eval/`，包括各组日志、退出状态和 `supervisor.json`。其中 `reserved` 显示会话占用的设备，串行排队的组也会出现在这里。首次启动或主机重启后可在仓库根目录执行以下命令。

```bash
mkdir -p outputs/recovery/eval
tmux new-session -d -s z2z-eval-supervisor \
  '.train/bin/python -u -m recovery.eval_queue --gpus 2,6 >> outputs/recovery/eval/supervisor.log 2>&1'
cat outputs/recovery/eval/supervisor.json
```

守护脚本只负责基线。E1–E3 及其报告由训练队列执行。

## 分层词典投机解码对照

**两次计时分开使用。** 2026-12-22 [带进程监控的单卡复测](h100-inference.md#原始-phi-的单请求投机解码)取四个任务各 8 题，共 32 对，合计加速 1.35×，完整生成 ID 相同 15 对。以下历史全量结果的后段存在同卡争用。

[单请求配对脚本](../recovery/speculative.py)使用[上游 d4286a2](https://github.com/wytpku/zip2zip/commit/d4286a20c87900a2ead57aef8fde724bf2273ca3) 的 `Phi35SpeculativeEngine`。原始 Phi 的两条推理路径共享同一份只读前缀 KV，并为每次请求单独恢复缓存。R0-greedy 每轮只生成一个基础 token。R0-spec 使用 `tiered_lzw_ngram`，优先查询本题的私有词典，未命中时回退到共享前缀，每轮最多验证 5 个候选。验证过程中逐个检查 EOS 和任务停止串，停止串落在接受块中间时立即截断并回滚多余 KV。

两组固定 CUDA、BF16、eager attention、批量 1，使用[模型清单](../recovery/experiment.lock.json)中的原始 Phi 权重和 Zip2Zip++ 词典配置。每项任务在全部冻结提示的基础 ID 上取最长公共前缀，随后才选取预跑子集。每次只向生成器提供提示、预算和停止规则。各任务均沿用上文评分协议。

### H100 全量配对结果

本地 `outputs/recovery/eval/speculative/full/` 中的 `settings.json` 记录 NVIDIA H100 80 GB HBM3、PyTorch 2.5.1+cu124 和 Transformers 4.57.1。从 `rows/` 逐行复核了 2,483 个唯一题号，两组耗时、正确数、得失和完整基础 ID 序列一致数均与 `report.json` 相符。下表箭头表示贪心组 → 投机组，得失分别统计投机后由错变对和由对变错的题数。

| 任务 | 端到端总耗时（秒） | 加速比 | 首 token 延迟中位数（毫秒） | 答对数 | 得 / 失 | 完整序列一致 |
|---|---:|---:|---:|---:|---:|---:|
| HumanEval | 425.32 → 332.06 | 1.28× | 37.84 → 40.15 | 114 → 115 | 2 / 1 | 88/164 |
| MBPP | 2,479.06 → 1,960.45 | 1.26× | 28.28 → 28.32 | 204 → 199 | 6 / 11 | 230/500 |
| MATH-500 | 5,440.63 → 3,493.44 | 1.56× | 32.57 → 32.69 | 188 → 186 | 20 / 22 | 116/500 |
| GSM8K 两示例 | 5,607.59 → 3,774.30 | 1.49× | 46.94 → 46.73 | 1,023 → 1,034 | 28 / 17 | 653/1,319 |

四项请求耗时分别求和后，贪心组为 13,952.60 秒，投机组为 9,560.25 秒，二者之比为 1.46×。完整序列一致的有 1,087 题。三项主任务综合分为 46.38 → 46.08，配对差值 −0.30 分，95% 区间为 [−1.70, +1.11]。该区间只反映按题重采样的质量差异。GSM8K 不参与综合分。

**本轮没有独占 GPU。** 按 `outputs/recovery/queue/spec-after-recovery.log`，投机对照于 12 月 20 日 18:55 至次日 01:30 在 GPU 2 运行。同期 `outputs/recovery/validation/logs/run.log` 记录从 00:44 开始在 GPU 2 启动多项长文评测，覆盖最后一项 GSM8K 的部分时段。未记录逐题并发负载。每题两条路径各计时一次，交替先后顺序，尚无独立重复轮次。若需估计稳定加速比，应在同一张独占卡上用独立输出目录重复整轮。此处的两示例 GSM8K 与 Apple M5 上固定四示例、64 题的提示、预算及评分不同，不能跨设备比较加速比。

### CPU 固定序列回放

| 任务 | 配对题数 | 公共前缀 ID 数 | 生成预算 | CPU 回放每次前向生成的 token | 草稿接受率 |
|---|---:|---:|---:|---:|---:|
| HumanEval | 164 | 19 | 1,024 | 1.338 | 19.47% |
| MBPP | 500 | 1 | 512 | 1.356 | 24.69% |
| MATH-500 | 500 | 684 | 1,024 | 1.764 | 28.74% |
| GSM8K 两示例 | 1,319 | 3 | 256 | 1.587 | 19.56% |

上表回放的是既有 R0 在 SDPA、批量 32 下生成的 540,500 个基础 token。回放只向词典追加已确认的 ID。假设生成序列保持不变，计入每题一次后缀预填，前向次数从 540,500 次降到 341,047 次，减少 36.90%。每次并行验证的计算量随候选长度变化，实际耗时和质量见上方 CUDA 配对结果。

### 运行与恢复

新版 `recovery.queue run` 会在三份 E 组报告完成后执行一次完整对照，优先使用 `--eval-gpus` 中的一张卡。旧版队列运行期间，可用以下命令单独排在其后。已有 `z2z-spec-after-recovery` 等待时无需再次启动。等待进程阻塞在原队列的文件锁上，释放后检查三份报告是否齐全。若原队列提前失败，先恢复主队列。

```bash
tmux new-session -d -s z2z-spec-after-recovery \
  '.train/bin/python -u -m recovery.queue speculative --wait --eval-gpus 2,6 >>outputs/recovery/queue/spec-after-recovery.log 2>&1'
.train/bin/python -m recovery.queue status
```

以下是独立运行方式。回放读取原有 R0 记录，正式 GPU 对照重新生成两组答案。用 `--limit 2` 可在独立目录预跑每项两题。每道题的两组结果在同一行提交，重启时跳过完整配对，拒绝重复 ID、提示摘要变化或运行设置漂移。

```bash
CUDA_VISIBLE_DEVICES='' .train/bin/python -m recovery.speculative replay
CUDA_VISIBLE_DEVICES=0 .train/bin/python -m recovery.speculative run --limit 2
CUDA_VISIBLE_DEVICES=0 .train/bin/python -m recovery.speculative run
CUDA_VISIBLE_DEVICES='' .train/bin/python -m recovery.speculative report
```

默认输出在 `outputs/recovery/eval/speculative/`。回放写入 `replay.json`，完整配对写入 `full/rows/`、`full/settings.json` 和 `full/report.json`，预跑用 `pilot-2/`。队列日志为 `outputs/recovery/queue/eval-speculative.log`。

同一输出目录的 `run` 会跳过已有配对。独立复测时为每轮创建新目录，并把 `CUDA_VISIBLE_DEVICES` 设为已分配的设备。例如在独占 GPU 0 时可执行

```bash
out=$(mktemp -d outputs/recovery/spec-repeat.XXXXXXXX)
CUDA_VISIBLE_DEVICES=0 .train/bin/python -m recovery.speculative run --output "$out"
```

- `summary` 分组列出任务得分、截断率、首 token 延迟中位数、总耗时、草稿触发率和接受率。两组都逐个存储基础 token，六项压缩节省量均为零。前向次数减少单列。
- `paired` 给出投机组相对同配置贪心组的逐题序列完全一致率、正确率差值与配对区间。各任务加速比为贪心总耗时除以投机总耗时。每项先预热两条路径，随后按题交替先后顺序。耗时包含恢复快照、后缀预填、解码、停止检查与反分词，排除加载、建快照、预热、判分和写盘。
- `recovery_quality` 与已完成的 R0、R2、E1、E2、E3 按同题同提示配对，仅比较质量。原评测的批量和注意力后端不同，不能用它的日志计算单请求加速比。综合分沿用三个主任务权重，GSM8K 单列。该对照不参与原有压缩验收，也不改写历史报告。
