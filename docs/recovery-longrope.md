# 原生 LongRoPE 对照实验

## 当前研究底模

**固定使用种子 42、LongRoPE C、E3 第 8,000 步。** 该版本有主任务、关闭压缩、辅助回归、分长度检索和开发集记录，也有[独立监控的 H100 计时](h100-inference.md)。它是预设 E10 候选中的主分最高者。作为研究基准使用，尚未通过长文回归验收。

| 项目 | 值 |
|---|---|
| 本地检查点 | `outputs/recovery/longrope/42/C/train/E3/step-08000/` |
| `weights.pt` SHA-256 | `705788a773a1f55751c204c0f87701749558a90f5442dd3143dbcde9512f7ab2` |
| 加载 | [resolve](../recovery/longrope/matrix.py) 选择 `42/C` 下的 `E3`，[load_candidate](../recovery/model.py) 按 `verified.json` 校验权重 |
| 推理 | BF16、SDPA、贪心，4,096 动态槽，最大跨度 4，门控布局为共享 8 维和动态词专用 24 维 |
| 输入与输出 | `data/recovery/eval/cases.jsonl`，`outputs/recovery/longrope/42/C/eval/E3/` |

请使用完整路径区分同名实验。`outputs/recovery/train/E3/` 是早期无缩放训练，`validation` 下的 `E3-C` 是早期权重切换推理位置配置。两者与这里从训练开始就使用 C 的权重不同。[环境和本地依赖](recovery.md#环境与重建)需单独准备。已有检查点时无需启动训练队列。

## 短任务与长文的取舍

下表基于 `outputs/recovery/longrope/report.json` 的 `42/C` 主评测。题目、顺序和批次固定，1,164 题，使用历史主评分 `correct`。综合分为 MATH-500 正确率 × 50% 加两项代码正确率各 × 25%。[数学复核列](training-free.md#二在相同输出上修正评分)单列，不混入排名。

| 模型 | MATH-500 / 500 | HumanEval / 164 | MBPP / 500 | 综合分 |
|---|---:|---:|---:|---:|
| R0 原始 Phi | 191 | 114 | 198 | 46.378 |
| R2 发布版，按 C 推理 | 98 | 51 | 154 | 25.274 |
| E9-CC 原始语料复训 | 130 | 53 | 149 | 28.529 |
| E1 数据修复 | 114 | 87 | 213 | 35.312 |
| E2 压缩感知选题 | 116 | 85 | 196 | 34.357 |
| **E3 门控，8,000 步** | **122** | **91** | **203** | **36.222** |
| E3 中间对照，7,000 步 | 119 | 92 | 209 | 36.374 |

中间对照仅有主任务和开发集记录。其相对第 8,000 步的分差为 +0.152 分，按任务分层、10,000 次逐题配对重采样的 95% 区间为 [−1.848, +2.155]，没有显示稳定优势。该区间只覆盖题目抽样波动。下面的 CPU 命令可从本地记录复核 `paired.score`。

```bash
root=outputs/recovery/longrope/42/C/eval
CUDA_VISIBLE_DEVICES='' .train/bin/python -m recovery.validation.efficiency \
    "$root/E3-7000/main" "$root/E3/main" --json
```

[长文检索](training-free.md#四长文检索验收)每档单针和四键各 100 题，指标要求回答中的数字集合只含目标数字。

| 唯一正确数字率 | 4K | 8K | 16K | 32K |
|---|---:|---:|---:|---:|
| E3 研究底模 | 96.5% | 48.0% | 31.5% | 19.5% |
| E9-BC 强对照 | 89.5% | 92.5% | 90.0% | 83.5% |

E3 在 4K 表现好，后三档都落后强对照超过 2 个百分点。短任务选型与长文验收分开。后续优先做[动态词表回放和长文诊断](recovery-next-steps.md)。

## 历史队列与重建

[最新评测说明](training-free.md) 给出新旧批次协议、离线重评和逐长度双对照验收。仅查看已完成的检索结果可运行 `.train/bin/python -m recovery.longrope.report`。

**追加种子已暂停。** 种子 43 的 E9-B 停在已验证的第 500 步，未启动 43/C 或 44。下方 `run` 会按当前标准重新筛选整条队列，无法保证续跑旧入选项。

种子 43 的恢复点在 `outputs/recovery/longrope/43/B/train/E9/step-00500/`。2026-12-22 在发布 `verified.json` 后主动停止，`run.exit` 为 143，训练日志止于第 500 步更新。恢复入口按落盘的 `verified.json` 选取检查点。已用 CPU 执行 `recovery.train.reload`，验证输入、代码、权重、304 组 AdamW 状态和计数，下一步为 501。原命令、文件摘要和复核结果保存在 `outputs/recovery/improve-42/{paused-43,restore-check}.json`，没有执行下一步更新。

从仓库根目录执行。新数据、日志、恢复点、预测和报告保存在 `outputs/recovery/longrope/`。默认推理模型保持不变。

```bash
.train/bin/python -m recovery.longrope prepare
.train/bin/python -m recovery.longrope pilot
.train/bin/python -m recovery.longrope run --gpus 0,1,2,3,4,5,6,7 --max-train-gpus 8 --max-eval-gpus 8 --seed 42
.train/bin/python -m recovery.longrope status
.train/bin/python -m recovery.longrope report
```

评测默认允许 8 路并行，每张卡同时最多一个本队列任务，优先选择空闲显存多的设备。开发集、辅助回归和长文检索至少需要 28,000 MiB 空闲显存，其他评测预留 37,000 MiB。

原 tmux 会话 `z2z-longrope` 已退出，主日志保存在 `run.log`。被重新调度的训练从最后一个 verified.json 恢复，评测按逐题记录续跑。默认训练上限 4 张卡时串行训练两组。指定 6 张卡时前两张给 B，后四张给 C。指定 8 张卡时前四张给 B，后四张给 C。每步两组共用相同的 16 个窗口，梯度浮点归约顺序随卡数不同。E9 完整对照结束后才进入 E10。

E9 从原始七个 train 文件按种子 42 打乱，采用 32 个本地分片交错读取。数学保留原文，UltraChat 使用 Phi 模板及助手掩码，普通文档末尾 EOS 参与损失。E9-B 是本地复训基线。B 和 C 分别表示无缩放和原生 LongRoPE。E9 的双字母依次表示训练和推理。目录按种子和训练配置分开，E10-1 至 E10-3 在目录中沿用 E1 至 E3，分支沿用 validation 中的编号。

E4-3、E4-1 分别使用全跨度与随机难度权重，E5-4、E5-5 分别使用硬门控与软门控，E6-1、E6-2 分别使用验证步骤与随机步骤，E8-2 使用旋转前 K/V 蒸馏。E7 在开发集重新选择惩罚强度。历史来源见 history.json，跨版本交互仅作探索。报告中的长文数据仅代表本地双任务检索。report.json 包含各任务计数、分长度结果与配对区间。selection.json 冻结后才启用新留出集及追加种子。

## E11 设计

保留通过回归检查的最优原生主线及其优化器进度。三个后续实验各训练 1,000 步，每步保持 32,768 个模型位置和 2 道数学、2 道代码任务。E11-0 继续原短配方。E11-1、E11-2 分别将 2、4 个混合短窗口替换为 1、2 个 4,096 单元长窗口，覆盖 12.5%、25% 的位置。选取清洗语料中连续自然文档，展开长度 4,608–8,192，检查 4,096 之后存在有效监督。长短微批分开，按模型位置加权，记录展开长度、有效监督、长分支覆盖与成本。

仅在 8K–32K 唯一正确数字率平均提升至少 2 个百分点、短任务综合分下降至多 1 分且数学、代码和六项压缩均通过回归时考虑 16K。扩展前加入官方 RULER 多键、多查询、变量追踪与问答。当前队列不会启动 E11。
