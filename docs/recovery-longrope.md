# 原生 LongRoPE 对照实验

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
