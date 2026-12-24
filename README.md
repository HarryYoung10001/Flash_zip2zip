# Zip2Zip++ 动态词表与推理实验

Zip2Zip++ 在每个请求内建立词典。模型选中一个动态词时，一步可以输出 2–4 个基础 token。这里研究三个问题：哪些片段值得合并，压缩如何影响回答质量，以及省下的生成步数能否转化为更短的推理时间。

[研究路线](docs/recovery-next-steps.md) · [模型对照](docs/recovery-longrope.md) · [三模型评测与运行记录](docs/evaluation-plan.md#本次运行记录) · [耗时归因与加速实验](docs/latency-audit.md) · [解码优化与验收](docs/decode-optimizations.md) · [H100 计时](docs/h100-inference.md) · [历史实验](docs/zip2zip-improvements.md)

## 研究底模

**固定使用 `42/C/E3` 第 8,000 步**，即种子 42、原生 LongRoPE C、按已消费词类型门控的 LoRA。普通输入使用 8 维共享分支，动态词再启用 24 维专用分支。批量推理沿用 `q1` 建词、组合器裁空和 `dense` 动态输出头。

| 同协议静态主评测 | MATH-500 / 500 | HumanEval / 164 | MBPP / 500 | 综合分 |
|---|---:|---:|---:|---:|
| R0 原始 Phi-3.5 | 191 | 114 | 198 | 46.378 |
| R2 发布版 Zip2Zip++，推理用 C | 98 | 51 | 154 | 25.274 |
| **E3 研究底模** | **122** | **91** | **203** | **36.222** |

综合分按数学 50%、两项代码各 25% 计算，使用历史主评分。E3 的 8K–32K 检索仍有回归，暂不替换发布版。[检查点选择、完整对照和离线复核](docs/recovery-longrope.md)

## H100 推理结果

以下是已有单卡三轮复测的中位数。每项任务取冻结顺序前 64 题，共 192 题，BF16、SDPA、贪心解码，最多 32 个活跃请求。

| 调度 | 总耗时 | 请求/秒 | 相对静态加速 | 与静态文本一致 |
|---|---:|---:|---:|---:|
| 静态 | 105.63 s | 1.82 | 1.00× | 192/192 |
| **动态移除（新评测默认）** | **69.19 s** | **2.77** | **1.53×** | **168/192** |
| 动态移除并补位 | 49.09 s | 3.91 | 2.15× | 138/192 |

同调度重复运行可以复现。换调度会改变批量形状和部分 BF16 输出，质量对照需固定批次成员与顺序。[计时协议与复测命令](docs/training-free.md#带负载记录的复测)

[动态输出头实验](docs/system-optimization.md)中，裁剪可减少 92.46% 的动态矩阵计算行，但两个候选在 96 题快筛中的中位节省仅为 −0.011% 和 +0.241%。下一步优先检查[正常完成的回答中，哪些已安装动态词有机会减少生成步数](docs/recovery-next-steps.md)。

## 快速开始

推荐 Python 3.12。从仓库根目录运行。Git 仓库只包含代码、协议与研究记录，模型、题集及逐题输出需另行准备。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m speculative_decoding.tiered_dict_spec --self-test
python -m prefix_cache.eval_gsm64_three_way --self-test
```

首次克隆无数据时，两项自检都使用 CPU 小模型。已有 GSM8K 文件时，第二项还会读取本地分词器。前缀实验用 `PHI35_BASE_MODEL_DIR` 指定原始 Phi，能力恢复实验用 `PHI_MODEL_DIR`，两者都用 `ZIP2ZIP_MODEL_DIR` 指定发布版。

- **复现 E3**　按[环境与重建](docs/recovery.md#环境与重建)准备 `.train`，再看 [LongRoPE 实验](docs/recovery-longrope.md)。已有检查点可直接复核，无需训练。
- **复现发布版**　[模型下载与 GSM8K 四组实验](docs/性能研究.md#五复现发布版与-phi-的四组对照)包括 Apple M5 计时和 CPU 回放。原始 Phi 的词典投机解码单独比较。

## 代码与实验索引

| 目录 | 研究记录 |
|---|---|
| [tokenization](tokenization/) | [裁空与分词](docs/Zip2Zip分词策略优化总结.md) · [准入、预热与淘汰](docs/词表策略探索.md) |
| [quality](quality/) | [发布版能力损失](docs/quality-research-priorities.md) · [论文 GSM8K 复核](docs/quality-paper-gsm.md) · [组合器实验](docs/quality-results.md) · [续题原因](docs/quality-continuation.md) · [停止与代码修复](docs/quality-transfer.md) |
| [recovery](recovery/) | [首轮训练与诊断](docs/recovery-run.md) · [E4–E8 消融](docs/recovery-validation.md) · [原生 LongRoPE](docs/recovery-longrope.md) · [评分与压缩口径](docs/training-free.md) |
| [prefix_cache](prefix_cache/) | [前缀 KV、词典与组合器联合快照](docs/共享前缀KV与分层词典方案.md) |
| [speculative_decoding](speculative_decoding/) | [原始 Phi 的分层词典草稿](docs/分层词典无损投机解码.md) |
| [runtime](runtime/) | [模型加载与请求状态检查](runtime/check_request_state.py) |
