# Zip2Zip++ 论文 GSM8K 复核

**在 Phi-3.5-mini 的官方 1,319 道测试题上，公开 Zip2Zip++ 推理权重答对 891 题，作者答对 894 题。** 两组综合提取正确率相差 0.23 个百分点，逐题对错有 125 处差异。这里只复核 GSM8K，没有复跑论文训练过程和其他基准。

## 与原文逐项比较

| 指标 | 论文 v1 | 本地 |
|---|---:|---:|
| Zip2Zip++ 综合提取正确率 | 67.78% | 67.55% |
| Zip2Zip++ 严格匹配 | 21.5% | 21.08% |
| Zip2Zip++ 生成压缩比，基础 token 数 / 输出单元数 | 1.25 | 1.253 |
| 原始 Phi-3.5-mini-instruct，末数提取 | 约 78% | 77.41% |
| 同训练预算的未压缩微调对照 | 74.68% | 未运行 |

[论文表 6](https://arxiv.org/pdf/2610.13605v1#page=19) 列出综合提取和严格匹配，[表 8](https://arxiv.org/pdf/2610.13605v1#page=20) 单列原始 Phi 与同预算微调对照。关闭压缩的适配主干 R1 也不等于该微调对照。

本地原始 Phi 在表 8 的末数提取规则下答对 1,021 题。若两组都使用综合提取，原始 Phi 答对 1,023 题，Zip2Zip++ 答对 891 题。相同题面下，Zip2Zip++ 多对 95 题、少对 227 题，差值 −10.01 个百分点，按题配对的 95% 区间为 [−12.59, −7.43]。差距包含主干适配和压缩等因素，不能单独归因于压缩。

作者的 [4B 逐题记录](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/results/paired_significance/4B_gsm8k.csv) 包含题目哈希和两种压缩模型的二值对错。校验文件及全部题目 SHA-256 后，1,194 题的判分相同，61 题只有本地答对，64 题只有作者答对。这个文件没有答案文本或逐题示例，无法比较生成文本是否相同。

## 之前的零示例结果如何理解

[首轮实验](quality-results.md) 在同一套官方测试题上使用零示例、显式要求展示过程、最多 512 个展开后的基础 ID。原版 R2 的主分是 61/1,319。把这些旧输出换成论文的正则和精确匹配重新计分是 51/1,319。只改评分无法解释两组结果的差距。

旧输出有 1,200 题包含 `Given the function`，本次两示例输出有 9 题。这个字符串只用于追踪一种常见续写模式，不能覆盖所有续写错误。旧实验和本次同时改变了示例、问题措辞、预算和评分，无法单独归因。两示例是两轮已完成的训练集问答，每条输入仍然只有一道待答测试题。

[论文附录 C.2](https://arxiv.org/pdf/2610.13605v1#page=19) 提到的 275 例续写发生在 **14B 未压缩微调对照**。作者[训练文档](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/docs/finetuning.md#L162-L170) 另有旧版本文档结束符丢失监督的记录。当前模型元数据中的数据目录名为 `phi-1B-sft-8shards-eosfix`，对应作者记录的[已修正数据](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/docs/finetuning.md#L911-L915)。不能由旧版缺陷断定本次零示例异常的成因。

## 复核设置与限制

- 按[附录 C.1](https://arxiv.org/pdf/2610.13605v1#page=18)、[官方预设](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/scripts/eval_presets.yaml#L51-L62) 和 [lm-eval 0.4.12 任务定义](https://github.com/EleutherAI/lm-evaluation-harness/blob/v0.4.12/lm_eval/tasks/gsm8k/gsm8k.yaml) 重建多轮聊天。用随机种子 1234 按测试集原顺序为每题抽两条训练样例，再分批分卡。测试题 0 抽到训练集索引 6374、3610，题 1 抽到 957、61，均从零开始。
- 每题独立词典，贪心解码，最多 256 个模型输出单元，动态词无论展开多长均计一次。保留原生 EOS。没有增加数学答案停止、插值或代码修复。按[作者定义](https://github.com/epfl-dlab/zip2zip-plus-plus/blob/e4125ad10b51419104cf648998aec0640f520560/docs/reproducibility/paired_significance.md) 优先提取首个有效 `####` 数字，缺失时取末数。仅取末数时本地 Zip2Zip++ 答对 890 题，作者为 893 题。
- 使用 HF 导出和仓库中的 BF16、SDPA 批量推理，设备为 H100，批大小 32。作者默认逐题运行。任务自带的三个文本停止串在本地评分前裁剪。原始 Phi 有 946 条轨迹触发文本裁剪，实际生成长度不能直接用来与作者比较。Zip2Zip++ 没有触发文本停止串，59 题触及上限。压缩比按全体生成总数计算，排除结束符，223,323 个基础 token 对应 178,208 个输出单元。公开记录仅供判分后的核对，推理阶段没有读取作者的逐题结果。

## 本地复跑

环境与模型目录沿用[首轮说明](quality-experiments.md)。在仓库根目录下执行，首次核对会按 SHA-256 验证作者发布的 CSV。默认结果保存至 `outputs/paper/b32/`，含 `summary.json`、`decisions.json`、两组原始轨迹和设备记录。

```bash
.venv/bin/python -m quality.paper_gsm all
.venv/bin/python -m quality.paper_gsm report --previous outputs/quality/history/R2
```

第二条命令复用已经生成的记录并复核旧题。没有首轮零示例结果时去掉 `--previous` 及路径即可。需要使用单题批次时运行 `.venv/bin/python -m quality.paper_gsm all --batch 1`，结果将写入单独目录。
