# 单任务数据构建与去重

本轮保留 **32,991 个数学候选和 33,000 个代码候选**。两个领域各留 128 题作开发集。[筛选器](recovery-selection.md)在剩余候选中为每组各取 16,000 题。原始混合语料单独处理。模型只接收 `prompt + answer`，其他字段供复核来源和划分使用。

## 从仓库根目录重建

使用独立的 Python 3.12 训练环境和本地 Phi 分词器。数据下载、WASI 验证和去重都不需要 GPU。先准备[评测](recovery-eval.md)输入，以固定保留题和提示中的示例。

```bash
export CUDA_VISIBLE_DEVICES='' TMPDIR=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.train/bin/python -m recovery.evaluate prepare
.train/bin/python -m recovery.corpus_mix --download
.train/bin/python -m recovery.corpus_verify math --workers 8 --count 44000
.train/bin/python -m recovery.corpus_verify code --workers 28 --count 60000
.train/bin/python -m recovery.corpus --workers 12
.train/bin/python -m recovery.corpus_demos candidates
.train/bin/python -m recovery.corpus_demos mix --workers 16
.train/bin/python -m pytest -q recovery/test_corpus.py
unset CUDA_VISIBLE_DEVICES
```

- 下载清单固定在 [corpus.lock.json](../recovery/corpus.lock.json) 和 [Numina 恢复工具](../quality/continuation_corpus.py)。首次验证会按 SHA-256 核对原始分片。数学、代码和原始混合语料三条准备命令可以并行执行。验证器每 2,048 条保存一个结果分片，再执行相同命令可续跑。进程数取决于主机资源。
- 默认工作目录为 `data/recovery/`。原始素材、验证记录、题面、答案和结果都受 Git 忽略。每个领域的数据审计记录在 `{math,code,mix}-audit.json`。恢复点清单 `{math,code}-verified.json` 记录版本、数据源和每个分片的摘要。复跑时若机器负载导致超时，或样本本身具有随机性，应核对[候选摘要](../recovery/corpus.sha256)，可从仓库根目录执行 `sha256sum -c recovery/corpus.sha256`。
- [第一轮去重](../recovery/corpus.py)固定按评测、数学、代码、原始语料的优先级处理。若只准备外部任务，可先用 `--through code`。中间产物 `math.jsonl` 和 `code.jsonl` 各含 33,000 行，保持 ID 和行序，便于复用难度评分分片。
- [第二轮](../recovery/corpus_demos.py)另行检查提示中的训练示例。正式选择必须读取 `demo-exclude.json`。原始语料的训练入口为 `mix-final.jsonl`，对应统计与摘要见 `mix-final-audit.json`。可在第一轮写出 `mix.partial` 后另跑 `recovery.corpus_demos mix --follow`，最终行数及 SHA-256 与已完成的输入吻合后才发布终稿。

## 参考解如何验证

**数学。** [OpenMathInstruct-2](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2/tree/469216e3f46f4dacf476b382e192485ea51a143e) 使用 `train_1M` 分片，先遍历原始 MATH 训练题，再遍历 `augmented_math`。要求回答长度至少 100 个字符，能取出末尾的完整 `\boxed{…}`。Math-Verify 0.9.0 解析数据集给出的答案和解答末框，禁用字符串回退，须通过符号等价检查。此检查只覆盖终值，无法证明每个推导步骤正确。[上游说明](https://huggingface.co/datasets/nvidia/OpenMathInstruct-2)指出增强题的参考答案来自多数投票，可能有误。样本保留 `gold_source` 和 `expected`，用于区分原始标准答案与增强题。

- 47,104 条中 45,564 条通过检查。首轮去重后 6,945 题有 MATH 原始答案，26,055 题使用增强答案。
- 追加示例审计剔除四条 Minerva 演示题及五条回答中出现相同数字模板的题。后五题的推导都提到求某个幂的个位数，与 MATH-500 中一道题的措辞相同，具体操作数不同。它们仍保留在原始候选文件，正式选择、开发集和统计均跳过。问题来源和本次剔除可以按 `omi/<train_1M 中从零开始的行号>` 核对。

**代码。** [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1/tree/97d81f0695ddd7c5c02bfe16436db9a17a4a21e5) 使用 `train` 中的 Instruct 和 Complete 两类。[上游数据卡](https://huggingface.co/datasets/KodCode/KodCode-V1)记录了 CC BY-NC 4.0 许可及 `benchmark_similarity` 的含义。只保留无过滤标记且该相似度低于 0.8 的题。按原分片交错读取，避免连续只取一种任务。

- [验证器](../recovery/corpus_verify.py)只接收单个公开函数和可直接调用的测试。每题至少两个无参数、无装饰器的测试函数，每个都需包含断言且调用目标函数。去除连接参考实现的导入和未使用的 pytest 导入，显式调用全部测试。跳过项、依赖夹具或额外测试框架的题直接淘汰。
- 每条实现和测试都放入[项目已有的 WASI Python 沙箱](../quality/scoring.py)，独立实例、无宿主文件挂载，内存上限 128 MiB，燃料 15 亿，时限 3 秒。断言失败、异常、超时和过大输出均淘汰。通过这些合成测试仍可能漏掉边界条件。
- Instruct 提供自然语言任务和函数签名，答案为完整代码围栏。部分上游题面本身含用例。Complete 只将已验证实现的导入、函数头及文档字符串放进助手预填区域，监督缩进后的实现及围栏收尾。不会把上游独立测试字段拼进提示。每条记录保留测试程序的 SHA-256。
- 在 137,216 条记录中，60,209 条通过验证。首轮去重按顺序取足 33,000 个独立任务时已排除 13,061 个规范化 AST 重复项。最终有 24,839 个 Instruct 和 8,161 个 Complete。重新拼接了全部 33,000 份代码，均与沙箱输入一致。按原始分片重新提取的 197,826 个测试函数对应的脚本摘要全都吻合。

两类外部任务均使用 Phi 用户和助手标记，每个回答以 `<|end|>` 结束。逐条用实际分词器验证完整上下文的开头与单独预填的基础 ID 完全相等，最后一个 ID 为 32007，完整长度至多 2,048 个基础 ID。

## 保留题和混合语料

- [评测输入](../recovery/eval_data.py)从已固定哈希的本地划分及评测源导出 `eval/exclude.jsonl`。首轮共 4,878 条，含 MATH-500 全集、HumanEval 全 164 题、MBPP 测试 500 题及开发 90 题、GSM8K 官方测试 1,319 题及本地 512 道留出和 90 道开发题、IFEval 541 条、RULER 100 条、WikiText 62 篇及 Pile 1,000 篇。
- 第二轮从实际评测记录的 `examples` 还原全部 2,213 道不同的 GSM8K 训练示例，另用固定版本的 Minerva 工具读出四道 MATH 演示题。MBPP 在此协议下为零示例。两轮共同覆盖主评测和本地辅助协议。训练开发集在上述过滤完成后划分。
- 对题面做大小写和数字模板规范化，再用词三元组 Jaccard 相似度 ≥ 0.80 排除近重复。倒排前缀只用于提取候选，最后以实际交集大小核对阈值。对至少六个规范化词元的保留题还做整段包含搜索。Python 顶层函数会去掉文档字符串和类型标注，规范化变量及函数名后比较 AST。相同的 KodCode 题号主干仅选一种任务。无法解析的混合代码仍做文本检查。词法和 AST 规则无法排除全部语义改写、同类问题或预训练暴露。
- [混合语料恢复](../recovery/corpus_mix.py)扫描了 432,630 个原始文档。148,008 个数学文档中 146,609 个能按 Numina 原始问答唯一还原，1,399 个无法完整恢复的文档淘汰。409,076 个还原任务中另去掉 223 个带控制串的任务，余下 408,853 个独立问答。每道题单独添加 Phi 对话边界。UltraChat 保留原有模板，逐轮检查用户消息，任一轮命中即去掉整份对话。FineWeb 和 Stack 保留文档形式。
- 第一轮混合数据由 693,475 条候选保留 630,420 条。第二轮去掉 913 条含保留题模板的题面、99 条近重复和 16 条答案文字命中的样本。终稿 629,392 条 ID 均唯一，其中 Numina 350,099 条、UltraChat 107,042 条、FineWeb-Edu 80,549 条、FineWeb-2 65,063 条、Stack 26,639 条。实际进入训练的窗口数和监督量由后续切窗及训练日志给出。
