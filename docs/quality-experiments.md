# Zip2Zip++ 数学与代码质量实验

[本轮结果与限制](quality-results.md)

## 研究问题

压缩时怎样在保持计算位置节省量的同时改善回答？用同一份 Phi-3.5-mini Zip2Zip++ 导出权重出发，分别检验按基础 token 对齐输出分布、监督动态词内部续写、在解码时选择性拆分三个办法。固定随机种子 42。实验不测延迟或吞吐。

主要对照是 R2，另外以 R3 分离增加数据与训练步数的影响。原始 Phi 和绕过压缩的主干分别衡量原模型能力、适配后主干能力。R1 缺少独立的无压缩微调过程，不能替代论文中的同预算对照。

## 复跑

在仓库根目录操作。当前环境用 Python 3.12、PyTorch 2.5.1+cu124、Transformers 4.57.1 和 H100。复用主项目的 Python 环境，额外依赖由 `quality` 可选依赖组提供。若是新环境，先按主项目说明安装适配设备的 PyTorch 和模型。

```bash
.venv/bin/python -m pip install -e '.[quality]'
.venv/bin/python -m quality prepare
CUDA_VISIBLE_DEVICES='' .venv/bin/python -m pytest -q quality
.venv/bin/python -m quality all
.venv/bin/python -m quality status
```

`ZIP2ZIP_MODEL_DIR` 指向 [Zip2Zip++](https://huggingface.co/epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct/tree/6531c3c9490e4510c6fc9101d806e4ffa945f5bb) 的 HF 导出，默认使用仓库模型目录。`PHI_MODEL_DIR` 指向[原始 Phi](https://huggingface.co/microsoft/Phi-3.5-mini-instruct/tree/2fe192450127e6a83f7441aef6e3ca586c338b77)，默认使用相邻 flash_zip 项目的同版本权重。只读模型，训练只保存组合器。数据源、WASI Python 以及官方评分代码按 SHA-256 固定。资源齐备后可以用 `prepare --offline` 重建。初次运行需要能访问 GitHub、Hugging Face 等公开下载源，或者提前按清单放好资源。

| 命令 | 结束条件 |
|---|---|
| `python -m quality prepare` | 重建五个划分，运行代码参考解检查 |
| `python -m quality initial` | 校验梯度和重载，完成教师缓存、R0–R3 与 A1、A2、B1 的训练或开发集评测 |
| `python -m quality train` | 再完成 A3、B2 以及逐轮开发集评测 |
| `python -m quality select` | 再完成门控比较、冻结选择、诊断分布和错误位置 |
| `python -m quality final` | 使用已冻结的选择完成正式、回归和历史评测 |
| `python -m quality all` | 顺序执行完整流程，直接重跑可恢复 |
| `python -m quality status` | 只读查看训练步数、已生成及已评分题数 |

多卡按独立任务分配，不做跨卡梯度同步。默认在可见卡中按剩余显存选择设备，尊重数字形式的 `CUDA_VISIBLE_DEVICES`，可另设 `--gpus 1,3,5`。每个调度器在一张卡上同时运行至多一个任务。若已预生成某个对照组的全部回答，锁定选择后可直接用 CPU 评分。共享卡的剩余显存会变化，没有空闲显存时等待，显存不足时换卡重试，训练重试启用梯度检查点。训练在完整 epoch 后保存可恢复状态。生成和评分分别记录在每个分片独立追加的 JSONL 文件中。只读取换行结束的完整记录，中断后开启新文件，兼容早期每题一个 JSON 的格式。生成时固定批次成员，恢复后不重跑已完成的批次。单题未写完时会重算所在批次，保留已经成功的记录。一个输出目录只能有一个调度器。更换数据、权重、精度或批大小时使用新的 `--output`。

## 样本和判分

[锁定清单](../quality/splits.lock.json) 给出每个文件的计数和哈希。详细 ID、冲突样本和公共资源版本保存在本地 `data/quality/splits/manifest.json`。

| 划分 | 数学 | 代码 | 其他 |
|---|---:|---:|---|
| train | GSM8K train 256 | MBPP 256 | 每组相同输入及次序 |
| dev | GSM8K train 90 | MBPP 90 | 选教师、轮次和策略 |
| test | GSM8K train 留出 512 | MBPP 500、HumanEval 148 | 仅确认锁定方案 |
| regression | — | — | IFEval 100、RULER 单针检索 4 档各 25 |
| history | GSM8K 原 test 1,319 | HumanEval 前 16 | 补充历史对照和 164 题全量结果 |

排除先前用于设计诊断的 GSM8K train 0–63 和 MBPP 601–664。按规范化题面、数字模板、完整程序的变量重命名 AST 及词组三元组相似度过滤候选，优先保留官方测试题。MBPP 511–600 中 6 题被过滤，按固定顺序从 665–974 补齐后再抽训练数据。测试集保留原有题目，其中 5 道 MBPP 与早期诊断的题目相似。未排除通用算法重合或原始模型预训练暴露。历史 GSM8K 测试曾被本仓库用于词典预热实验。

- 同一模板、零示例、BF16、greedy、冷启动、每题独立在线词典。答案最多 512 个展开基础 ID。最后一个动态词跨界时截到 512 评分，实际生成量和溢出另记。EOS 采用导出模型的 32007、32001、32000。开发集默认每批 16 题，正式及历史每批 32 题，IFEval 最多 8，RULER 最多 2。训练及诊断用 eager，自由生成用 SDPA。BF16 不同批形状可能造成生成分叉。
- 数学取第一个 `####` 标记后的数，缺失时取全文最后一个数。另报仓库严格匹配、末行格式符合率和截断率。首个显式数字标记诊断还识别 boxed、fbox 和转义美元符号，读取标记后的首个数字前缀，不计算表达式，只用于判断是否输出正确数后继续答题。该诊断不会改变主分数或选型。
- MBPP 提供函数签名，隐藏测试。执行原始 test_setup_code 和 test_list。HumanEval 使用题目提供的函数前缀和 check 函数。每题在全新离线 WASI 实例里执行，128 MiB 内存、输出上限 64 KiB，宿主机有可写的 /dev/shm 时将短期标准输入放在其中。默认 15 亿 fuel 和 3 秒。预检发现三个暴力参考解超限，HumanEval 75、147 统一放宽至 150 亿和 15 秒，MBPP 123 用 2 万亿和 240 秒，所有组相同。候选语法错误、失败和超时计零，环境故障中止评分。不会回退到宿主 Python 执行。
- [IFEval](https://github.com/google-research/google-research/tree/49a903f099d140bc4793760b115ded6cc2845e2b/instruction_following_eval) 用官方 strict 整题分数。[RULER](https://github.com/NVIDIA/RULER/blob/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts/data/synthetic/niah.py) 只测 niah_single_1。生成器预留 128 个位置，评测仍统一使用最多 512 个展开 ID。各档同种子导致跨长度答案重复，分档报告。沿用本地导出的原生 RoPE 配置，Zip2Zip++ 的 rope_scaling 为 null。本实验不同于论文带 LongRoPE 的完整长程评测。

## 实验组和验收

所有学生组使用原版 q1、trim、长度上限 4、容量 4096、原数字保护、独立组合器和片段末端位置。按实际解码历史逐步恢复活跃槽。固定参考答案时优先发出当前可达的最长动态词。每个预测位置单独屏蔽未来槽，损失只覆盖回答和终止符。

| 组 | 方法 |
|---|---|
| R0 / R1 / R2 | 原始 Phi / 适配主干关闭压缩 / 未修改 Zip2Zip++ |
| R3 | 只做动态词表交叉熵 CE |
| A1 / A2 | CE + 0.5 KL，教师分别为 R0 和 R1 |
| A3 | 采用较好教师，另加 0.1 倍第 4、16、32 层平均余弦距离 |
| B1 | CE + 0.2 倍动态词内部辅助 CE |
| B2 | 开发集最佳 A 的完整目标再加 0.2 倍内部辅助 CE |
| C0 / C1 / C2 | 固定选中主模型 / 等期望拆分率随机拆分 / 按预测收益拆分 |

在相同展开前缀末端，把学生的合法候选概率按首基础 ID 聚合，计算 KL(教师 ‖ 学生)，温度 1。A3 额外获取浅层、中层和归一化后末层的隐藏状态。B 系列为第 2、3、4 位各加独立秩 128 残差投影，共用冻结输出矩阵，只对存在的后续位置求平均。导出时移除辅助头。

主干和基础词表冻结，更新两套组合器共 453,070,848 个参数，B 组另训辅助头。每组从同一初始权重独立训练。各项损失先对每个样本的有效位置取平均，再对样本等权平均。B 组内部辅助损失直接更新输入组合器和辅助头，输出组合器由 CE 与可选的 KL 训练。BF16 前向，FP32 主参数、损失和优化器状态。AdamW、学习率 1e-5、权重衰减 0.01、梯度裁剪 1、前 10% 预热再余弦衰减。每条上限 1024 基础 ID，微批 1，累积 8，3 轮共 192 步。每轮用开发集自由生成评估。

门控只使用可见前缀、概率、跨度、重复历史和边界特征。训练标签是拆开后第二个 ID 匹配的净变化，首 ID 错误时记零。标准化岭回归的惩罚系数为 10，截距不惩罚。训练集给出目标拆分率 5% 和 10% 的两个正阈值，去重后比较。C1 用 C2 在开发集的实际拆分比例作为独立随机概率，并报告真实拆分数。C2 需超过 C0 和 C1 才能采用。

开发集综合分取数学和 MBPP 平均。正式分为 50% 数学、25% MBPP 和 25% HumanEval。先筛压缩约束，再选综合分，平分时优先输出节省量较大的模型。若均未达标，保留最高分负对照。逐领域统计 `S = 1 - 总模型单元数 / 总基础 ID 数`，数学与代码的输入、固定参考、自由生成三项分别要求 `S ≥ 0.9 × S_R2`。参考路径不计结束符。自然生成包含真实发出的结束符。

综合分相对 R2 至少提高 2 个百分点，且超过 R3，才算初步有效。按任务分层、按题配对自助抽样 10,000 次，95% 区间下界高于零时另判统计支持。若提高至少 5 个百分点且数学、代码均改善则记录为显著的实际提升。IFEval 或 RULER 任一下降超过 2 个百分点均标明泛化风险。种子只固定一次，置信区间不能代表重新训练的波动。

## 产物和调用

所有原始输出位于 `outputs/quality/`，原模型不覆盖。各训练组的 epoch 子目录保存 HF 格式 `zip2zip_encoders.safetensors`。教师缓存为按前缀对齐的全词表 BF16 logits 和三层状态。诊断 JSON 包含 KL、首选一致率、词内偏移与长度，以及运算符邻域、标识符和缩进分桶。

`selection.json` 固定所选组、轮次、门控和普通 CE 对照。正式评测完成后查看同目录的 `README.md`、`final.json` 以及各划分的 `summary.json`、`pareto.svg`、逐题记录和 `changes.jsonl`。终端按如下方式独立调用原版与锁定方案。

```bash
.venv/bin/python -m quality.predict --policy R2 "What is 3 times 7?"
.venv/bin/python -m quality.predict --policy candidate "What is 3 times 7?"
```

`candidate` 代表开发集选出的待检验模型。正式分数和回归检查决定能否采用。不会自动替换现有推理入口。

## 单独复查

下列检查在选型外执行。第一条和第二条只读正式模型，不会改变主实验。两条命令都使用 GSM8K train 的第 0、1 条问答作为对话示例，再评测相同的 90 条开发题。批大小固定为 16，回答仍限 512 个基础 ID。除了准确率和截断率，也应比较输入位置和输出位置的总和。第三条在正式流程结束后检查锁定文件、原始逐题记录与汇总数字，复核节省的绝对位置数及代码语法错误，并排除与早期诊断相似的 5 道 MBPP 重算差值，写到 `outputs/quality/audit.json`。

```bash
.venv/bin/python -m quality.prompt_control --policy R2
.venv/bin/python -m quality.prompt_control --policy candidate
.venv/bin/python -m quality.audit
```

可以在单卡上给自己的英文数学应用题套用同一模板。此命令需要 `prepare` 已下载的 GSM8K 训练示例。

```bash
.venv/bin/python -m quality.predict --policy R2 --math-two-shot 'There are 4 boxes with 12 pencils each. Alice gives away 5 pencils. How many pencils are left?'
```

单条前缀对齐采用 FP32 小模型检验，包含完整分布、未来槽遮罩和梯度。实卡检查覆盖 16 条开发集样本。BF16 的整段与分步计算、不同批形状和不同注意力实现可能产生舍入差异。恢复运行时保持同一划分内各批成员不变，分片数量只决定每个进程分到哪些批。两组数学对话的统一示例前缀不改变这些开发题的批次成员。
