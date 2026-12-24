# Phi 与 Zip2Zip 的解码优化

2026-12-24，H100，BF16，SDPA，PyTorch 2.5.1+cu124，Transformers 4.57.1，Triton 3.1.0。沿用[三模型评测的权重与题集](evaluation-plan.md#本次运行记录)和 LongRoPE C。E3 是种子 42、第 8,000 步的门控 LoRA。以下结果来自固定轨迹、固定文本及小样本自由生成，完整自由生成结果由脚本独立输出。

**目前优先试用分段 CUDA Graph。** 它对三个模型都有效。比较模型时应给两边相同的开图条件。E3 的跨层门控复用可单独开关。融合和跳算在 BF16 下已观察到选词变化，保留为实验配置。默认推理路径、模型权重、训练、调度、停止和评分全部沿用原设置。

## 三项改动

1. [分段 CUDA Graph](../recovery/decode_runtime.py) 在预热时记录每层两段固定形状的 GPU 运算。第一段运行归一化、QKV 投影和 RoPE，第二段运行输出投影、残差和 MLP。正式解码每层回放两次，32 层共 64 次。预填、可变长 KV 更新、SDPA、词典、动态输出头和停止判断沿用原路径。每个真实批宽各自捕图，每步更新输入和门控缓冲区。计时中遇到未预热宽度会报错。
2. [门控复用与融合](../recovery/lora_kernels.py) 只处理 E3 的单步解码。同一步中，每行刚读入的单元类型对 32 层都相同。复用版只把这个标志展开成一次 32 维掩码，所有层仍各自执行独立权重的投影。融合版用两个 Triton 内核完成 A 投影和门控、B 投影和加回冻结主干的结果。Q/K/V、gate/up 各组保留独立的秩和权重。
3. 跳算版让普通行只执行前 8 维。A 的另 24 维在读输入和权重前返回，B 直接选用 8 维归约。动态行仍执行完整 32 维。混合批次使用固定网格，GPU 逐行判断，无需把行数读回主机。[内核测试](../recovery/test_lora_kernels.py)检查执行分支、未用权重填 NaN、混合行及原地址切换门控。

[入口参数与轮换顺序](../recovery/decode_options.py) 中编号末位 0 表示关图，1 表示开图。开图使用 `--decode-graph segmented`。原生关图对照使用 `--measure-decode` 获取相同预热和计数。未传优化参数时原入口保持原有行为。

|配置|模型|--lora-impl|比较目的|
|---|---|---|---|
|A0 / A1|R0，Phi-3.5|native|Phi 自身开图的收益|
|B0 / B1|R2，Zip2Zip++|native|发布版自身开图的收益|
|C0 / C1|E3|native|门控版自身开图的收益|
|D0 / D1|E3|reuse|相对 C 单独复用门控|
|E0 / E1|E3|fused32|相对 D 融合，普通行仍算 32 维|
|F0 / F1|E3|skip24|相对 E 普通行少算 24 维|

## 受控实测

[固定轨迹](../recovery/check_decode.py)使用旧评测的 E3 逐步输入，保留选词和回读，排除预填。遇到分叉后继续喂入原轨迹。每个样本回放 48 步，表内为三轮中位毫秒/步。每个批次以整批前进一步计时。完整 logits 在首轮独立回放中复制并比较，避免干扰计时。

|任务|C0|C1|D0|D1|E0|E1|F0|F1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|GSM8K 单请求|20.719|10.375|17.633|10.691|20.462|9.542|20.376|9.610|
|MBPP 批宽 32|25.666|16.439|20.849|15.971|23.336|14.911|23.166|14.814|
|MATH-500 批宽 32|37.535|35.679|36.650|35.314|35.292|34.361|35.241|34.155|

同一种实现开关图，三组均为 48/48 步完整 logits 相同。D0、D1 与 C0 也完全相同。开图给单请求带来约 2.00× 的单步加速，数学长上下文批量只有约 1.05×。开图后复用门控在单请求中略慢，不能假设收益可直接相乘。

- 相对 C0，融合在 MBPP 的 1,336 个有效预测中改变 5 个，在 MATH 的 1,451 个中改变 27 个。跳算相应为 5 个和 26 个。两种实现都未改变该条 GSM8K 的 48 个选词。仅比较 F1 与 E1，数学仍有 5 个选词变化。
- 小样本自由生成覆盖 GSM8K 前两题、HumanEval 首批 32 题。相对 C0，E1 和 F1 分别改变了 7 和 6 条 HumanEval 输出，首批判分均未翻转。两者各改变 1 条 GSM8K 输出。[首分叉回放](../recovery/trace_decode_drift.py)显示，HumanEval/2 的第 2 个单元原有候选 396 和 736 同为 61.25，融合后 736 升至 61.50。改变归约次序会影响接近并列的候选。
- 独立内核计时排除冻结主干，合计一层的四种投影形状。批宽 32、四分之一动态行时，原生、融合、跳算的九轮中位数依次为 63.26、28.64、25.09 微秒。全动态时为 63.36、28.66、30.40 微秒。跳算省下的计算能否抵消分支成本取决于行构成。原始记录在本机 `outputs/recovery/latency-audit/kernels/micro.json`。

### 固定相同文本后能快多少

[固定文本对照](../recovery/bench_fixed_decode.py)从每个任务中按固定位置取 32 条合法参考答案。MBPP 和 HumanEval 各输出 64 个基础 ID，数学输出 128 个。Phi 强制选中基础 ID，压缩模型强制选中可达的动态单元，逐题核对最后的展开 ID。同步计时包含预填、选词、回读、词典更新和文本还原。参考路径构造、捕图与预热都在计时外。此实验不判分。

|开图配置|MBPP 秒|HumanEval 秒|数学秒|三批合计秒|相对开图 Phi|相邻实现配对加速比与范围|
|---|---:|---:|---:|---:|---:|---|
|A1 Phi|0.910|2.988|7.563|11.460|1.000×|A0 → A1 为 1.018×，1.017–1.021|
|B1 发布版|0.931|2.446|6.030|9.401|1.220×|—|
|C1 E3 原生|1.089|2.686|6.468|10.244|1.120×|C0 → C1 为 1.069×，1.066–1.073|
|D1 复用|1.059|2.660|6.411|10.134|1.132×|C1 → D1 为 1.012×，1.009–1.012|
|E1 融合，实验|1.007|2.608|6.300|9.916|1.156×|D1 → E1 为 1.022×，1.021–1.026|
|F1 跳算，实验|1.006|2.606|6.294|9.907|1.159×|E1 → F1 为 1.000×，0.997–1.004|

各项分别取三轮中位数，合计先在每轮求和。D1 相对 E3 关图原版 C0 的配对加速为 1.079×，相对同样开图的 Phi 为 1.132×。MBPP 上 D1 仍比 Phi 慢。跳算与融合在三轮中互有快慢。固定文本消除了输出长度差，无法预测自由生成中的长尾、截断与准确率变化。

## 自由生成与验收

- 共享前缀用 GSM8K test 0–63，每次一个请求，示例为 64–67，上限 512 个展开 ID。分别记录热请求总秒数、首个单元和整题耗时的 P50/P95、每步时间、建前缀时间。
- 静态主评测保留 1,164 题的 38 个原批次，批宽 32，含 4 和 20 的尾批。MATH-500、HumanEval 仍限 1,024 个模型单元，MBPP 限 512 个展开 ID。没有启用动态补位或改变截断。累计秒数为各卡逐批同步生成时长之和，含预填与反分词，排除加载、预热、判分和写盘。单卡耗时和并行墙钟时间需另测。
- 每个配置使用新上下文，各批宽预热两次。捕图时间是预热的一部分。图常驻增量与峰值记录在 JSON，峰值也包含 CUDA 流工作区。此前一次固定轨迹试跑切换配置时显存不足，记录隔离在 `probes/oom-rejected`。正式运行在每个配置后释放缓存，重新测满三轮。
- 一卡运行共享前缀，其余七卡按原批次分片。每个批次跨配置、跨轮绑定同一张 H100。三轮各轮换四个位置，先在同轮计算对照耗时除以候选耗时，再取中位数和范围。每个分片每轮核验独占监控、源码摘要、设备、题序、宽度和解码回放计数。
- [分组报告](../recovery/decode_report.py)逐题比较生成单元、展开 ID、文本、停止、判分及数学复核。相邻样本变长带来的填充变化单独计入计算量。[汇总](../recovery/decode_summary.py)要求两组自由生成一致、三轮稳定，并对 E3 检查固定轨迹有效选词。实验项同样报告综合分、正常答对数及单位成本。小样本一致仅适用于已测范围。

## 复现

从本仓库根目录运行。使用已有训练环境、冻结题集、权重和[原始评测输出](evaluation-plan.md)。本次结果根目录为 `outputs/recovery/decode-20261224`。复跑须使用新目录。Triton 需要可用的 C 编译器，缺少系统工具链时可按 [zig_cc.sh](../recovery/zig_cc.sh) 注释安装隔离的 Zig 并设置 `CC`。

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
d=$(mktemp -d outputs/recovery/decode.XXXXXXXX)
src=outputs/recovery/joint.3iscsCvT
py=.train/bin/python
mkdir "$d/probes"
"$py" -m recovery.idle_gpu --gpus 4 --wait 3600 --output "$d/probes/watch-check" -- \
    "$py" -m recovery.check_decode --source "$src" --out "$d/probes/check.json"
"$py" -m recovery.idle_gpu --gpus 4 --wait 3600 --output "$d/probes/watch-fixed" -- \
    "$py" -m recovery.bench_fixed_decode --out "$d/probes/fixed.json"
bash recovery/run_decode_matrix.sh "$d/full" && \
    CUDA_VISIBLE_DEVICES='' "$py" -m recovery.decode_summary "$d"
```

本机本次使用 `FLASHZIP_NVML=1` 与 `$src/monitor-lib` 中的 pynvml 采样。有可用的 pynvml 时可启用此环境变量，默认使用 nvidia-smi。运行时请保留参与评测的源码版本。每轮完成后自动更新 `full/prefix.md`、`full/main.md` 与同名 JSON，`full/status` 为 0 表示全部轮次和分组报告成功，最终合并表在 `summary.md`。

以下为单独使用评测入口的示例，均指定新输出目录。仅 E3 可换用其他 LoRA 实现。支持现有共享前缀题集和静态主评测，不能与补位或压缩批次选项混用。自定义单单元预填后缀接入时，可用 `DecodeRuntime.prefill()` 显式标记预填。

```bash
"$py" -m recovery.idle_gpu --gpus 1 --wait 3600 --output "$d/watch-prefix" -- \
    "$py" -m recovery.bench_gsm64 E3 --output "$d/prefix" --decode-graph segmented
"$py" -m recovery.idle_gpu --gpus 2 --wait 3600 --output "$d/watch-main" -- \
    "$py" -m recovery.validation.bench E3 main --root "$d/one" --no-compact \
    --longrope-root outputs/recovery/longrope/42/C --decode-graph segmented --lora-impl reuse
CUDA_VISIBLE_DEVICES='' "$py" -m pytest -q recovery quality
```

## 复测 MATH-500 展开后 1024 个基础 ID

本次将数学预算改为 1024 个展开 ID。生成循环在达到上限时停止，若最后一个动态单元跨界，日志仍记录该单元的完整展开，最多多算 3 个 ID。还原答案和评分只读取预算内的部分。原始记录中的 `output_base` 表示实际计算量，`visible_base` 表示预算内数量，差值为 `overshoot`。

[批量入口](../recovery/bench_shards.py)复用[先前的数学等预算实现](../recovery/bench_math_cap.py)。原有 38 个批次全部重跑，各卡每轮各承担两批数学题。HumanEval、MBPP 原预算与停止规则保持不变。GSM8K 共享前缀已按 512 个展开 ID 跑完三轮，此次不重跑。无 `--math-base-cap` 时继续使用原协议。

从仓库根目录按上文配置环境，用新目录复测并和原静态结果对照。

```bash
previous=outputs/recovery/decode-20261224/full
dest=$(mktemp -d outputs/recovery/decode-cap.XXXXXXXX)
bash recovery/run_decode_matrix.sh "$dest/full" --math-base-cap && \
    CUDA_VISIBLE_DEVICES='' .train/bin/python -m recovery.compare_decode_budget "$previous" "$dest/full"
```

本机本次运行目录为 `outputs/recovery/decode-cap-20261224/full`。每轮产生或更新 `main.md` 和 `main.json`。三轮结束后，[跨预算对照](../recovery/compare_decode_budget.py)从两套原始输出核对题目、批次和保留部分的生成轨迹，生成 `budget-comparison.md` 和 `budget-comparison.json`。原实验静态批次使用 7 卡，这次使用 8 卡，各套实验内部保持同批同卡。速度比较优先看各自同轮、同图设置下相对 Phi 的加速比。

## 保持融合版累加顺序的跳算

2026-12-25 的实验增加了 `--lora-impl skip24_ordered`，记为 G0（关图）和 G1（开图）。对照 E0、E1 是完整 32 维的 `fused32`，保留 F0、F1 复现先前的分叉。默认配置与原 12 项矩阵不变。**一致性的参照是融合版 E，融合版与原生 E3 之间的差异仍在。**

### 为什么修改分块就能保留顺序

在本次 H100 和 Triton 3.1.0 上检查了编译后的 B 投影。完整融合版把每个输出的 32 个乘积拆成 4 组，每组由一个线程按顺序累加 8 项，再合并 4 个部分和。普通行只有第一组非零。原跳算版每块算 64 个输出，128 个线程把每个输出的 8 项拆为两组各 4 项。合并两个部分和改变了浮点舍入顺序。

[新实现](../recovery/lora_kernels.py)保持每块 4 个 warp，将输出块改为 128。普通行的 8 个乘积由一个线程完成，省去其余三个零部分和。A 在读权重前跳过后 24 维，B 只读取前 8 维。动态行完整执行 32 维。B 权重需 16 字节对齐。线程布局依赖编译器和硬件，升级时应复跑下面的测试。

### 已完成的验证

- [H100 测试](../recovery/test_lora_kernels.py)覆盖批宽 1、4、20、32，四种真实投影尺寸，交替变化的混合门控、强抵消输入和未用权重填 NaN。
- [独立投影试验](../recovery/bench_skip_tiles.py)比较 215,859,200 个 BF16 输出元素。旧跳算与完整融合版有 24 个元素的位模式不同，新跳算和显式补零版均为 0 个。批宽 32、四分之一动态行时，一层四组 LoRA 投影的 12 轮中位耗时分别为完整融合 28.86、旧跳算 25.33、显式补零 26.97、新跳算 21.88 微秒。这里排除冻结主干。批宽 1 全普通行时，新版 12.09 微秒，完整融合版 11.70 微秒。
- [固定轨迹检查](../recovery/check_decode.py)在首轮的独立回放里逐字节比较所有 logits，含填充行。GSM8K、MBPP、MATH-500 各 48 步，G0 与 E0、G1 与 E1、G1 与 G0 全部相同。原 F1 对 E1 的 5 个数学选词差异在 G1 上全部消失。三个任务共 2,835 个有效预测。下表为三轮固定轨迹的中位毫秒/步，配对加速先算每轮的 E / G 再取中位数。

|任务|E0|G0|关图加速|E1|G1|开图加速|
|---|---:|---:|---:|---:|---:|---:|
|GSM8K 单请求|21.661|21.770|1.003×|9.633|9.318|1.041×|
|MBPP 批宽 32|24.900|25.126|0.995×|15.095|14.809|1.020×|
|MATH-500 批宽 32|35.423|35.206|1.007×|34.432|34.065|1.011×|

固定轨迹只取单条请求或单批。GSM8K 开图三轮的配对范围是 0.989–1.052×，完整自由生成中没有观察到稳定的单请求加速。

### 三轮自由生成结果

三轮共 96 个分片配置全部完成。MATH-500 沿用展开后 1,024 个 ID 的上限。批量任务计 38 批的同步耗时之和，单请求计 64 道题的端到端耗时之和，不含共享前缀的一次性构建。表中耗时各自取三轮中位数，加速比先在同轮同卡上求 E / G 再取中位数。

|任务|CUDA Graph|完整融合 E（秒）|保序跳算 G（秒）|配对加速比|三轮范围|
|---|---|---:|---:|---:|---:|
|批量 1,164 题|关|731.029|728.096|1.0041×|1.0040–1.0056×|
|批量 1,164 题|开|696.236|687.857|1.0077×|1.0075–1.0153×|
|GSM8K 共享前缀|关|168.208|166.630|1.0013×|0.9938–1.0095×|
|GSM8K 共享前缀|开|73.898|75.818|0.9976×|0.9747–1.0040×|

开关图和跨轮核对均未发现生成单元、展开 ID、文本、停止位置、批步数或数学复核差异。关图时仅 `mbpp/484` 同文异分，首轮 E 通过、G 未通过，第三轮相反。该答案遍历 Python 集合构建列表，元素顺序可能变化。开图时两版每轮都答对 416 道批量题、42 道 GSM8K 题。

上轮八卡批量评测的 Phi 关图和开图耗时中位数为 1,024.294 秒和 1,004.378 秒。除以本轮七卡批量任务的 G 耗时中位数，估算相对 Phi 分别加速 1.407× 和 1.460×。两次评测数学预算相同，设备分配不同，属于跨实验估算。与先前存档的原生 E3 开图版 C1 对照，E1 与 G1 都有 639 道批量题和 39 道 GSM8K 题的文本不同。输出一致的结论仅适用于保序跳算相对完整融合版。

### 复现和读取结果

从仓库根目录按前文设置环境。固定轨迹沿用原始 42/C 输出。全量对照用 1 张卡测 GSM8K 共享前缀、7 张卡测 1,164 题静态批次，三轮交换配置顺序，数学上限沿用 1,024 个展开 ID。不要将两种预算混在一起。

```bash
py=.train/bin/python
src=outputs/recovery/joint.3iscsCvT
dest=$(mktemp -d outputs/recovery/ordered.XXXXXXXX)
"$py" -m recovery.idle_gpu --gpus 0 --wait 3600 --output "$dest/watch-tiles" -- \
    "$py" -m recovery.bench_skip_tiles --out "$dest/tiles.json"
"$py" -m recovery.idle_gpu --gpus 6 --wait 3600 --output "$dest/watch-tests" -- \
    "$py" -m pytest -q recovery/test_lora_kernels.py recovery/test_decode_runtime.py
"$py" -m recovery.idle_gpu --gpus 0 --wait 3600 --output "$dest/watch-check" -- \
    "$py" -m recovery.check_decode --source "$src" --out "$dest/check.json" --ordered --rounds 3
bash recovery/run_decode_matrix.sh "$dest/full" --ordered-skip
```

本机结果根目录为 `outputs/recovery/skip-exact-20261225`。独立投影探索脚本和数据在 `sweep.py`、`sweep.json`，固定轨迹在 `check.json`。[自由生成报告](../recovery/ordered_skip_report.py)每轮更新 `full/prefix.md` 与 `full/main.md`，各自配有同名 JSON。逐题输出与评分分开核对，同一文本的判分波动在 `score_only` 中列出。
