# Flash Zip2Zip++ 汇报前的数据补齐计划

**这一轮只在 NVIDIA H100 上评测，暂不做独立贡献分析。** 核心问题是，给定相同的题目和计算资源，最终模型 E3 相对原始 Phi 和发布版 Zip2Zip++ 各花多长时间、答对多少题、每答对一题的成本是多少？

| 优先级 | 工作 | 交付结果 | 汇报页（含封面） |
|---|---|---|---|
| P0 | 在同一张 H100 上完成三个模型的 1,164 题主评测 | 同一批生成结果的耗时、正确率、加速比和答对成本 | P5、P11、P13 |
| P0 | 用上述逐题记录核对有效压缩 | 按任务列正常完成、答对、截断及重复情况 | P5、P11 |
| P1 | 若要报告带共享前缀的单请求体验，在 H100 上补测完整推理路径 | 64 题的首个输出延迟、端到端耗时和正确数 | P8、P11 |
| 复用已有记录 | 整理长文检索及已有的 H100 结果 | 标明适用条件和已知局限，不追加训练 | P7、P8、P12 |

**如果只跑一项，就跑 1,164 题主评测。** 它同时产出前两项所需数据。暂不拆分数据清洗、选题、门控、裁空、缓存和调度各自的收益，不安排逐项开关实验或额外训练。[历史 M5 结果](性能研究.md)仅作存档，不进入 H100 对照表。

## 一、H100 上同题比较三个完整模型

[已有主评测](recovery-longrope.md)给出了三组分数。[已有 H100 计时](h100-inference.md)中的 2.15× 来自 E3 在 192 题上切换批量调度，54 题的最终文本随之改变。还缺三个模型在同一台设备、同一批次和同一评分协议下的实测速度。

| 模型 | 本轮固定配置 | 历史综合分，仅供复核 |
|---|---|---:|
| R0，原始 Phi-3.5 | 基础词表，原生 LongRoPE | 46.378 |
| R2，发布版 Zip2Zip++ | 推理用 LongRoPE C | 25.274 |
| E3，门控 LoRA | 种子 42，LongRoPE C，第 8,000 步，`42/C/train/E3/step-08000` | 36.222 |

### 评测与计时

- **题集。** MATH-500、HumanEval、MBPP 分别 500、164、500 题。固定题号、提示指纹、顺序及批次成员。沿用[任务预算与停止规则](../recovery/evaluate.py)，前两项最多生成 1,024 个模型单元，MBPP 最多生成 512 个展开基础 ID。动态词一次可覆盖多个基础 ID，记录两种长度和截断数。
- **运行配置。** 同一张 H100，BF16、SDPA、贪心、静态批量 32。三组均不跨请求复用前缀。R2 与 E3 同用 `q1` 建词、组合器裁空和 `dense` 动态输出头。沿用静态批次便于与历史主评测核对。该表回答批量任务的总成本，单请求延迟另测。
- **计时。** 三轮串行执行，每个模型在每个顺位各出现一次。分别记录 GPU UUID、软件版本和权重标识。生成前后同步 CUDA，包含预填、解码和反分词，排除加载、评分和写盘。保留首批时间，并检查去掉各任务首批后结论是否改变。
- **有效轮次。** 检查 `monitor.json` 的 `returncode == 0` 和 `single_process_observed == true`，三轮 GPU UUID 一致。每轮每模型需有 `settings.json`、`done.json` 和 1,164 条不重复的逐题记录。计时中断或发生同卡竞争时，保留原日志，在新目录重测受影响的轮次。

### 执行命令

在已有[冻结题集、权重和训练环境](recovery-longrope.md)的 Linux 实验机上，从仓库根目录运行。将 `gpu` 设为获分配的 H100 物理卡号。使用[主评测入口](../recovery/validation/bench.py)和[单卡监控](../recovery/idle_gpu.py)。原有的[调度计时脚本](../recovery/bench_balanced.py)固定加载 E3，无法直接完成三模型对照。

```bash
set -eu
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
gpu=0
ckpt=outputs/recovery/longrope/42/C
out=$(mktemp -d outputs/recovery/joint.XXXXXXXX)
echo "$out"
round=0
for order in "R0 R2 E3" "R2 E3 R0" "E3 R0 R2"; do
    round=$((round + 1))
    run="$out/round-$round"
    for arm in $order; do
        .train/bin/python -m recovery.idle_gpu --gpus "$gpu" --wait 120 \
            --output "$run/watch-$arm" -- \
            .train/bin/python -m recovery.validation.bench "$arm" main \
            --longrope-root "$ckpt" --root "$run/results" \
            --no-compact --refill-batches 1 --packed-impl dense
    done
    for base in R0 R2; do
        .train/bin/python -m recovery.validation.efficiency \
            "$run/results/eval/E3/main" "$run/results/eval/$base/main" --json \
            > "$run/E3-vs-$base.json"
    done
done
CUDA_VISIBLE_DEVICES='' .train/bin/python -m recovery.joint_report "$out"
```

[离线汇总](../recovery/joint_report.py)复查监控、模型顺位、题号、批次成员、计时和逐题结果，并把三轮数据及中位数、范围写到 `$out/summary.json`，同时生成[汇总表](../recovery/joint_tables.py) `$out/summary.md`。切换进程后利用率读数可能尚未回落，`--wait 120` 允许等候设备空闲，等待时间在生成计时外。若已启动的计时不合格，保留该轮目录，整轮另测。

### 主表与判读

每行的速度与质量必须来自同一次评测。先按任务生成明细，再汇总下表。不要直接把历史综合分填到新计时旁边。

| H100，静态批量 32 | 生成总秒数 | 相对 R0 加速比 | 三项答对数 | 综合分 | 秒 / 正常答对一题 |
|---|---:|---:|---|---:|---:|
| R0 | 待测 | 1.00× | 待测 | 待测 | 待测 |
| R2 | 待测 | 待测 | 待测 | 待测 | 待测 |
| E3 | 待测 | 待测 | 待测 | 待测 | 待测 |

1. 每轮按任务和 `batch_id` 分组，每批只计一次 `batch_seconds`，再加总三项任务。按轮求 `R0 总秒数 / 候选总秒数`，另报 `R2 总秒数 / E3 总秒数`。列三轮中位数及范围。若范围跨过 1，说明加速方向不稳定。
2. 沿用历史主评分 `correct`，综合分按三项正确率的 50%、25%、25% 加权，数学复核 `math_checked` 单列。先核对同一模型跨轮的输出和停止位置。输出一致时每题只计一次，发生变化时按轮列出得分和变化题数。三轮共用同一题集，不能当作三倍样本。
3. 用[逐题配对统计](../recovery/validation/stats.py)报告 E3 相对两组基线新增和丢失的正确题数、综合分差及 95% 区间。只有在本轮 R0 分数高于 R2 时，才用 `(E3 − R2) / (R0 − R2)` 计算补回的分差比例。
4. 每正常答对一题的成本为全部请求生成总秒数除以正常结束且答对的题数。失败请求也计入耗时，分母为零时留空。明细另列请求/秒、展开基础 ID/秒和峰值显存。若总耗时下降但答对数减少，同时报告两项变化。

## 二、用同一批输出核对有效压缩

[历史统计](training-free.md)中，E3 在 MATH-500 节省的 80,318 个位置里，51,798 个来自 58 道截断回答。直接引用总节省率，会掩盖正常答案实际省下多少步。

从本轮[效率报告](../recovery/validation/efficiency.py)读取全部回答、正常结束、R2 与 E3 共同正常结束三组统计。另从各模型的 `main/rows/` 筛出正常结束且答对的记录，补算这一组的长度。每个任务按组列出样本数、生成单元数和展开基础 ID 数，按 `1 − 总生成单元数 / 总展开基础 ID 数` 计算位置节省率。

正常结束要求文本非空、未首步 EOS、未截断且无高重复标记。截断和高重复可能重叠，分别报告。结合实际总耗时和每正常答对一题的成本，判断少走的生成步数是否转化为有效加速。这一步只汇总主评测记录，无需重新生成。

## 三、H100 单请求补测（按汇报需要）

如果要回答“一个用户提交一道题，多久看到首个输出、多久得到完整答案”，单独测批量 1。固定 4-shot GSM8K test 0–63，示例 64–67，最多生成 512 个展开基础 ID。比较三个完整配置，原始 Phi 使用前缀 KV 缓存，发布版和 E3 均启用裁空与联合前缀快照。每个模型只跑一种配置。

[原 64 题脚本](../prefix_cache/eval_gsm64_three_way.py)的正式入口限定了设备，且未接入 E3。复用其题集和判分逻辑，先适配 CUDA 加载、同步计时、[E3 权重](../recovery/model.py)和[联合快照](../prefix_cache/prefix_snapshot.py)。三组统一注意力后端、BF16 和贪心解码。先用两题确认输入、停止条件、快照只读性和位置偏移，再正式计时。

沿用三轮轮换顺序。从已分词的输入开始，到最终文本解码结束，报告首个输出延迟和整题延迟的中位数、P95、64 题总用时、正确数及每答对一题的成本。热命中与计入一次快照构建的总时间分列。新结果只在本组内比较，不能从批量吞吐量推算单请求延迟。

### 单请求复现

[CUDA 入口](../recovery/bench_gsm64.py)复用原 64 题脚本的提示、贪心循环和首个显式数值答案评分。三组按模型的 `generation_config.json` 统一以 32000、32001、32007 为停止 ID。预检检查两个请求的 KV 长度、词典与基础位置。每次加载后先建一次快照并热身 8 个展开 ID，再计一次新快照构建。正式请求按题号顺序执行，快照只读检查、评分和写盘在计时外。

沿用上文的环境变量。将 `gpu` 改为本组分配的 H100 物理卡号。第 0 轮只跑两题预检，汇总时排除。

```bash
set -eu
gpu=1
prefix=$(mktemp -d outputs/recovery/gsm64.XXXXXXXX)
echo "$prefix"
round=0
for order in "R0 R2 E3" "R0 R2 E3" "R2 E3 R0" "E3 R0 R2"; do
    flags=()
    if [ "$round" = 0 ]; then flags+=(--pilot); fi
    run="$prefix/round-$round"
    for arm in $order; do
        .train/bin/python -m recovery.idle_gpu --gpus "$gpu" --wait 120 \
            --output "$run/watch-$arm" -- \
            .train/bin/python -m recovery.bench_gsm64 "$arm" \
            --output "$run/$arm" "${flags[@]}"
    done
    round=$((round + 1))
done
CUDA_VISIBLE_DEVICES='' .train/bin/python -m recovery.joint_report "$prefix" --prefix
```

## 四、汇报中可直接复用的资料

- **P7–P8。** 已有的[单卡 H100 记录](h100-inference.md)覆盖短答、长答、共享前缀、原始 Phi 投机解码和 E3 批量调度。保留各自的权重和样本数。各项加速比不能相乘。
- **P11、P13。** 优先放本轮 1,164 题主表，明确 E3 相对两组基线的时间和答题质量。若尚未完成新计时，保留历史能力结果，E3 相对 Phi 的加速比标为待测。
- **P12。** 沿用[长文检索记录](recovery-longrope.md)。E3 在 4K、8K、16K、32K 的唯一正确数字率分别为 96.5%、48.0%、31.5%、19.5%。每档单针和四键各 100 题。披露长文退化，暂不归因或追加训练。

原始预测、监控日志和权重留在实验机。仓库更新汇总表、运行配置与对应的代码版本。

## 本次运行记录

后续[推理耗时归因与加速实验](latency-audit.md)另测了等展开预算、动态补位、固定文本、门控开销和分段 CUDA Graph。诊断数据与本节的三轮主评测分别报告。

2026-12-24 从 `48ab78ef89ab356c29b8625f4b969e71c1fed005` 启动主评测。主评测与单请求组各用一张独立的 H100 80GB HBM3，各组内部串行轮换。仅在三轮完整、监控与逐题校验均通过后生成各组的 `summary.json` 和 `summary.md`。原始预测、监控、环境清单和脚本摘要保存在实验机。

| 组别 | GPU UUID | 本地目录 | 通过校验后生成的表格 |
|---|---|---|---|
| 批量 32 | `GPU-41845ddd-f031-1d8b-cd6e-dc81b6c34702` | `outputs/recovery/joint.3iscsCvT/` | `docs/h100-main-20261224.md` |
| 共享前缀，批量 1 | `GPU-9bc63324-4a20-1f46-029c-9a2e23042135` | `outputs/recovery/joint.3iscsCvT/prefix/` | `docs/h100-gsm64-20261224.md` |

- Python 3.12.13、PyTorch 2.5.1+cu124、Transformers 4.57.1、zip2zip 0.2.0、zip2zip-compression 0.3.3、Wasmtime 51.0.0。驱动 595.91.07。
- 原始 Phi revision `2fe192450127e6a83f7441aef6e3ca586c338b77`，发布版 revision `6531c3c9490e4510c6fc9101d806e4ffa945f5bb`。两者的权重已按本机清单核对。[E3 权重](recovery-longrope.md) SHA-256 为 `705788a773a1f55751c204c0f87701749558a90f5442dd3143dbcde9512f7ab2`。
- 三项主评测题集指纹为 `28b37c4cb5b5e6c8dba4856d0c5779f45f26f6e3711d43448c6c15bebc7d4a79`。单请求组 64 条输入的指纹为 `b7c8d728a587500cb369d06a2b038137ab325d0645dc1518cd7b9bd4b2c48866`，共享 769 个基础 ID。新增 CUDA 入口和同步改动的 SHA-256 在各轮 `settings.json` 的 `code` 字段，汇总脚本的摘要见主目录 `code.sha256`。
- 主评测首次启动使用 `--wait 0`。单请求组预检时有一次设备切换等候超时，未启动下一模型，原记录保留在 `prefix-startup/`。随后改为最多等待 120 秒，在新目录重跑三组预检。主评测如在加载模型前遇到同样的等候超时，按原顺序从尚未启动的模型继续。两种等待设置都要求连续两次确认设备空闲。

### 追加并行测量

0 号卡保留全量单卡主评测，1 号卡测单请求。2–7 号卡另跑一份可提前查看的分批结果。按冻结顺序给 38 批从 0 编号，批号除以 6 的余数决定分片。每批在三轮内使用同一张 H100、相同题目顺序和批次成员。每张卡独立按原顺序轮换模型。六卡的 1,164 题按题号重组，每轮各题只计一次。

[并行报告](../recovery/shard_report.py)按轮验证同卡、顺位、监控、指纹、批次和逐题覆盖。每轮结束后将分卡用时、逐题配对质量和有效压缩写入 `outputs/recovery/joint.3iscsCvT/parallel/summary.md` 和 `summary.json`。三轮全部通过后生成 `docs/h100-parallel-20261224.md`。累计生成秒数为各批同步时间之和，不能当作六卡并行的实际等待时间。单卡主表只使用 0 号卡的完整三轮，两个结果集不能合并扩大样本量。同机并行还可能产生 CPU 和存储竞争。

首次同时加载六张卡时，监控最大间隔达到 5.49 秒，超过原有 3 秒门槛。相关运行已停，原日志与预测保留在 `archived-gap/`。改用常驻 NVML 监控进程并将启动错开 6 秒，保留原单进程与间隔校验。批量主评测从第一轮重跑，单请求保留预检及前两轮，从第三轮重跑。六卡分片也从第一轮重跑。启动脚本及版本见本次主目录的 `eight.sh` 和 `parallel/code.sha256`。

从仓库根目录复现八卡运行时，使用全新目录，保留上文的线程与显存分配配置。每个进程单独写入日志，批量和单请求报告仍使用上文的离线汇总命令。

```bash
set -eu
out=$(mktemp -d outputs/recovery/joint.XXXXXXXX)
mkdir "$out/parallel"
.train/bin/python -m pip install --target "$out/monitor-lib" nvidia-ml-py==13.620.70
export PYTHONPATH="$PWD/$out/monitor-lib" FLASHZIP_NVML=1
pids=()
for gpu in {0..7}; do
    case "$gpu" in
        0) args=("$out" 0 main) ;;
        1) args=("$out/prefix" 1 prefix) ;;
        *) args=("$out/parallel/shard-$((gpu-2))" "$gpu" shard "$((gpu-2))" 6) ;;
    esac
    bash recovery/run_shards.sh "${args[@]}" > "$out/gpu-$gpu.log" 2>&1 &
    pids+=("$!")
    sleep 6
done
for pid in "${pids[@]}"; do wait "$pid"; done
export CUDA_VISIBLE_DEVICES=''
.train/bin/python -m recovery.shard_report "$out/parallel" --count 6
.train/bin/python -m recovery.joint_report "$out" --prefix
.train/bin/python -m recovery.joint_report "$out"
```
