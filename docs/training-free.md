# 批量推理、离线重评与压缩指标

2026-12-22，Phi-3.5-mini-instruct 与 Zip2Zip++。以下操作只用已有权重或预测记录。推理调度会影响 BF16 下的实际输出，离线重评复用同一份输出。两类实验分开报告。

**速度请优先看[带进程监控的 H100 单卡复测](h100-inference.md)。** 三轮轮换计时中，192 题总耗时中位数从静态 105.63 秒降至动态移除 69.19 秒、移除并补位 49.09 秒。同调度输出与下方历史记录逐条一致。

## 一、让已完成请求退出批次

[生成器](../quality/evaluation.py)保留输入顺序，按请求维护输出、预算和停止条件。每轮移除已结束请求，同时筛选各层 KV、注意力掩码、压缩词条向量、展开位置、软门控历史与惩罚策略的随机状态。[词典管理](../quality/packed.py)保留 Rust 原槽号，已退出的槽只在 CPU 侧填受保护的 pad。补位时合并两组左填充的 KV，用已消费单元重建 Rust 索引。

|模式|使用方法|适用场景|
|---|---|---|
|静态批次|`--no-compact`|复查历史生成。结束行保留到全批完成|
|动态移除|`--compact`，新评测默认|每批独立，移除已完成的行|
|动态移除并补位|`--compact --refill-batches 2`|同任务每两批组成一个窗口，存活数降至原批量一半或更少时补位，最大并发不变|

`recovery.validation.bench` 的 main/off 和 `recovery.evaluate run` 的 MATH-500、HumanEval、MBPP 支持补位。默认窗口为 1 批，关闭补位。自定义逐题干预、需要切换 LongRoPE 的长文请求均不启用补位。新建评测默认动态移除，历史静态目录按原方式续跑。论文 GSM8K 与固定续写实验仍用静态批次。正式对比检查调度配置，改变调度请使用独立输出目录。

### H100 早期配对测试，未连续监控同卡负载

以下数据保留用于核对输出与历史计时。启动前检查了显存和利用率，也获取了仓库的设备锁。其他进程可以绕过该锁，早期没有逐秒进程日志，无法追溯确认全程独占。这组批量 32 的 SDPA 时间与 Apple M5、H100 单请求 eager、不同设备上的历史队列时间分开解释。

采用 `42/C/E3` 第 8,000 步权重，在一张 H100 80GB 上用 BF16、SDPA、贪心解码。每项取冻结顺序的前 64 题，按输入长度排序，偏向短提示。静态与动态移除两批各 32 题，交换先后次序。补位最后运行一次，窗口 64 题，最多同时处理 32 题。时间含预填、解码和反分词，前后同步 CUDA，排除加载、预热、判分和写盘。峰值为 PyTorch 已分配显存，含模型。完整一致要求展开 ID 序列和静态逐题相同。

|任务|调度|生成秒数|相对静态加速|主分正确 / 64|得 / 失|完整一致 / 64|峰值 MiB|
|---|---|---:|---:|---:|---:|---:|---:|
|MATH-500|静态|83.02|1.00×|29|0 / 0|64|29,627|
|MATH-500|动态移除|49.79|1.67×|28|0 / 1|52|19,721|
|MATH-500|移除并补位|31.00|2.68×|29|3 / 3|35|19,635|
|HumanEval|静态|7.37|1.00×|44|0 / 0|64|14,455|
|HumanEval|动态移除|7.08|1.04×|44|0 / 0|59|13,231|
|HumanEval|移除并补位|6.76|1.09×|45|1 / 0|51|13,714|
|MBPP|静态|15.73|1.00×|33|0 / 0|64|15,779|
|MBPP|动态移除|12.46|1.26×|32|0 / 1|57|11,395|
|MBPP|移除并补位|10.94|1.44×|34|1 / 0|52|12,754|

数学题对应的 `math_checked` 正确数依次为 33、32、32。静态批次的 192 份输出均与历史记录逐题一致。两轮测试中，相同调度的生成 ID 和判分全部一致。

批量形状会影响 BF16 下的贪心生成。即便正确数相同，也应核对逐题得失。此处测量的是同一组题完成所需时间，生成长度也会随答案变化。速度结论仅适用于这批题，不能据此推算整套任务或在线请求的尾延迟。

### 输出一致性

两次评测的同调度轨迹一致。逐项的生成单元、展开 ID、文本和判分一致率统一放在[单卡报告](h100-inference.md#同一调度可复现切换调度会改变输出)。

例如，`math500/test/algebra/1937.json` 在动态移除时第 98 个单元开始不同，主分和复核分都从对变错。补位时数学主分得 3 题、失 3 题，复核分得 3 题、失 4 题。不同的动态词有时可展开为相同基础 ID。小模型 FP32 的单元测试和同调度重复性都不能保证 BF16 不同调度间的逐题一致。

使用 `.train/bin/python -m recovery.audit_batch outputs/recovery/bench-v3-e3` 离线逐题检查。严格复现历史结果时，保留原有硬件、软件版本、批量、顺序、组内成员及静态模式。比较模型质量时，所有模型使用同一种调度。

**首单元分叉检查**　`math500/test/prealgebra/1908.json` 在早期 H100 静态批次和补位中首单元分别是 450 和 1334。[预填诊断](../recovery/bench_prefill.py)在合并 KV 前单独运行预填。用同一 E3 权重在 Xeon 8468V 上做 BF16 对照，保持 16 个提示及顺序完全相同，只把左填充后的宽度从 574 改为 576，首选从 450 变为 1334。前一组两个候选 logits 均为 61.5，后一组相差 0.25。这说明仅填充变化就可能改变贪心选择。CPU 的批量 32 与补位首选顺序和早期 H100 相反，不能据此确定 H100 各次分叉的成因。该诊断不用于速度比较。

从仓库根目录运行下面的命令，先设置好可用的 CUDA 设备。配对脚本要求每个输出目录尚未创建。每项保存设置、各批原始输出、补位输出和汇总。

```bash
out=$(mktemp -d outputs/recovery/batch-check.XXXXXXXX)
for task in math500 humaneval mbpp; do
    .train/bin/python -m recovery.bench_batch --arm E3 --task "$task" \
        --batch 32 --batches 2 --refill --output "$out/$task"
done
```

### 带负载记录的复测

[设备监控](h100-inference.md#设备监控)给出空卡检查、采样和作废条件。下面复测种子 42、LongRoPE C 的 E3 第 8,000 步，要求本地具备[检查点及冻结题集](recovery-longrope.md)和 `outputs/recovery/bench-v3-e3/` 的同调度历史记录。没有空卡时立即退出。每项取前 64 题，静态与动态移除均分两批各 32 题，补位上限为 32 个活跃请求。三轮轮换调度顺序，计时不含加载、预热、评分和写盘。

```bash
mkdir -p outputs/recovery
out=$(mktemp -d outputs/recovery/timed.XXXXXXXX)
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=2 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.train/bin/python -m recovery.idle_gpu --gpus 0,1,2,3,4,5,6,7 --wait 0 --output "$out/watch" -- \
    .train/bin/python -u -m recovery.bench_balanced --rounds 3 --output "$out/paired"
```

检查 `watch/monitor.json` 的 `returncode == 0` 且 `single_process_observed == true`。在 `paired/overall.json` 中按轮先合计三项任务耗时，再跨轮取中位数。另报请求、基础 ID 和模型单元吞吐量及峰值显存。每种调度以本次首轮为对照，检查后两轮的 `repeat_exact` 是否均为 192。逐题原始输出和各任务的汇总在 `paired/` 下。

只对与同调度历史生成单元、展开 ID、文本和停止信息一致的记录复用原评分。缺失评分显示为空。需要重建历史记录时，先按上节运行三项任务并将结果保存在 `outputs/recovery/bench-v3-e3/`，保留已有目录。

在独立目录运行已有 LongRoPE 权重的完整主任务可用下列命令。最后一条只允许同一模型、同一题集、相同评分与其他配置下的调度对比。

```bash
ckpt=outputs/recovery/longrope/42/C
out=$(mktemp -d outputs/recovery/scheduling.XXXXXXXX)
.train/bin/python -m recovery.validation.bench E3 main --longrope-root "$ckpt" \
    --root "$out/static" --no-compact
.train/bin/python -m recovery.validation.bench E3 main --longrope-root "$ckpt" \
    --root "$out/refill" --compact --refill-batches 2
.train/bin/python -m recovery.validation.efficiency \
    "$out/refill/eval/E3/main" "$out/static/eval/E3/main" --compare-batching
```

## 二、在相同输出上修正评分

[离线重评](../recovery/rescore.py)校验题集指纹、逐题 ID、提示指纹和输出长度，拒绝覆盖源目录或已有重评。对 `longrope/42/C` 已完成的 5 组 main 和 3 组 dev 共 6,588 条记录做了复核，保留生成 ID、时间与模型单元数。未使用留出集。

**Python 补全**　独立解码会丢掉行首一个空格。对 KodCode 的 complete 样本，连同提示末尾换行解码，再移除换行，保留 512 个展开 ID 的原预算，用相同 WASI 测试重新判分。E1、E2、E3 开发集各 32 道补全题正确数分别从 4、3、4 变为 11、11、10，语法错误从 23、25、21 降到 0。每组另有 96 道 instruct 题，保持原判。

**MATH-500**　[复核评分](../recovery/eval_math.py)直接取标准解最后一个答案框里的原始 LaTeX，保留区间、矩阵和多个根。使用 math-verify 的 first_match 并禁用文本回退。历史主分仍为 `correct`，`delimited` 给旧版归一化参考答案加数学定界符，`math_checked` 是独立的复核列。标准解全部自测通过只说明能识别这些参考解，模型答案仍可能被误判。

|正确数 / 500|历史主分|加定界符|原始 LaTeX 复核|
|---|---:|---:|---:|
|标准解自检|402|483|500|
|R0|191|220|223|
|R2|98|113|116|
|E1|114|129|130|
|E2|116|132|134|
|E3|122|140|139|

另做了一次反向检查。在每份标准解末尾追加相同的错误答案框 `\boxed{98765432112345}` 后，复核评分接受 0/500 份。这项检查针对误用前文正确答案的风险。

以下是 CPU 复现命令。原始评测目录保持原评分版本，重评后可直接按新口径生成报告。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
src=outputs/recovery/longrope/42/C/eval
out=$(mktemp -d outputs/recovery/recheck.XXXXXXXX)
.train/bin/python -m recovery.evaluate audit --output "$out"
for model in R0 R2 E1 E2 E3; do
    .train/bin/python -m recovery.rescore "$src/$model/main" --output "$out/$model/main"
done
for model in E1 E2 E3; do
    .train/bin/python -m recovery.rescore "$src/$model/dev" --output "$out/$model/dev"
done
.train/bin/python -m recovery.validation.efficiency "$out/E3/main" "$out/R2/main"
.train/bin/python -m recovery.longrope.report
```

## 三、压缩、速度和回答质量分别看

[效率报告](../recovery/validation/efficiency.py)可加 `--json` 导出原始分子、分母及配对结果。下列口径用于诊断，历史六项压缩保留约束和综合分权重继续保留。

- 位置节省率为 **1 − 总模型单元数 / 总展开基础 token 数**，先合计再相除。固定参考、全部生成、正常完成、答对四组分别计算。正常完成要求非空、非首步 EOS、未截断，且重复 16 元组占比不超过 50%。两模型另按共同正常完成的同一组题比较。
- 截断和高重复的贡献按各组节省位置数除以全部节省位置数计算。两组可能重叠，不能相加。E3 在 MATH-500 全部输出节省 39.2%，其中 64.5% 的节省位置来自截断回答。E3 与 R2 共同正常完成 427 题，在这批题上分别节省 30.18% 和 24.53%。
- 每答对一题的成本为总生成时间除以正确数，错误、截断、重复的耗时也计入。另报每正常答对一题的耗时和模型单元成本。每批耗时按题数分摊，P95 按整批或整个补位窗口计算。
- 槽位利用率为生成单元数除以参与前向的累计行数。该值衡量批次空算，不能代表设备利用率。旧数据按原题目顺序回放静态批量 32，只有估算的槽位占比。未记录的显存和耗时分位留空。

## 四、长文检索验收

[长文报告](../recovery/longrope/report.py)同时列出目标命中率、唯一正确数字率。后者要求回答里提取出的数字集合恰好只有目标数字，允许重复该数字，另记录重复情况。4K、8K、16K、32K 每档单针与四键各 100 题，分别报告，再按每档 200 题检查。

本次增加固定强对照 `42/B/E9-BC`，沿用每档最多下降 2 个百分点的容差。候选需要同时满足原配对对照和强对照，缺少完整强对照或该档强对照为零时不通过。原始 Phi 和历史 E3-C 用于辅助解读。已保存的旧结论在新报告和下一次调度选择时重新检查。

|唯一正确数字率|4K|8K|16K|32K|
|---|---:|---:|---:|---:|
|E9-BB 原对照|32.5%|0%|0%|0%|
|E9-BC 强对照|89.5%|92.5%|90.0%|83.5%|
|E9-CC|96.0%|47.0%|30.5%|13.5%|

E9-CC 相对强对照在 8K、16K、32K 分别下降 45.5、59.5、70.0 个百分点，未通过。这里仅评估本地两类检索。只读命令 `python -m recovery.longrope.report` 可在旧队列运行期间查看新结论。已启动的调度进程不会自动加载更新后的选择逻辑。
