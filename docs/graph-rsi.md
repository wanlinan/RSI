# HyperParallel 静态图 RSI 实验工具

使用 Codex 逐轮提出假设、编写新 Pass 并复盘时，先看 [Agent 实践指南](graph-rsi-agent.md)。本文介绍共用环境、验收标准和内置自动搜索命令。

[项目首页](../README.md) · [改写实现](../graph_rsi/tools/graph/passes.py) · [搜索策略](../graph_rsi/legacy/policy.py) · [独立验收](../graph_rsi/experiment/judge.py) · [测试](../tests)

给定一套固定训练任务，让系统从 prof 找热点，检查当前图上真的能改哪里，生成一个候选 pass，跑完看步时和峰值显存，再决定下一次改什么。最终目标是**缩短训练一步的时间，同时让每卡显存增幅足够小，数值保持对齐**。

真机适配目标是 [HyperParallel 的 DSV4.1 八卡 YAML](https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/examples/dsv41_graph/train_deepseek_v41_graph_fsdp_tp_ep.yaml)。这个版本的图训练路径是 `TextTrainer → BaseTrainer → GraphCompiler → PassPipeline`。工具在进程内插入新 pass，退出后还原，不修改 HyperParallel 工作树里的训练代码。

> **验证状态**　已验证真实 Ascend CSV 的读取、PyTorch CPU 联合图改写、数值检查、搜索和回退。未跑八卡 NPU 训练。CPU 示例和模拟结果都不能用来预测 DSV4.1 的训练收益。

## 1　先在本地跑起来

在仓库根目录使用 Python 3.10 或更高版本。模拟闭环和 CSV 解析只需标准库。

```bash
python -m graph_rsi demo --out runs/demo --cycles 2
python -m graph_rsi demo --out runs/fixed --cycles 2 --fixed
python -m unittest discover -s tests -v
```

先打开 `runs/demo/round-0001/report.md`，再看 `round-0002/report.md` 的第一条初筛记录。内置模拟故意让较大的预取预算超显存。第二轮优先复跑上轮冠军，改用更保守的预取预算。固定组重复同一套候选顺序。比较两者时要核对实际试验数和总耗时。

如果安装了 PyTorch，可以再跑一张真实的 CPU 联合图。开发时测试过 PyTorch 2.9.1+cpu。没有安装 PyTorch 时，相关测试会跳过。

```bash
python -m graph_rsi cpu --out runs/cpu --repeat 80
```

示例把前向损失和反向梯度放入同一张 FX 图。两条分支重复索引和类型转换。程序先扫描图，按热点生成复用规则，再对两组输入逐元素核对原始 PyTorch、原图和改写图的损失与完整权重梯度。预热六对以后交替执行两版，保存每次计时、前后图代码和具体命中位置到 `cpu.json`。不要求提速才算测试通过，以免把波动当成正确性问题。

## 2　用自己的 prof 设计 pass

```bash
python -m graph_rsi inspect --prof /data/ASCEND_PROFILER_OUTPUT --out runs/inspect
python -m graph_rsi cpu --prof /data/ASCEND_PROFILER_OUTPUT --out runs/cpu-prof
```

传入**一个进程、一次采样**的目录。优先读取 `op_statistic.csv`，缺失时逐行读 `kernel_details.csv`，二者不相加。另读 `step_trace_time.csv` 计算未覆盖通信时间与 Stage 的比值。没有步时表时该比值记为未知。多个采样混在一起会提示选择具体目录。当前支持这些 Ascend CSV，尚不解析 Chrome Trace JSON。

`inspect` 只分析性能数据。prof 可以指出耗时在哪里，却无法单独证明两个算子用了相同的张量。只有接到 FX 图以后，系统才有足够的信息生成和执行改写。`cpu` 使用示例图，找不到共同的 Gather 或 Cast 复用机会时会明确退出。`run` 使用真实训练图。

```mermaid
flowchart TD
    A["采集原图或上轮冠军的 prof"] --> B["跑两次原始联合图，扫描真实 FX 节点"]
    B --> C["用热点和图结构生成一组可执行规则"]
    C --> D["独立 torchrun 进程测试候选"]
    D --> E{"规则命中、数值对齐、显存合格？"}
    E -->|"否"| F["记录失败，收紧范围或换方向"]
    E -->|"是"| G["按稳态步时排序，检查新图还能改哪里"]
    F --> H{"还有初筛预算？"}
    G --> H
    H -->|"有"| C
    H -->|"用完"| I["最快合格方案与原图交错复测"]
    I --> J["通过就保留，退化则回到原图"]
    J -->|"下一轮"| A
```

### 自定义 pass 能改什么

[ProfilePass](../graph_rsi/tools/graph/passes.py) 位于[上游流水线](https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/passes/pipeline.py)的分片、分桶和通信调度之后，ACLGraph 录制之前。即使关闭 ACLGraph，这些改写也会在联合图上执行。

| prof 暴露的开销 | 在图上找什么 | 生成的改动 | 哪些情况跳过 |
| --- | --- | --- | --- |
| Gather、Cast、Mul、Div、部分归约和矩阵计算 | 同一输入、相同参数和重载的重复纯算子 | `reuse` 让后一个节点的用户直接读第一次的结果 | 跨副作用、结果直接输出、有视图或未知写入风险 |
| 热点前还有重复的中间结果 | 从多个节点组成的局部表达式中，找输入、参数、算子顺序都相同的子图 | `chain` 从当前图提取最多四个节点的模式，删除冗余分支中的私有节点 | 输入只是形状相同、跨前反向阶段、存在外部共享等 |
| 未覆盖通信占比较高 | 有 FSDP 标记的 AllGather 或 ReduceScatter，等待之后还有独立计算 | `sink` 将等待移到部分独立计算之后，保持通信发起顺序 | 遇到消费者、其他通信、写操作、未知节点或阶段边界 |
| Gather 与 Cast 都耗时 | 同一条链上相邻、无额外用户的第 0 维索引与浮点类型转换 | `commute` 把类型转换移到元素较少的一侧 | 中间张量字节数没有严格减少，或形状、布局、设备、类型不满足条件 |

举个例子，两条分支都在做 `先把 x 转为 float32，再按 i 取行`。原图上两个索引算子的直接输入是两个不同的转换节点。仅比较输入节点编号会错过它们。系统会从当前图里提取下面这条候选规则，再重新检查两棵表达式的来源和使用者。

```json
{
  "kind": "chain",
  "op": "aten.index_select.default",
  "pattern": ["aten._to_copy.default", "aten.index_select.default"],
  "span": 19
}
```

`span` 是初始搜索范围。这个例子假设相关计算核占比约 29%，初值取 `ceil(64 × 0.29)`。重复计算用节点距离，等待移动用可跨过的节点数，交换用最多改写的位置数。不同输入即便在一次测试中数值相同，也不会据此合并。每条规则都要在各卡上实际命中，才能保留这个实验。命中数量、前后图摘要和前 128 条编辑记录写进 `rank-*.json` 的 `audit`。

内置策略可以在当前图中发现此前没有列举的重复计算链。遇到新的热点，Codex 可以按 [扩展开发流程](../.agents/skills/graph-rsi/references/pass-design.md) 实现新模块并注册到 [generated_passes](../graph_rsi/legacy/generated_passes/)。已有的 `inverse_transpose` 扩展演示了如何消除相邻的互逆转置。提案只选择已注册的变换，实际执行前要审阅和测试扩展源码。

### 怎样根据结果改进下一轮

- [策略](../graph_rsi/legacy/policy.py)同时探索新 pass 和原生 FSDP 预取、梯度归约重叠、通信分桶、可选 ACLGraph 回放。预取预算限制提前取回的参数量，实际显存仍以每卡峰值为准。
- 每次初筛后更新候选成绩，估算带相同改动的方案是否值得尝试。既试单项，也在最快合格图上叠加新规则。图改写后再扫描，下一次可以用到新出现的组合。
- 没有实际命中会尝试放宽匹配距离。显存超限会偏向更小的预取预算和更近的复用位置。复测失败会覆盖之前的高分。新旧合格记录各占一半，评分时将单次降幅限制到正负 20%，原始计时不截断。
- 新一轮重新跑基线，并优先复查上轮的冠军。工具按运行目录保存经验，不跨设备、数据和代码版本盲用旧成绩。这里更新的是搜索策略和图变换方案，模型权重仍由原训练任务按相同方式更新。

## 3　在已分配的昇腾八卡作业中运行

需要单机 Linux、已安装匹配的 CANN、PyTorch、torch_npu、PyYAML 及 HyperParallel 训练依赖，准备好模型配置、分词器、数据和 Engram 资源。对照[上游资源说明](https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/examples/dsv41_graph/README.md)使用干净的指定版本。工具不会申请设备，也不会代替集群调度器做互斥。

```bash
# 以下示例在 RSI 仓库根目录执行。将路径替换为作业中已有的资源。
export HP_ROOT=/work/hyper-parallel
export MODEL_DIR=/data/model
export TOKENIZER_DIR=/data/tokenizer
export WIKITEXT_TRAIN_FILE=/data/wikitext-train.jsonl
export ENGRAM_ASSETS_FILE=/data/engram/assets.json
# ASCEND_RT_VISIBLE_DEVICES 使用作业分配的八个设备编号。
git -C "$HP_ROOT" rev-parse HEAD
# 预期 1cf468691e80dee6249afee2f3851b59c071d8ac
python -m graph_rsi check --repo "$HP_ROOT" --out runs/train
python -m graph_rsi run --repo "$HP_ROOT" --out runs/train --cycles 2
```

没有传 `--prof` 时，每轮先独立启动一次采样任务，首轮采原图，后续优先采上轮冠军。只在 rank 0 的第 9、10 步采样，结束后同步分析。采样时不附加计时任务的屏障和参数抽样。全部正式候选关闭 profiler，重新启动训练进程。若想让两种策略使用同一份外部热点提示，可以分别传入相同的 `--prof` 和不同输出目录。

```bash
python -m graph_rsi run --repo "$HP_ROOT" --out runs/guided --prof /data/ASCEND_PROFILER_OUTPUT
python -m graph_rsi run --repo "$HP_ROOT" --out runs/fixed-real --prof /data/ASCEND_PROFILER_OUTPUT --fixed
```

`--fixed` 只测固定次序的单项方案。默认搜索还会合并方案和学习历史，两者差距含有组合搜索的影响。比较时核对实际卡时和完成的提案数。单独估算记忆贡献时，可再对比同一联合图、相同候选预算下继续旧目录和从新目录开始的结果。

### 判定标准

| 指标 | 默认设置 |
| --- | --- |
| 基线 | 上游原始联合图。TP2、EP2、FSDP4、全量重算、全局批量 8，关闭两项 FSDP 重叠选项和 ACLGraph。沿用 YAML 的 EP 动态长度处理 |
| 稳态速度 | 每次 30 步，先取每步最慢卡的耗时，再取第 9–30 步的中位数。有效词元吞吐量去掉 TP 重复计数 |
| 精度和工作量 | 每卡每步核对输入摘要、有效词元数、损失、梯度范数、更新后的参数抽样。绝对容差 1e-5 加参考值绝对值的 1e-4 倍 |
| 显存 | 每卡分别比较已分配峰值与预留峰值，包含预热和编译。相对基线的增加须同时不超过 3% 且不超过 1,024 MiB |
| 最终放行 | 两组独立重启，顺序均为原图、候选、候选、原图。每组稳态降幅都要严格超过 2% 和观察到的最大基线波动，并且 30 步累计时间都要缩短。显存还要对照各组的原图重查 |
| 失败 | 任一卡数据缺失、精度超差或改写未命中都拒绝。连续两次无效训练停止。复测退化保留原图。基线失效、中断或超时耗尽预算时本轮不推荐 |

下面的命令把显存增量限制为 **1% 且最多 512 MiB**，并在新目录保存结果。

```bash
python -m graph_rsi run --repo "$HP_ROOT" --out runs/tight --cycles 1 \
  --memory-slack 0.01 --memory-mib 512 --min-gain 0.02 \
  --candidates 8 --timeout-s 1800 --budget-s 14400
```

单轮最多 1 次采样、2 次基线、8 次初筛和 8 次复测。单任务上限 1,800 秒，每轮预算 14,400 秒。真机默认一轮。上面两组复测连续执行，若要检查另一时段的稳定性，可在新作业里使用独立复测入口。

```bash
python -m graph_rsi verify --repo "$HP_ROOT" \
  --decision runs/train/round-0001/decision.json --out runs/recheck
```

`verify` 只接受真机上已经通过的方案，重新建立基线并进行两组交错验证。显存和最低收益门槛逐项取原实验与默认设置中更严格者。模拟数据无法进入此入口。工具不自动修改生产训练配置。

## 4　怎么看结果

| 位置 | 内容 |
| --- | --- |
| `round-0001/report.md` | 每个候选为何入选、步时、吞吐量、峰值和淘汰原因 |
| `round-0001/profile.json` 与 `designs.json` | 算子占比、未覆盖通信比例、原图机会和生成的规则 |
| `round-0001/*-screen/request.json` | 当次完整 pass 计划和验收门槛 |
| `round-0001/*-screen/rank-0.json` | 编译耗时、原生 pass 的实际改动、自定义命中、逐步抽样 |
| `round-0001/trials.jsonl` 与 `decision.json` | 逐次记录、两组验证成绩、最终方案和判定 |
| `round-0001/policy-in.json`、`policy-out.json` 与 `state.json` | 搜索次序为什么改变，以及下轮保留了什么 |
| `manifest.json` | 代码与输入摘要、设备、版本、运行参数。包含本机路径，请勿作为公开附件 |

在同一目录再次运行会追加轮次。代码、外部 prof、输入或实验门槛变化后需换目录。正常结束或保留基线返回 0，运行环境失败或触发停止返回 2，手动中断返回 130。原始日志、模型和采样请保存在私有存储中。

### 复现几种失败

```bash
python -m graph_rsi demo --out runs/memory --scenario memory --cycles 1
python -m graph_rsi demo --out runs/regression --scenario regression --cycles 1
python -m graph_rsi demo --out runs/quality --scenario quality --cycles 1
```

第一组会淘汰超显存候选，第二组会撤回复测中退化的方案，第三组在最后一步注入精度错误，连续两次失败后返回 2。还有 `flat` 和 `noop` 分别用于测试收益不明显和自定义规则未命中。

## 5　结果的边界

- 统计表中的 GatherV3 可能对应不同来源。工具把算子名当作寻找候选的线索，只有实际图匹配和无 profiler 的交错复测才能支持提速结论。
- 内存指标来自 PyTorch NPU 分配器，不能覆盖所有驱动或通信库在分配器外申请的显存。短训的参数抽样也不能证明长期收敛。生产使用前需要补做完整任务验证。
- 当前真机入口限定上述 DSV4.1 八卡配方。其他模型可以复用图改写逻辑，但需要适配输入、硬件拓扑、训练回调与正确性对照。
