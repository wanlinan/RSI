# 单会话、文件协议与内置策略

[返回多 Agent 手册](../graph_rsi/README.md) · [八卡自主实验](graph-rsi-autonomous.md)

本页保留单会话、离线基准和历史命令的运行方法。后文的内置策略、候选菜单和验收示例只适用于对应命令。八卡自主模式由 Agent 基于采样和上游源码提出新候选，使用独立的实验调度与复验。

## 单个 Codex 会话运行训练实验

**推荐入口**　[持续优化与自动回退](../docs/graph-rsi-continuous.md) · [Codex 自主优化 DSV4.1 八卡训练](../docs/graph-rsi-npu-lead.md) · [CPU 离线实验](../docs/graph-rsi-lead.md) · [离线调用记录](../examples/hyperinfrarsi/python/lead-evidence.json)

一个 Codex 会话负责采样、分析瓶颈、编写 Pass、复查失败、重试和提交经验。Python 工具执行训练与硬性验收。已有授权、SSH 别名和八卡环境时，用下面的命令启动真机闭环。各变量的含义、设备准备和权限边界见[运行说明](../docs/graph-rsi-npu-lead.md)。

```bash
python -m graph_rsi lead --npu "$NPU_HOST" --container "$NPU_CONTAINER" --devices "$NPU_DEVICES" \
  --recipe "$NPU_RECIPE" --trust-python --memory runs/device-memory --out runs/device-first
```

### 继承已验证的组合并继续优化

在上述命令加上 `--continuous`。历史实验初次迁移时还要指定 `--inherit-run runs/device-first`，使用相同的 `--memory`，并为 `--out` 选一个新目录。后续任务自动从经验库继承。每个新 Pass 只追加到当前最优版本，先预检，再按父版本与候选交错复测。没有通过就保留父版本。达到目标后会继续采样，直到连续无收益、达到预算或出现安全停止条件。

若已有同一最优版本的真机采样，在持续模式加 `--profile-run runs/上次归档目录`。Codex 先分析通信、计算、跨卡差异和 FX 依赖，编写调度草稿，在旧图上回放。随后重测原图和父版本、重新采集八卡 prof，再决定如何实跑。没有旧采样时用 `--analyze-prof`。单独分析文件用 `python -m graph_rsi.prof_analysis <阶段目录>`。

希望按有效真机计时轮数停止时，在持续模式下指定 `--measured-trials 20` 并为失败重试留足尝试次数和时间。分析通信等待和内存同时加 `--profile-memory`。先看每步最慢卡和同组等待，再查 FX 生命周期，最后用未采样的真实步时、总耗时和逐卡显存决定是否保留。

[分析方法和实跑记录](../docs/ascend-prof-analysis.md) · [分析 Skill](../.agents/skills/ascend-prof-analysis/SKILL.md) · [真机运行、双基线判分和终止条件](../docs/graph-rsi-continuous.md) · [持续模式 Skill](../.agents/skills/graph-rsi/references/continuous.md)

### 在 CPU 上体验改写和复测

在已登录 Codex CLI 且设置好 `HP_ROOT` 的隔离环境中，从仓库根目录运行。`--trust-python` 允许本机以当前用户权限执行负载和 Agent 编写的代码。

```bash
python -m graph_rsi lead --trust-python --workload-py examples/hyperinfrarsi/python/migrate.py --seed-pass examples/hyperinfrarsi/python/codex_generated.py --memory runs/learning --out runs/first
```

CPU 和 NPU 分别维护经验。需要手动复现实验时可以使用 [DSV4.1 分步工具](../.agents/skills/graph-rsi/references/device.md)。

[项目首页](../README.md) · [昇腾八卡部署与运行手册](../docs/graph-rsi.md) · [实验主循环](../graph_rsi/legacy/campaign.py) · [图改写](../graph_rsi/tools/graph/passes.py) · [测试用例](../tests/)

Graph RSI 的目标是**在训练量和数值对齐、每卡显存增幅受控的条件下，缩短一次参数更新的耗时**。它读取昇腾性能采样（prof），在 PyTorch FX 计算图上寻找可以改写的位置，组合自定义 Pass 和 HyperParallel 原生优化，再根据每次实验的结果安排下一次尝试。关闭 ACLGraph 时也能工作。

这里的 RSI 指递归自我改进。一次成功的改写会成为下一次改图的起点，一次失败也会改变下一次的选择。

| 方式 | 谁决定下一项改动 | 怎么开始 |
| --- | --- | --- |
| [Agent 自主编写 Python Pass](../docs/graph-rsi-python.md) | Codex 读取 prof 和整张联合图，编写并迭代 `rewrite(gm)`。上游控制器按配对的 CPU 训练步耗时晋级、复测并回写经验 | 用 `infra init --workload-py` 让当前 Agent 执行，或用 `infra run --codex` 自动调用 Codex CLI |
| [HyperInfraRSI 算子链实验](../docs/graph-rsi-hyperinfra.md) | 在一元算子和精度转换链内搜索，模拟性能与显存 | 准备 HyperParallel `6c7d546` 后，用 `infra run` 或 `infra init` 和 `infra step` |
| [Codex Agent + Skill](../docs/graph-rsi-agent.md) | Codex 查看采样和图结构，提出假设、编写新 Pass 并复盘 | 在仓库根目录使用 [`$graph-rsi`](../.agents/skills/graph-rsi/SKILL.md)，由 Codex 调用 `agent-init` 和 `agent-step` |
| 内置自动搜索 | [策略代码](../graph_rsi/legacy/policy.py) 根据热点和历史成绩组合已有规则 | 用下方的 `demo` 或 `run` 命令 |

Codex 工作在训练进程外。默认由当前会话提出改动，显式使用 `--codex` 时会调用本机 Codex CLI。源码模式需要 `--trust-python`，负载和 Pass 在本机有完整 Python 权限，应使用无凭据的隔离实验环境。其他模式仍只接收数据提案。

如果你想验证“上一次失败怎样改变下一次实验”，优先看 [HyperInfraRSI 离线实录](../docs/graph-rsi-hyperinfra.md)。它使用独立的控制器、实验目录和经验库。以下章节保留原有的 `agent-*`、`demo`、`run` 用法。

> 已验证 Ascend CSV 解析、真实 PyTorch CPU 联合图改写，以及模拟环境中的多轮搜索和回退。以下示例中的模拟数字和 CPU 耗时不能用来估算真机收益。八卡数据见[多 Agent 真机实验记录](../docs/graph-rsi-overlap-validation.md)。

## 让 Codex 根据结果决定下一轮

在 Codex 中打开 RSI 仓库根目录，直接给出任务。

> 使用 $graph-rsi 做一次离线演练，最多测试三个候选。从参数预取开始，根据显存和步时结果调整下一轮，最后解释每次取舍。

若当前会话没有显示 Skill，可让 Codex 读取 `.agents/skills/graph-rsi/SKILL.md` 后执行。打开 [三次实验实录与使用指南](../docs/graph-rsi-agent.md) 查看提案示例、失败复盘和新 Pass 开发方式。

## 用内置策略跑两轮，看第二轮为什么变了

以下命令都从 **RSI 仓库根目录**运行。如果当前在 `graph_rsi/`，先执行 `cd ..`。模拟实验只需要 Python 3.10 或更高版本。

```bash
python -m graph_rsi demo --out runs/demo --cycles 2
```

先打开 `runs/demo/round-0001/report.md`，再打开 `runs/demo/round-0002/report.md`。模拟实验每轮前两次运行都是原图基线，`03-screen` 才是第一个候选。

下表摘自默认 [demo 模拟器](../graph_rsi/backends/simulation/demo.py) 在新目录下的两轮记录。模拟器预先设定了各项改动的收益和显存代价，方便检查系统能否做出预期决策。

| 记录 | 这一项试了什么 | 模拟步时 | 结果怎样影响后续实验 |
| --- | --- | ---: | --- |
| 第一轮 `01-base`、`02-base` | 两次运行相同的原始联合图 | 101.00 ms | 建立精度、时间和逐卡显存参照 |
| 第一轮 `03-screen` | 在更小的张量上做类型转换 | 99.99 ms | 有小幅改善，继续在它上面叠加优化 |
| 第一轮 `04-screen` | 再把通信等待移到独立计算后面 | 97.87 ms | 继续测试这个组合 |
| 第一轮 `05-screen` | 单独消除重复索引 | 98.47 ms | 单项有效，慢于 `04-screen` 的组合 |
| 第一轮 `06-screen` | 在 `04-screen` 上再消除重复索引 | 95.34 ms | 成为下一次改写的起点 |
| 第一轮 `07-screen` | 再启用原生梯度归约重叠 | **92.01 ms** | 每卡额外峰值约 328 MiB，两组复测都通过 |
| 第一轮 `08-screen` | 单独后移通信等待 | 98.88 ms | 单项有效，保留当前最快组合 |
| 第一轮 `09-screen` | 单独打开 0.25 GiB 预算的参数预取 | 95.95 ms | 第 0 卡多用 1,536 MiB，淘汰并收紧搜索范围 |
| 第一轮 `10-screen` | 缩小重复索引的匹配范围 | 98.47 ms | 超显存的反馈在本轮就已生效，范围从 20 缩到 10 |
| 第二轮 `03-screen` | 优先复查上轮通过复测的四项组合 | **92.01 ms** | 验证上轮结果能否重现，再探索其他方向 |
| 第二轮 `10-screen` | 再试参数预取，预算从 0.25 调到 0 GiB | 95.95 ms | 这次显存合格，但四项组合仍然更快 |

第一轮到第 5 个候选才找到这个组合，第二轮第 1 个候选就复查了它。两轮都跑完了 8 次初筛。**这说明经验改变了尝试顺序，尚不能据此声称节省了总卡时。**

想检查它是否真的继承了经验，可以对照第一轮的 `policy-out.json`、第二轮的 `policy-in.json` 和第二轮的 `03-screen/request.json`。前两份文件里的 `champion` 是复测通过的配置，`tight` 表示是否需要收紧显存预算。第三份文件的 `spec` 就是这次实际跑的配置。

## 从 prof 到一次完整实验

```mermaid
flowchart TD
    A["采集本轮 prof 或读取指定 CSV"] --> B["原图跑两次，记录基线和 FX 改写机会"]
    B --> C["结合热点、图结构和历史记录选择候选"]
    C --> D["启动独立训练任务并收集各卡结果"]
    D --> E{"改动生效、数值对齐、显存合格？"}
    E -->|"否"| F["记录未命中、超限或失败原因"]
    E -->|"是"| G["比较步时，扫描更快的图还能改哪里"]
    F --> H{"还能继续初筛？"}
    G --> H
    H -->|"是"| C
    H -->|"否"| I{"有超过门槛的候选？"}
    I -->|"有"| J["原图和候选交错复测两组"]
    I -->|"无"| K["保留原图或通过复测的方案，保存经验"]
    J --> K
    K -->|"下一轮"| A
```

### 1. 用 prof 确定优先看哪里

```bash
python -m graph_rsi inspect --prof /data/ASCEND_PROFILER_OUTPUT --out runs/inspect
```

`inspect` 只读性能数据，生成改写规则还需要实际的 FX 图。请选择单次、单卡的导出目录。[tools/profiler/profile.py](../graph_rsi/tools/profiler/profile.py) 优先读 `op_statistic.csv`，缺少汇总表时逐行统计 `kernel_details.csv`，避免重复计算。输出写入 `runs/inspect/inspection.json`。

| 信号 | 分母 | 会优先检查什么 |
| --- | --- | --- |
| GatherV3、Cast 等算子的耗时占比 | 所有计算核的累计耗时 | 索引和类型转换是否重复，能否减少转换的数据量 |
| 未被计算覆盖的通信时间占比 | `step_trace_time.csv` 中各步的 Stage 总时间 | 等待位置、参数预取、梯度归约与通信分桶 |

这两个比例不能相加。缺少步时表时，通信占比记为未知。一个 GatherV3 热点也可能来自多种上层操作，必须在当前 FX 图上确认是否真的存在重复索引。

### 2. 在 HyperParallel 的哪一步改图

适配版本的图训练入口是 `TextTrainer → BaseTrainer → GraphCompiler → PassPipeline`。FX 图把前向和反向的计算表示成有依赖关系的节点。Pass 就是遍历这些节点，并按一定条件改写它们的程序。

[backends/npu/worker.py](../graph_rsi/backends/npu/worker.py) 在单次训练进程内临时包装 [上游 PassPipeline](https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/passes/pipeline.py) 的构建过程。运行顺序如下。

```text
联合图 → 激活重算 → FSDP 分片 → 通信分桶与重叠调度
      → ProfilePass（本项目）→ 可选的 ACLGraph 录制 → 执行训练
```

选在这里，既能看到分片后插入的通信节点，又能在图录制前调整执行顺序。即使基线没有自定义规则，`ProfilePass` 也会扫描可优化的位置。每个真机候选都重新启动一组 `torchrun` 进程，重新构建模型与图，不在上次已经分片的模型上再次编译。

### 3. 从实际图结构生成改写规则

[tools/graph/passes.py](../graph_rsi/tools/graph/passes.py) 实现四类基础变换，还能调用[已注册的扩展](../graph_rsi/legacy/generated_passes/)。[legacy/policy.py](../graph_rsi/legacy/policy.py) 中的 `designs()` 将热点和实际可改写位置配对，选择目标算子、匹配范围和计算链。

| 规则 | 图上发生的变化 | 什么时候放弃 |
| --- | --- | --- |
| `reuse` | 让后续计算复用之前相同的纯算子结果，删除重复节点 | 输入节点、参数或重载不同，结果直接输出，可能有别名或写入风险 |
| `chain` | 沿输入向前追溯，匹配最多四个节点组成的重复表达式，移除冗余分支的私有节点 | 计算来源不同，遇到副作用或跨过前向、反向、重计算的边界 |
| `sink` | 将 FSDP AllGather 或 ReduceScatter 的等待移到独立计算后，保持通信发起顺序 | 遇到第一个消费者、其他通信、写操作、未知操作或阶段边界 |
| `commute` | 交换相邻的第 0 维索引与浮点类型转换，让更少的元素参与转换 | 形状或布局无法确认、中间结果有其他用户，或中间张量字节数没有减少 |
| [`inverse_transpose`](../graph_rsi/legacy/generated_passes/inverse_transpose.py) | 消除相邻且互逆的两个转置视图，让后续纯计算直接读原输入 | 视图共享或逃逸，元数据、阶段、轴或步长不符合要求 |

以两个分支重复执行 `Cast → Gather` 为例。直接比较两个索引节点时，它们的输入分别来自两次类型转换。`chain` 会继续向前检查，确认两条路径中的 `x` 和 `ids` 都指向同一个来源。

```python
# 改写前
a = x.float().index_select(0, ids)
b = x.float().index_select(0, ids)
out = a * scale + b

# 满足复用条件时，改写后的等价计算
a = x.float().index_select(0, ids)
out = a * scale + a
```

假设 Gather 占计算核总耗时的 29%，系统可能生成下面这条指令。

```json
{
  "kind": "chain",
  "op": "aten.index_select.default",
  "pattern": ["aten._to_copy.default", "aten.index_select.default"],
  "span": 19
}
```

这里的 19 来自初始启发式 `ceil(64 × 0.29)`，表示两个候选末端节点在图中最多相隔多少个位置。对 `sink`，`span` 限制能跨过的计算节点数。对 `commute`，它限制改写位置的数量。

执行时还会重新检查等价条件。若两份索引来自不同的输入，即使某次运行的值完全相同，也不能合并。[正反例测试](../tests/test_passes.py) 覆盖了这个情况。每条规则执行后都会检查图的合法性，有实际改动时才重新编译。`rank-*.json` 中的 `audit` 保存前后图摘要、各规则命中次数、前 128 条改动和剩余机会。

### 4. 用实验结果选择下一次尝试

[搜索策略](../graph_rsi/legacy/policy.py) 既能从原图试单项，也能在当前最快的合格图上继续叠加，最多组合四个优化特征。除自定义改写外，还会尝试原生参数预取、梯度归约重叠、通信分桶和 ACLGraph 回放。初筛后会立即更新记录。

- **跑得更快**。按 `1 − 候选步时 ÷ 基线步时` 记分。用于搜索的分数限在 −20% 到 +20%，同一配置连续成功时，新旧分数各占一半。报告保留完整实测值。
- **显存超限**。记录失败，后续参数预取优先尝试 0 或 0.0625 GiB，复用和重复链的匹配距离通常减半。预取预算只限制提前取回的参数量，仍要实测整卡峰值。
- **规则没有命中**。跳过完全相同的失败配置，尝试放宽该类规则的搜索范围。某个改动没有真正执行，不能靠计时波动获得加分。
- **出现更好的图**。扫描改写后新出现的机会。排序时综合热点、历史成绩和未尝试过的方向，定期降低叠加方案的优先级，给单项实验留出机会。
- **复测失败**。覆盖初筛的高分，撤回本轮推荐。连续两次 `invalid` 会停止初筛。`memory` 和 `no_effect` 单独记录。

若要比较固定顺序，可以另开目录运行 `python -m graph_rsi demo --out runs/fixed --cycles 2 --fixed`。固定组不学习历史，也不叠加多项优化。它与默认组的差异同时包含了组合搜索和经验复用的影响。

## 什么样的方案能通过验收

[验收器](../graph_rsi/experiment/judge.py) 与[搜索循环](../graph_rsi/legacy/campaign.py)分开。搜索策略可以改变候选，不能在实验中途自行降低通过门槛。

| 检查 | 默认规则 |
| --- | --- |
| 工作量和数值 | 每卡每步核对输入摘要、有效词元数、损失、梯度范数及更新后的参数抽样。允许的绝对差为 `1e-5 + 1e-4 × abs(参考值)` |
| 改动确实执行 | 检查实际配置和各卡的图改写记录。开启静态回放时，预热后每一步都要有回放且不能重新录制 |
| 显存 | 包含预热和编译，逐卡分别比较已分配与预留峰值。相对对应基线的增加同时不得超过 **3% 和 1,024 MiB** |
| 稳态步时 | 每次训练 30 步。对每一步取最慢卡耗时，再对第 9–30 步取中位数 |
| 最终复测 | 连续做两组“原图 → 候选 → 候选 → 原图”。两组稳态步时降幅都要严格超过 2% 和观测到的最大成对基线波动，且每组 30 步累计耗时都要下降 |

例如，某张卡的基线是 20 GiB，增加 0.8 GiB 已经达到 4%，会被拒绝。若基线是 60 GiB，增加 1.1 GiB 虽然低于 3%，也会触发绝对上限。任何一张卡超限都不能通过。

真机显存取自 PyTorch NPU 分配器，部分通信库和驱动的额外分配可能没有计入。30 步参数抽样也无法替代完整训练的收敛验证。

## 从模拟切换到真实实验

### 用 CPU 看一次真正的图改写

安装 PyTorch 后运行以下命令。CPU 示例使用 `make_fx` 构建一张包含损失和权重梯度的合成联合图。

```bash
python -m graph_rsi cpu --out runs/cpu --repeat 80
python -m unittest discover -s tests -v
```

打开 `runs/cpu/cpu.json`，对照 `code.baseline` 与 `code.candidate`。默认示例会把 `index_select_1` 的用户改接到 `index_select`。`audit.edits` 记录删除位置。`loss_equal`、`grad_equal` 表示两组输入下，原图和改写图的损失与完整权重梯度均和原生 PyTorch 计算逐元素一致。耗时来自预热后的 80 对交替测量，结果会随机器负载而变化。

### 用昇腾八卡验证训练收益

当前适配 [HyperParallel 1cf4686 的 DSV4.1 配方](https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/examples/dsv41_graph/train_deepseek_v41_graph_fsdp_tp_ep.yaml)。先按[运行手册](../docs/graph-rsi.md)准备单机 Linux 八卡作业、干净的源码目录、模型、分词器、数据和 Engram 资源，设置 `HP_ROOT` 等环境变量。控制器会自行启动 `torchrun`。

```bash
python -m graph_rsi check --repo "$HP_ROOT" --out runs/train
python -m graph_rsi run --repo "$HP_ROOT" --out runs/train --cycles 2
```

未指定 `--prof` 时，每轮单独启动采样任务，首轮采原图，后续有已验收方案就采该方案。只在第 0 卡采第 9、10 步。采样期间关闭额外的计时屏障和参数抽样，正式计时关闭 profiler。传入 `--prof /data/ASCEND_PROFILER_OUTPUT` 可以让各轮共用一份外部采样。

默认每轮最多启动 1 次采样、2 次基线、8 次初筛和 8 次复测。单次任务上限 1,800 秒，每轮预算 14,400 秒。需要更严的显存限制时可在新目录使用 `--memory-slack 0.01 --memory-mib 512`。工具不会自动替换生产配置。

如果第二轮的 `decision.json` 标记为 `accepted`，可以在独立的八卡作业中复测该配置。

```bash
python -m graph_rsi verify --repo "$HP_ROOT" --decision runs/train/round-0002/decision.json --out runs/verify
```

`verify` 仅接收已通过验收的真机方案。它会重新测量基线并做两组交错复测。显存上限和最低收益逐项取原实验与默认门槛中更严格的值。

## 从结果追到源码

| 想查的问题 | 在实验目录中查看 | 对应实现 |
| --- | --- | --- |
| 这一轮最终推荐了什么 | `round-*/report.md`、`decision.json` | [报告](../graph_rsi/legacy/report.py) · [复测](../graph_rsi/legacy/campaign.py) |
| 为什么先试这个方向 | `round-*/profile.json`、`designs.json`、`trials.jsonl` | [采样解析](../graph_rsi/tools/profiler/profile.py) · [排序与学习](../graph_rsi/legacy/policy.py) |
| 具体改了哪些节点 | 每次任务的 `request.json`、`rank-*.json` 中的 `audit` | [训练接入](../graph_rsi/backends/npu/worker.py) · [改写](../graph_rsi/tools/graph/passes.py) |
| 哪一步、哪张卡没过 | 每次任务的 `result.json`、`rank-*.json`、真机 `train.log` | [验收](../graph_rsi/experiment/judge.py) · [八卡启动器](../graph_rsi/backends/npu/ascend.py) |
| 下一轮继承了什么 | `round-*/policy-in.json`、`policy-out.json` 和根目录 `state.json` | [实验主循环](../graph_rsi/legacy/campaign.py) |
| 模拟和 CPU 分别做了什么 | `decision.json` 的 `simulation` 标记、`cpu.json` | [模拟器](../graph_rsi/backends/simulation/demo.py) · [CPU 基准](../graph_rsi/legacy/cpu.py) |

在同一输出目录再次执行 `demo` 或 `run` 会追加轮次。代码、环境、输入、外部采样或验收门槛有变时，请使用新目录。`manifest.json`、启动参数、原始 prof 和训练日志可能包含本机路径或任务数据，应留在实验环境中。
