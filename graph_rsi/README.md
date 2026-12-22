# Graph RSI · HyperParallel 静态图训练优化

**多 Agent 快速入口**　[架构、七个角色与权限](../README.md#graph-rsi-多-agent-如何改进训练图) · [API 配置与隔离](../docs/graph-rsi-api-multi.md) · [生成 Python Pass 和复盘](../docs/graph-rsi-pass-author.md) · [两轮离线证据](../examples/hyperinfrarsi/python/offline/evidence.json)

[各个 Agent 怎么做决定](#各个-agent-怎么做决定) · [八卡实验如何循环](#八卡实验如何循环) · [CPU 怎么学会新的分析方法](#cpu-怎么学会新的分析方法)

**[自主 NPU 实验](../docs/graph-rsi-autonomous.md)**　使用 `api-multi --autonomous-pass`，由 Agent 查 Prof、读训练版本的 HyperParallel 源码，自主选择调用上游 Pass 或编写 FX 变换。该模式禁止复用 RSI 仓库的 Pass，逐轮保留来源和复验证据。

从仓库根目录运行下面的命令，无需模型密钥或加速卡。模拟实验展示一次显存超限怎样改变下一轮提案。

```sh
python -m graph_rsi api-multi --out runs/team-demo --max-rounds 4
```

在可信隔离环境中配置好 `HP_ROOT` 和 CPU 训练依赖后，可让 Graph Agent 根据真实采样提交 `rewrite(gm)`。此 CPU 模式只有 Graph 角色能提交图改写源码。通过审查后，Python 训练进程以当前用户的权限执行，独立检查图结构、梯度、更新、分配量和步时。

```sh
python -m graph_rsi api-multi --write-pass --trust-python --workload-py examples/hyperinfrarsi/python/concat_readout.py --out runs/team-cat --max-rounds 3
```

上述命令默认使用离线决策程序，所有训练都在本机完成。可以按[模型配置](../docs/graph-rsi-api-multi.md)使用在线后端。在线请求可能产生费用，请先确认授权数据可发送。

<details>
<summary>使用在线模型运行 CPU 实验，并为后续实验保存经验</summary>

`api-multi` 将诊断、规划、代码开发、审查和复盘分配给独立会话。模型根据采样与失败证据写代码，Python 负责采集、执行、数值检查、计时和版本保留。两次运行指定相同的可信 `--memory` 目录，就能在匹配的环境中召回经验和重新验证历史 Pass。

下面使用本地 CPU 训练和在线模型。先在**运行控制器的机器**上配置 `OPENAI_API_KEY` 和 `HP_ROOT`。生成的 Python 以本机用户权限运行，需要可信的隔离环境。使用新输出目录，API 调用会产生费用。

```sh
python -m graph_rsi api-multi --backend openai --model gpt-6.3-astra --write-pass --trust-python --workload-py examples/hyperinfrarsi/python/concat_readout.py --memory runs/cpu-bank --out runs/cpu-01 --max-rounds 4
```

</details>

## 各个 Agent 怎么做决定

**Python 负责安排下一步，Agent 根据当时的证据提出判断。** 例如通信与计算同时执行的时间增加了，最慢卡却没有更早完成。Profiler 要查延迟转移到了哪里，Planner 决定是否再试，只有实验控制器能把候选改成下一轮的父版。这里的父版指本轮开始时保留的训练图和 Pass 组合。

| 模式 | 可用角色 | 循环入口 |
|---|---|---|
| `api-multi` 配置模拟 | 七个角色，开发者从已有选项选一项 | [runner.py](multi/runner.py) |
| `--write-pass` 本地 CPU | Profiler、Planner、Graph、Reviewer、Reflection，只有 Graph 提交图代码 | [author.py](multi/author.py) |
| CPU 再加 `--investigate-prof` | 同五个角色，Profiler 可查询数据、写受限分析脚本 | [分析控制器](multi/analysis/__init__.py) |
| `--npu` 八卡训练 | 七个角色，Planner 每轮选 Comm、Graph、Memory 中的一个开发者 | [device.py](multi/device.py) |

### 模型收到哪些提示

[Team 初始化](multi/runner.py)按模式读取对应角色的 Markdown。每个角色拥有独立会话，模型每次看到固定角色指令、自己最近三次已校验的结果、本次允许查看的数据和提交格式。Profiler 在调查中还能看到本轮查询记录。其他角色仅收到控制器明确交接的内容。API 密钥可共用或分开，证据和工具的访问由框架控制。

[API 后端](multi/client.py)将角色文本放入 `instructions`，通过 `read_<角色>` 读取本轮证据，再用 `submit_<角色>` 提交结构化结果。[Codex 后端](multi/codex_backend.py)由本地代理完成读写，把同一角色文本、证据与输出格式传给临时会话。[离线后端](multi/offline.py)使用确定性的 Python 决策程序，不调用大模型。离线模式能验证工具调用和反馈路径，无法证明模型遵守提示词。

下表以八卡模式为例。点击角色名查看实际提示词，点击最后一列查看本地模式的指令。开发角色共享代码规范，各自检查不同的风险。

| 角色和 NPU 提示词 | 这次需要回答什么 | 要交给控制器的结果 | 本地提示词 |
|---|---|---|---|
| [Profiler](multi/skills/npu/profiler.md) | 每一步谁最慢？关键等待发生在哪？新候选把开销转移到哪里了？ | 父版的发现、机会、风险、否证条件，或候选的瓶颈变化、反证与下一次实验建议 | [摘要](multi/skills/profiler/SKILL.md) · [多轮调查](multi/skills/profiler-investigation/SKILL.md) |
| [Planner](multi/skills/npu/planner.md) | 上次的预测成立吗？剩余预算下哪个假设值得测试？ | 一个开发者、真实 FX 节点名和选择依据。允许时选择修订 `refine` 或换方案 `new` | [规划](multi/skills/planner/SKILL.md) |
| [Graph](multi/skills/npu/graph.md) | 输入、计算和梯度是否等价？哪些重复工作可以安全消除？ | 一层图改写或调度代码、证据、原理和推翻假设的条件 | [图改写](multi/skills/graph/SKILL.md) |
| [Comm](multi/skills/npu/comm.md) | 通信输入何时就绪？首个消费者是谁？能否保持各卡通信顺序？ | 一层通信相关改动，说明实际等待和额外显存风险 | [通信模拟](multi/skills/comm/SKILL.md) |
| [Memory](multi/skills/npu/memory.md) | 哪些张量同时存活？什么时候可以释放？哪张卡的峰值会增加？ | 一层存储相关改动，区分分析估算和逐卡实测峰值 | [显存模拟](multi/skills/memory/SKILL.md) |
| [Reviewer](multi/skills/npu/reviewer.md) | 实现有源码依据吗？会破坏别名、同步、梯度或训练量吗？ | `approve` 只允许送测，`reject` 要给出具体原因 | [审查](multi/skills/reviewer/SKILL.md) |
| [Reflection](multi/skills/npu/reflection.md) | 哪个预测成立了？哪些代价仍未解释？ | 写入 `trigger`、`mechanism`、`claim`、`limits`，记录适用条件、机制、实测结论和边界 | [复盘](multi/skills/reflection/SKILL.md) |

### 八卡实验如何循环

下图展示启用候选分析时的路径。[`_DeviceLoop.run()`](multi/device.py) 反复读取 `next_action`。[持续实验控制器](npu_continuous.py)根据父版、待复验的候选、预算和未归档的结果决定下一步。[父版诊断](prof_lead.py)和[候选诊断](multi/candidate_review.py)在需要分析时插入对应任务。

```mermaid
flowchart TD
    A["测原图，需要时重新验证历史父版"] --> B["采集父版 prof 和 FX 图"]
    B --> C["Profiler 查最慢卡和关键依赖"]
    C --> D["Planner 选一个节点、假设和开发者"]
    D --> E["Graph、Comm 或 Memory 提交一层改动"]
    E --> F{"代码检查与独立审查"}
    F -->|拒绝且仍有预算| D
    F -->|允许送测| G["无采样训练初筛，合规候选另行采样"]
    G --> H["Profiler 比较候选与实际父版，指出收益和反证"]
    H --> I{"初筛结果"}
    I -->|通过| J["父版与候选交替独立复验"]
    I -->|失败| K["保留父版"]
    J -->|未通过| K
    J -->|通过| L["候选成为新父版"]
    K --> M["Reflection 记录证据及适用边界"]
    L --> M
    M -->|父版没变，继续探索| D
    M -->|父版已变，重新定位瓶颈| B
    M -->|预算用完或满足停止条件| N["归档结果"]
```

1. **从实际父版出发。** 初次测原图。有历史最佳组合时先在当前环境重跑。父版没有改变时可以复用它的采样。晋级后重新采集。候选和父版要使用同一配置比较。
2. **按证据开发。** 新任务加 `--autonomous-pass` 会启用候选采样。开发者可用 [源码查询工具](multi/research.py) 进行最多三轮调查，每轮一至六个只读请求，查看目录、搜索、阅读具体源码或查询 FX。提交时要引用实际读取的文件和行号。可以直接调用经核实的 HyperParallel 上游 Pass，或独立实现 `rewrite(gm)`。直接调用要读到类定义和 `run` 方法体，只允许受限的配置与调用形式。自主模式禁止复制 RSI 示例，历史父版同样受检查。
3. **分开看解释与裁决。** `--profile-candidates` 对符合条件的候选增加独立采样。Profiler 可以建议继续修订、换方向、送复验或补证据。实际验收看无采样的训练步时、总耗时、训练数值及逐卡显存。初筛 `keep` 还要经过独立复验，只有 `accepted` 才晋级。
4. **把失败送回下一轮。** Planner 能看到最近的实验、候选对比、未通过原因和剩余预算。修订时，开发者从同一个父版替换失败层，针对一个关键原因作改动。新的假设可以换节点或开发者。达到有效测量次数、总轮数、时间或连续失败上限时，控制器停止继续提出候选。设备阻塞和证据缺失也可能中止实验。

**用三轮真实记录看反馈。** [历史八卡实验](../docs/graph-rsi-overlap-validation.md)启用了候选分析，未启用后续新增的自主源码调查。父版为 1526.588 ms/步，入围要求为步时改善超过 0.5%。第二轮掩盖率继续上升，整步改善反而缩小，Planner 因而在第三轮换了方向。三次都没有晋级。

| 轮次 | 唯一变化或待检验方案 | 通信计算掩盖率变化 | 相对父版步时改善 | 下一步 |
|---|---|---:|---:|---|
| 1 | 提前发起 ReduceScatter | +5.929 个百分点 | +0.451% | Profiler 建议 `refine`，Planner 继续同一方向 |
| 2 | 将调度深度从 1 改为 2 | +6.542 个百分点 | +0.359% | Profiler 建议 `pivot`，Planner 选择 AllGather |
| 3 | 多组参数预取 | +4.824 个百分点 | −0.090% | 单卡预留显存最大增长 6.15%，保留父版并归档 |

### CPU 怎么学会新的分析方法

在上面的 CPU 命令加 `--investigate-prof --analysis-skills runs/analysis-bank`。Profiler 按需查表和 FX 依赖，提交受限的 `score(row, events)`。脚本若给没有图映射的算子打正分，控制器会返回错误。Profiler 可以根据错误重写公式。默认每次调查最多 12 步。脚本通过反例检查、核对目标并申请保存后，还要由 Graph Agent 在对应节点上验证一次真实改写。

只有候选和复测都满足数值、分配量、步时等条件，目标算子调用次数减少且复现，框架才生成 `SKILL.md`、`scripts/score.py` 和 `receipt.json`。下一次任务共享该目录即可重新评估方法。基础角色指令保持固定。八卡模式使用候选诊断及 `--memory` 经验库，当前没有自动写入这一类分析 Skill。

[两次 CPU 复现命令与脚本原文](../docs/graph-rsi-profiler-loop.md) · [API 与 Codex 配置](../docs/graph-rsi-api-multi.md) · [八卡启动和实验设计](../docs/graph-rsi-overlap-design.md) · [CPU 在线模型实验记录](../docs/graph-rsi-multi-validation.md)

### 如何追踪一次改稿

- 模拟和 CPU 任务先看 `summary.json`。将 `sessions/reflection/0001.json` 与 `sessions/planner/0002.json` 对照，检查建议和下一轮决定。CPU 多轮调查另有 `investigations/0001/step-*.json` 和 `feedback.json`。
- 八卡任务先看 `campaign.json` 的实验编号，再对照 `api-*/sessions/<角色>/<调用编号>.json` 中的证据和提交。调用编号与实验编号各自计数。候选分析保存为 `candidate-diagnosis-<实验编号>.json`，汇总见 `overlap-report.md`。原始 Prof、日志和训练数据只保留在实验环境。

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

[项目首页](../README.md) · [昇腾八卡部署与运行手册](../docs/graph-rsi.md) · [实验主循环](loop.py) · [图改写](passes.py) · [测试用例](../tests/)

Graph RSI 的目标是**在训练量和数值对齐、每卡显存增幅受控的条件下，缩短一次参数更新的耗时**。它读取昇腾性能采样（prof），在 PyTorch FX 计算图上寻找可以改写的位置，组合自定义 Pass 和 HyperParallel 原生优化，再根据每次实验的结果安排下一次尝试。关闭 ACLGraph 时也能工作。

这里的 RSI 指递归自我改进。一次成功的改写会成为下一次改图的起点，一次失败也会改变下一次的选择。

| 方式 | 谁决定下一项改动 | 怎么开始 |
| --- | --- | --- |
| [Agent 自主编写 Python Pass](../docs/graph-rsi-python.md) | Codex 读取 prof 和整张联合图，编写并迭代 `rewrite(gm)`。上游控制器按配对的 CPU 训练步耗时晋级、复测并回写经验 | 用 `infra init --workload-py` 让当前 Agent 执行，或用 `infra run --codex` 自动调用 Codex CLI |
| [HyperInfraRSI 算子链实验](../docs/graph-rsi-hyperinfra.md) | 在一元算子和精度转换链内搜索，模拟性能与显存 | 准备 HyperParallel `6c7d546` 后，用 `infra run` 或 `infra init` 和 `infra step` |
| [Codex Agent + Skill](../docs/graph-rsi-agent.md) | Codex 查看采样和图结构，提出假设、编写新 Pass 并复盘 | 在仓库根目录使用 [`$graph-rsi`](../.agents/skills/graph-rsi/SKILL.md)，由 Codex 调用 `agent-init` 和 `agent-step` |
| 内置自动搜索 | [策略代码](policy.py) 根据热点和历史成绩组合已有规则 | 用下方的 `demo` 或 `run` 命令 |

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

下表摘自默认 [demo 模拟器](demo.py) 在新目录下的两轮记录。模拟器预先设定了各项改动的收益和显存代价，方便检查系统能否做出预期决策。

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

`inspect` 只读性能数据，生成改写规则还需要实际的 FX 图。请选择单次、单卡的导出目录。[profile.py](profile.py) 优先读 `op_statistic.csv`，缺少汇总表时逐行统计 `kernel_details.csv`，避免重复计算。输出写入 `runs/inspect/inspection.json`。

| 信号 | 分母 | 会优先检查什么 |
| --- | --- | --- |
| GatherV3、Cast 等算子的耗时占比 | 所有计算核的累计耗时 | 索引和类型转换是否重复，能否减少转换的数据量 |
| 未被计算覆盖的通信时间占比 | `step_trace_time.csv` 中各步的 Stage 总时间 | 等待位置、参数预取、梯度归约与通信分桶 |

这两个比例不能相加。缺少步时表时，通信占比记为未知。一个 GatherV3 热点也可能来自多种上层操作，必须在当前 FX 图上确认是否真的存在重复索引。

### 2. 在 HyperParallel 的哪一步改图

适配版本的图训练入口是 `TextTrainer → BaseTrainer → GraphCompiler → PassPipeline`。FX 图把前向和反向的计算表示成有依赖关系的节点。Pass 就是遍历这些节点，并按一定条件改写它们的程序。

[worker.py](worker.py) 在单次训练进程内临时包装 [上游 PassPipeline](https://github.com/mindspore-ai/hyper-parallel/blob/1cf468691e80dee6249afee2f3851b59c071d8ac/hyper_parallel/compile/passes/pipeline.py) 的构建过程。运行顺序如下。

```text
联合图 → 激活重算 → FSDP 分片 → 通信分桶与重叠调度
      → ProfilePass（本项目）→ 可选的 ACLGraph 录制 → 执行训练
```

选在这里，既能看到分片后插入的通信节点，又能在图录制前调整执行顺序。即使基线没有自定义规则，`ProfilePass` 也会扫描可优化的位置。每个真机候选都重新启动一组 `torchrun` 进程，重新构建模型与图，不在上次已经分片的模型上再次编译。

### 3. 从实际图结构生成改写规则

[passes.py](passes.py) 实现四类基础变换，还能调用[已注册的扩展](generated_passes/)。[policy.py](policy.py) 中的 `designs()` 将热点和实际可改写位置配对，选择目标算子、匹配范围和计算链。

| 规则 | 图上发生的变化 | 什么时候放弃 |
| --- | --- | --- |
| `reuse` | 让后续计算复用之前相同的纯算子结果，删除重复节点 | 输入节点、参数或重载不同，结果直接输出，可能有别名或写入风险 |
| `chain` | 沿输入向前追溯，匹配最多四个节点组成的重复表达式，移除冗余分支的私有节点 | 计算来源不同，遇到副作用或跨过前向、反向、重计算的边界 |
| `sink` | 将 FSDP AllGather 或 ReduceScatter 的等待移到独立计算后，保持通信发起顺序 | 遇到第一个消费者、其他通信、写操作、未知操作或阶段边界 |
| `commute` | 交换相邻的第 0 维索引与浮点类型转换，让更少的元素参与转换 | 形状或布局无法确认、中间结果有其他用户，或中间张量字节数没有减少 |
| [`inverse_transpose`](generated_passes/inverse_transpose.py) | 消除相邻且互逆的两个转置视图，让后续纯计算直接读原输入 | 视图共享或逃逸，元数据、阶段、轴或步长不符合要求 |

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

[搜索策略](policy.py) 既能从原图试单项，也能在当前最快的合格图上继续叠加，最多组合四个优化特征。除自定义改写外，还会尝试原生参数预取、梯度归约重叠、通信分桶和 ACLGraph 回放。初筛后会立即更新记录。

- **跑得更快**。按 `1 − 候选步时 ÷ 基线步时` 记分。用于搜索的分数限在 −20% 到 +20%，同一配置连续成功时，新旧分数各占一半。报告保留完整实测值。
- **显存超限**。记录失败，后续参数预取优先尝试 0 或 0.0625 GiB，复用和重复链的匹配距离通常减半。预取预算只限制提前取回的参数量，仍要实测整卡峰值。
- **规则没有命中**。跳过完全相同的失败配置，尝试放宽该类规则的搜索范围。某个改动没有真正执行，不能靠计时波动获得加分。
- **出现更好的图**。扫描改写后新出现的机会。排序时综合热点、历史成绩和未尝试过的方向，定期降低叠加方案的优先级，给单项实验留出机会。
- **复测失败**。覆盖初筛的高分，撤回本轮推荐。连续两次 `invalid` 会停止初筛。`memory` 和 `no_effect` 单独记录。

若要比较固定顺序，可以另开目录运行 `python -m graph_rsi demo --out runs/fixed --cycles 2 --fixed`。固定组不学习历史，也不叠加多项优化。它与默认组的差异同时包含了组合搜索和经验复用的影响。

## 什么样的方案能通过验收

[验收器](judge.py) 与[搜索循环](loop.py)分开。搜索策略可以改变候选，不能在实验中途自行降低通过门槛。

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
| 这一轮最终推荐了什么 | `round-*/report.md`、`decision.json` | [报告](report.py) · [复测](loop.py) |
| 为什么先试这个方向 | `round-*/profile.json`、`designs.json`、`trials.jsonl` | [采样解析](profile.py) · [排序与学习](policy.py) |
| 具体改了哪些节点 | 每次任务的 `request.json`、`rank-*.json` 中的 `audit` | [训练接入](worker.py) · [改写](passes.py) |
| 哪一步、哪张卡没过 | 每次任务的 `result.json`、`rank-*.json`、真机 `train.log` | [验收](judge.py) · [八卡启动器](ascend.py) |
| 下一轮继承了什么 | `round-*/policy-in.json`、`policy-out.json` 和根目录 `state.json` | [实验主循环](loop.py) |
| 模拟和 CPU 分别做了什么 | `decision.json` 的 `simulation` 标记、`cpu.json` | [模拟器](demo.py) · [CPU 基准](cpu.py) |

在同一输出目录再次执行 `demo` 或 `run` 会追加轮次。代码、环境、输入、外部采样或验收门槛有变时，请使用新目录。`manifest.json`、启动参数、原始 prof 和训练日志可能包含本机路径或任务数据，应留在实验环境中。
