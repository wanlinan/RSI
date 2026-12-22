# Graph RSI · HyperParallel 静态图训练优化

读八卡自主实验，从 [controller.py](controller.py) 的 `Controller.run` 开始。它每次读取 `next_action`，把证据交给相应的角色或实验工具，再根据回执决定下一步。想跟着一轮失败看代码，打开[源码导读](../docs/graph-rsi-code-map.md)。

| 想了解什么 | 从这里开始 |
|---|---|
| 如何启动和恢复任务 | [命令入口](main.py) → [多 Agent 参数](agents/cli.py) → [八卡任务初始化](experiment/launch.py) |
| Agent 看见了哪些信息 | [会话与指令](agents/team.py) → [各角色的 Skill](agents/skills) → [工具权限](agents/server.py) |
| 怎么定位瓶颈并编写 Pass | [采样分析](tools/profiler) → [图依赖](tools/graph) → [查源码和核对来源](tools/research.py) |
| 何时送测、晋级或回退 | [实验状态](experiment/session.py) → [持续优化调度](experiment/scheduler.py) → [八卡复验](backends/npu/verify.py) |
| 失败经验和最优版本在哪里 | [经验库](memory/experience.py)、[历史最优](memory/best.py)、[候选修订](memory/refinement.py) |
| 如何不占用 NPU 试跑 | [模拟和 CPU 入口](agents/local.py) 分派[模拟](backends/simulation)和 [CPU 训练](backends/cpu) |

## 在 Linux 训练容器中直接启动

在已准备好 [DSV4.1 八卡环境](../docs/graph-rsi-autonomous.md#启动与续跑)的容器里，用运行控制器的账号登录 Codex CLI。容器里的 Python 进程会调度多个独立角色并直接启动训练任务，无需 SSH、Docker 客户端或另一台电脑。模型推理仍需联网。

以下命令会执行生成的 Python，并向模型发送选定的源码片段、图与采样摘要。仅在可信隔离的作业中使用。先进入仓库根目录，将示例路径和卡号换成实际分配的值。

```bash
codex login status
DSV41_RECIPE=/path/to/dsv41/recipe
NPU_DEVICES=0,1,2,3,4,5,6,7
RUN="runs/dsv41-$(date +%Y%m%d-%H%M%S)"
echo "$RUN"
python3 -m graph_rsi api-multi --backend codex --executor local \
  --devices "$NPU_DEVICES" --recipe "$DSV41_RECIPE" \
  --write-pass --trust-python --autonomous-pass --profile-memory \
  --memory runs/device-memory --out "$RUN" \
  --max-rounds 6 --measured-trials 3 --budget-s 7200 --wait-devices-s 90
```

`--backend codex` 选择决策模型的调用方式，`--executor local` 选择训练位置。`--autonomous-pass` 让 Agent 自行读 Prof、查 HyperParallel 源码、调用已核实的上游 Pass 或独立编写新 Pass。禁止复用 RSI 自带的 Pass。上例最多提交 6 个候选，以取得 3 个有效计时为目标。下次新实验复用同一个 `--memory`、换一个 `--out`，匹配的最优版本会先重测。第一次登录、续跑和排错见[启动指南](../docs/graph-rsi-autonomous.md#启动与续跑)。

## 离线模拟和 CPU 训练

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
| `api-multi` 配置模拟 | 七个角色，开发者从已有选项选一项 | [本地循环](agents/local.py) |
| `--write-pass` 本地 CPU | Profiler、Planner、Graph、Reviewer、Reflection，只有 Graph 提交图代码 | [CPU 源码循环](backends/cpu/authoring.py) |
| CPU 再加 `--investigate-prof` | 同五个角色，Profiler 可查询数据、写受限分析脚本 | [分析控制器](agents/analysis/__init__.py) |
| `--executor local` 容器内八卡训练，或用 `--npu` 连接远端 | 七个角色，Planner 每轮选 Comm、Graph、Memory 中的一个开发者 | [控制器](controller.py) |

可选的 [Accuracy 诊断](agents/accuracy)通过 `--investigate-accuracy` 启用，帮助定位数值失败。诊断结果不能更改验收结论。

### 模型收到哪些提示

[Team 初始化](agents/team.py)按模式读取对应角色的 Markdown。每个角色拥有独立会话，模型每次看到固定角色指令、自己最近三次已校验的结果、本次允许查看的数据和提交格式。Profiler 在调查中还能看到本轮查询记录。其他角色仅收到控制器明确交接的内容。API 密钥可共用或分开，证据和工具的访问由框架控制。

[API 后端](agents/client.py)将角色文本放入 `instructions`，通过 `read_<角色>` 读取本轮证据，再用 `submit_<角色>` 提交结构化结果。[Codex 后端](agents/codex_backend.py)由本地代理完成读写，把同一角色文本、证据与输出格式传给临时会话。[离线后端](agents/offline.py)使用确定性的 Python 决策程序，不调用大模型。离线模式能验证工具调用和反馈路径，无法证明模型遵守提示词。

下表以八卡模式为例。点击角色名查看角色指令。三个开发角色还会加载同一份[源码调查和提交要求](agents/skills/npu/developer.md)。最后一列是模拟和 CPU 模式的指令。

| 角色和 NPU 提示词 | 这次需要回答什么 | 要交给控制器的结果 | 模拟和 CPU 提示词 |
|---|---|---|---|
| [Profiler](agents/skills/npu/profiler.md) | 每一步谁最慢？关键等待发生在哪？新候选把开销转移到哪里了？ | 父版的发现、机会、风险、否证条件，或候选的瓶颈变化、反证与下一次实验建议 | [摘要](agents/skills/profiler/SKILL.md) · [多轮调查](agents/skills/profiler-investigation/SKILL.md) |
| [Planner](agents/skills/npu/planner.md) | 上次的预测成立吗？剩余预算下哪个假设值得测试？ | 一个开发者、真实 FX 节点名和选择依据。允许时选择修订 `refine` 或换方案 `new` | [规划](agents/skills/planner/SKILL.md) |
| [Graph](agents/skills/npu/graph.md) | 输入、计算和梯度是否等价？哪些重复工作可以安全消除？ | 一层图改写或调度代码、证据、原理和推翻假设的条件 | [图改写](agents/skills/graph/SKILL.md) |
| [Comm](agents/skills/npu/comm.md) | 通信输入何时就绪？首个消费者是谁？能否保持各卡通信顺序？ | 一层通信相关改动，说明实际等待和额外显存风险 | [通信模拟](agents/skills/comm/SKILL.md) |
| [Memory](agents/skills/npu/memory.md) | 哪些张量同时存活？什么时候可以释放？哪张卡的峰值会增加？ | 一层存储相关改动，区分分析估算和逐卡实测峰值 | [显存模拟](agents/skills/memory/SKILL.md) |
| [Reviewer](agents/skills/npu/reviewer.md) | 实现有源码依据吗？会破坏别名、同步、梯度或训练量吗？ | `approve` 只允许送测，`reject` 要给出具体原因 | [审查](agents/skills/reviewer/SKILL.md) |
| [Reflection](agents/skills/npu/reflection.md) | 哪个预测成立了？哪些代价仍未解释？ | 写入 `trigger`、`mechanism`、`claim`、`limits`，记录适用条件、机制、实测结论和边界 | [复盘](agents/skills/reflection/SKILL.md) |

### 八卡实验如何循环

下图展示启用候选分析时的路径。[`Controller.run()`](controller.py) 反复读取 `next_action`。[持续实验控制器](experiment/scheduler.py)根据父版、待复验的候选、预算和未归档的结果决定下一步。[父版诊断](experiment/profiling.py)和[候选诊断](experiment/candidate_review.py)在需要分析时插入对应任务。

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
2. **按证据开发。** 新任务加 `--autonomous-pass` 会启用候选采样。开发者可用 [源码查询工具](tools/research.py) 进行最多三轮调查，每轮一至六个只读请求，查看目录、搜索、阅读具体源码或查询 FX。提交时要引用实际读取的文件和行号。可以直接调用经核实的 HyperParallel 上游 Pass，或独立实现 `rewrite(gm)`。直接调用要读到类定义和 `run` 方法体，只允许受限的配置与调用形式。自主模式禁止复制 RSI 示例，历史父版同样受检查。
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

[两次 CPU 复现命令与脚本原文](../docs/graph-rsi-profiler-loop.md) · [API 与 Codex 配置](../docs/graph-rsi-api-multi.md) · [容器内八卡启动](../docs/graph-rsi-autonomous.md#启动与续跑) · [原 SSH 实验设计](../docs/graph-rsi-overlap-design.md) · [CPU 在线模型实验记录](../docs/graph-rsi-multi-validation.md)

### 如何追踪一次改稿

- 模拟和 CPU 任务先看 `summary.json`。将 `sessions/reflection/0001.json` 与 `sessions/planner/0002.json` 对照，检查建议和下一轮决定。CPU 多轮调查另有 `investigations/0001/step-*.json` 和 `feedback.json`。
- 八卡任务先看 `campaign.json` 的实验编号，再对照 `api-*/sessions/<角色>/<调用编号>.json` 中的证据和提交。调用编号与实验编号各自计数。候选分析保存为 `candidate-diagnosis-<实验编号>.json`，汇总见 `overlap-report.md`。原始 Prof、日志和训练数据只保留在实验环境。

## 八卡实验怎样验收

[默认参数与原图配置](experiment/contract.py)由执行程序和验收程序共用。[初筛](backends/npu/experiment.py)和[复验](backends/npu/verify.py)使用无采样训练结果。A 代表本轮对照，B 代表候选。复验跑两组 A → B → B → A，下面的要求必须同时满足。

- 数值与训练配置通过核对。默认每次训练 30 步，预热 8 步，绝对容差 1e-5，相对容差 1e-4。
- 两组的稳态步时改善都要严格超过设定门槛和对照波动，且总耗时都要下降。持续模式默认门槛为 0.5%，常规复验默认 2%。
- [显存检查](experiment/judge.py)逐卡比较已分配和预留峰值。每项增幅都不能超过 3%，增加量也不能超过 1024 MiB。
- 持续模式还与最初原图比较累计收益和显存。任何一组未通过，下一轮仍以原父版为起点。通信计算掩盖率用于解释结果，不能单独让候选晋级。

## 其他入口

[单会话、文件协议与内置策略](../docs/graph-rsi-other-modes.md)保留了旧命令和实验记录说明。[源码导读](../docs/graph-rsi-code-map.md#旧路径迁移)列出了模块迁移和回归验证方法。
