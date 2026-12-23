# Graph RSI 源码导读

想知道 **Agent 看了什么、为什么写出这段代码、上一轮失败如何影响下一轮**，从 [controller.py](../graph_rsi/controller.py) 的 `Controller.run` 开始。每次循环读取 `next_action`，完成一件事，再回来读状态。跟着这一条线就能看完 DSV4.1 八卡自主实验。运行方法见[自主 NPU 实验](graph-rsi-autonomous.md)。

下文的**父版**指本轮用于对照的版本，**候选**指在父版上提交的新改动。**Prof** 是单独采集的性能记录，用于解释耗时。训练提速以无采样实测为准。

## 第一遍只追一轮

```mermaid
flowchart TD
    A[原图或继承版重测] --> B[采集父版 Prof]
    B --> D[主会话自选 Prof、FX、源码和历史证据]
    D --> E[提交完整 Pass、范围和验证依据]
    E --> F[代码来源核验和 Reviewer 独立审查]
    F -->|驳回| D
    F -->|批准| R[需要调度回放时逐项核对声明范围]
    R -->|不符| D
    R -->|通过| G[真机初筛，另采候选 Prof]
    G --> H[主 Agent 对比候选与提交时的父版]
    H -->|初筛未通过| I[保持父版，记录经验]
    H -->|初筛通过| J[交替复验]
    J -->|未通过| I
    J -->|通过| K[更新父版，记录经验]
    I -->|有预算| D
    K -->|有预算| B
```

| 阅读顺序 | 重点看什么 |
|---|---|
| 1. [controller.py](../graph_rsi/controller.py) | `run` 按实验状态处理回执、训练和复验。持续版的查询和提交协议见 [persistent.py](../graph_rsi/agents/persistent.py)。独立审查通过后，控制器在 `submit` 回放调度并用 [parallel_strategy.py](../graph_rsi/tools/graph/parallel_strategy.py) 核对实际命中。 |
| 2. [agents/team.py](../graph_rsi/agents/team.py) | 查看持续主会话与独立审查的记录如何分开保存。主 Agent 通过一次 `review_pass` 送审，Reviewer 单独请求。 |
| 3. [tools/research.py](../graph_rsi/tools/research.py) | 自主模式下，Codex 通过 [persistent.py](../graph_rsi/agents/persistent.py) 直接请求 `hp_source`，OpenAI 后端通过 `investigate` 收集图与源码证据。`origin` 判断实现来自哪里，`receipt` 与 `verify` 关联模型原始提交、源码引用、审查结果和实际提交的 Pass 链。 |
| 4. [experiment/session.py](../graph_rsi/experiment/session.py) 与 [scheduler.py](../graph_rsi/experiment/scheduler.py) | `DeviceTools.call` 校验操作并收取回执。`status` 确定还缺哪个步骤、何时停止。`winner` 和 `promote` 决定谁能成为下一轮父版。 |
| 5. 回到 [controller.py](../graph_rsi/controller.py) | `diagnose_candidate` 检验候选假设，`reflect` 归档经验。对照后续查询和提交记录，检查哪些经验影响了下一次实测。 |

## 改模型行为，先看哪份指令

八卡 `api-multi` 只保留两个角色。Codex 主会话通过 [lead_transport.py](../graph_rsi/agents/lead_transport.py) 持续运行，Reviewer 在独立的临时会话中审查。[server.py](../graph_rsi/agents/server.py) 按角色和任务校验提交字段。

| 角色 | 任务与记录 |
|---|---|
| [主 Agent（lead）](../graph_rsi/agents/skills/npu/lead.md) | 持续 Codex 使用 `observe` 读取回执，自选证据和优化范围，通过 `review_pass` 送审、`record` 归档诊断与经验。分轮 API 路径保留 `plan` 和 `propose`。启用 `--investigate-accuracy` 后，[数值失败调查](../graph_rsi/agents/accuracy)也由主 Agent 处理。 |
| [Reviewer](../graph_rsi/agents/skills/npu/reviewer.md) | 使用独立会话核对实现、来源和风险，提交 `verdict` 和 `reason`。驳回理由返回主 Agent，批准后仍须实测。 |

Codex 主 Agent 通过 [persistent.py](../graph_rsi/agents/persistent.py) 查询当前实验允许读取的证据。[lead_prof.py](../graph_rsi/agents/lead_prof.py) 负责 Prof 视图、FX、通信窗口和候选对比。[lead_raw.py](../graph_rsi/agents/lead_raw.py) 在容器内按回执开放逐卡采样文件，[prof_python.py](../graph_rsi/agents/prof_python.py) 负责受限脚本执行和分析归档。自主提案时还可直接读取训练所用的 HyperParallel 源码。

## 一次失败怎样进入下一轮

用仓库[已公开的三轮八卡实验](graph-rsi-overlap-validation.md)看一次反馈怎样改变计划。表中角色名沿用当时的实验记录。三次都用同一个已经通过验收的版本作对照。

| 轮次 | Agent 观察到什么 | 如何影响下一步 |
|---|---|---|
| 第一轮 | 梯度归约提前后，通信掩盖率提高，但训练步时只缩短 0.451%，低于 0.5% 的初筛线。 | 保留父版。Profiler 建议沿同一方向再试一次。 |
| 第二轮 | 扩大调度范围后，掩盖率继续上升，步时收益却降到 0.359%。 | Planner 转向另一个方向，尝试多组参数预取。 |
| 第三轮 | 训练变慢，单卡预留峰值最大增幅也超过了限制。 | 不晋级，保留三轮的失败证据。 |

主 Agent 可以在诊断和复盘时对照共同卡步，检查候选与父版的差异。若 `refinement` 允许修订，Codex 主会话可以在送审前读取 `revision_source`，选择 `refine` 后在同一父版上改写失败的那一层。

这条链路说明**失败候选可以影响新提案，但不能替换父版**。[memory/refinement.py](../graph_rsi/memory/refinement.py) 检查是否允许修订。[memory/experience.py](../graph_rsi/memory/experience.py) 保存有回执的正负经验，[memory/best.py](../graph_rsi/memory/best.py) 保存通过复验的版本。跨任务启动时先重测继承版。自主模式的 `research.outcomes` 还会从同级已归档任务中选取环境、父版和回执均匹配的实测摘要。闭环积累的是证据和代码，模型权重保持不变。

## 按问题找脚本

下列路径从 `graph_rsi/` 开始。命令入口是 [main.py](../graph_rsi/main.py)，`api-multi` 由 [agents/cli.py](../graph_rsi/agents/cli.py) 分流。运行 `--backend codex --executor local` 时，[codex_backend.py](../graph_rsi/agents/codex_backend.py) 调用容器中已登录的 Codex CLI，[NPU 执行层](../graph_rsi/backends/npu)启动同一容器里的训练进程。`agents/local.py` 只处理配置模拟和 CPU 训练。

| 想查什么 | 文件与职责 |
|---|---|
| 如何启动或恢复真机任务 | [experiment/launch.py](../graph_rsi/experiment/launch.py) 校验参数、创建会话并调用 `Controller.run`。共用的任务准备逻辑在 [agents/lead.py](../graph_rsi/agents/lead.py) 的 `prepare`。 |
| 角色如何调用模型 | [agents/client.py](../graph_rsi/agents/client.py) 管理工具交互和 Responses 请求，[server.py](../graph_rsi/agents/server.py) 定义各角色可见的工具和提交字段，负责权限校验。[codex_backend.py](../graph_rsi/agents/codex_backend.py) 启动隔离的 Codex 会话。 |
| Agent 能读什么，能提交什么 | [tools/hp_reader.py](../graph_rsi/tools/hp_reader.py) 只读训练版本的 HyperParallel 源码。[tools/graph/window_index.py](../graph_rsi/tools/graph/window_index.py) 定位图节点，[review.py](../graph_rsi/tools/graph/review.py) 审查提交接口，[chain.py](../graph_rsi/tools/graph/chain.py) 按顺序打包各层。自主模式允许独立实现或经核实的上游调用，禁止使用 RSI 自带 Pass 和示例。 |
| 任务如何上卡 | [transport.py](../graph_rsi/backends/npu/transport.py) 选择执行方式。容器内模式调用 [backends/npu/local.py](../graph_rsi/backends/npu/local.py)，在配方目录下保存代码快照、加载 `env.sh` 并启动设备进程。两条路径共用设备入口。[remote.py](../graph_rsi/backends/npu/remote.py) 和 [guard.py](../graph_rsi/backends/npu/guard.py) 核查环境、设备占用和锁。[job.py](../graph_rsi/backends/npu/job.py) 组织实验阶段，[experiment.py](../graph_rsi/backends/npu/experiment.py) 校验配方并启动训练。 |
| Pass 在哪里进入训练图 | 在 [worker.py](../graph_rsi/backends/npu/worker.py) 搜 `Probe.insert_pass` 和 `TextTrainer`。[pass_worker.py](../graph_rsi/backends/npu/pass_worker.py) 加载受审代码，[tools/graph/codepass.py](../graph_rsi/tools/graph/codepass.py) 的 `transform` 检查实际改图与幂等性。[upstream_guard.py](../graph_rsi/tools/graph/upstream_guard.py) 核验上游调用，[tools/profiler/replay.py](../graph_rsi/tools/profiler/replay.py) 预演纯调度。 |
| 谁决定晋级 | [contract.py](../graph_rsi/experiment/contract.py) 定义默认参数与原图配置，[judge.py](../graph_rsi/experiment/judge.py) 计算无采样步时、吞吐、数值和逐卡显存。初筛 `keep` 后，[job.py](../graph_rsi/backends/npu/job.py) 按两组 ABBA 的顺序启动 [compare_worker.py](../graph_rsi/backends/npu/compare_worker.py)，分别跑父版 A 和候选 B，[verify.py](../graph_rsi/backends/npu/verify.py) 检查每组的稳态收益、对照波动、数值和显存。持续模式只记录全程耗时，非持续模式还要求全程耗时下降。 |
| 怎么比较两份 Prof | [experiment/profiling.py](../graph_rsi/experiment/profiling.py) 绑定采样版本，[candidate_evidence.py](../graph_rsi/experiment/candidate_evidence.py) 汇总提交时父版和候选的配对数据，[candidate_review.py](../graph_rsi/experiment/candidate_review.py) 校验诊断，[overlap_report.py](../graph_rsi/experiment/overlap_report.py) 从本地回执重建报告。 |

要深入看 Prof，从 [tools/profiler/analysis.py](../graph_rsi/tools/profiler/analysis.py) 的 `build` 开始，按需阅读同目录的脚本。

| 问题 | 分工 |
|---|---|
| 通算掩盖率如何计算 | `profile.py` 解析单卡，`time.py` 汇总共同卡步，`stream.py` 算时间区间的交集。 |
| 谁在等谁 | `collective.py` 对齐同组同次通信，`upstream.py` 比较成员各自的前序工作，`critical.py` 分析慢卡路径。 |
| 时间对应图中哪里 | `fx.py` 查拓扑、阶段和副作用边界，`targets.py` 按序列将可核实的事件归到参数族。 |
| 显存和瓶颈发生了什么变化 | `liveness.py` 检查存活范围和分配记录，`trial.py` 看无采样逐卡实测，`query.py` 查询摘要，`cause.py` 对比卡步并列出可能原因。 |

## 用一轮实验反查源码

在 `--out` 指定的本地目录中，从 `overlap-report.md` 选一个候选编号。角色调用序号与实验编号不同，用 `trial_id` 串起下面的记录。

| 想看什么 | 打开哪里 |
|---|---|
| 训练版本、继承与进度 | `mission.json` 的 `device.identity.hp`、`autonomous` 和 `continuous.inherited`。再看 `campaign.json` 的 `pending` 与 `events`，结束后看 `summary.json`。 |
| 模型收到什么、交付什么 | `api-*/sessions/lead/<序号>.json` 的 `view`、`queries` 和 `result` 分别记录证据、Codex 工具查询和结论。提案的 `result.source` 是新增层，候选编号对应的 `.py` 是完整提交链。独立审查见同一轮的 `api-*/sessions/reviewer/`。 |
| 代码来源 | `authorship-*.json` 的 `origin.mode` 为 `authored` 表示模型提交独立实现，`hyperparallel` 表示直接调用上游。`citations` 和 `files` 可追到已读行及角色记录。 |
| 为何被驳回，后来是否修订 | 上卡前看 `api-*/rejections.json`，上卡后看候选回执的 `decision`、`metrics.reason`。从 `candidate-evidence-*.json`、`candidate-diagnosis-*.json` 追到后续提交的观察与验证依据。 |

本地的 `runs/` 不随源码发布。仓库保留了 [DSV4.1 历史样例](../examples/hyperinfrarsi/dsv41) 和[自主实验说明](graph-rsi-autonomous.md)。可对照[设备控制器测试](../tests/test_multi_device.py)、[来源校验测试](../tests/test_autonomous_provenance.py)、[候选复盘测试](../tests/test_candidate_review.py)和[持续实验测试](../tests/test_npu_continuous.py)阅读。

## 其他运行路径

- [agents/local.py](../graph_rsi/agents/local.py) 分派配置模拟和 CPU 源码实验。模拟协议在 [backends/simulation](../graph_rsi/backends/simulation)，确定性离线角色在 [agents/offline.py](../graph_rsi/agents/offline.py)。
- [backends/cpu](../graph_rsi/backends/cpu) 包含 CPU 训练、提案、计时和 HyperInfraRSI 接入逻辑。CPU 多轮 Prof 调查在 [agents/analysis](../graph_rsi/agents/analysis)，验证结果由 [memory/cpu_bank.py](../graph_rsi/memory/cpu_bank.py) 管理。
- 单会话命令 `python -m graph_rsi lead` 从 [agents/lead.py](../graph_rsi/agents/lead.py) 的 `execute` 开始，与 `api-multi` 中的 `lead` 角色分属不同入口。历史策略和示例实现集中在 [legacy](../graph_rsi/legacy)。

## 旧路径迁移

在仓库根目录继续用 `python -m graph_rsi api-multi`。单会话、模拟、复测和独立 Prof 命令仍可用。直接导入内部模块或单独运行辅助脚本的调用方按下表更新。

| 原位置 | 现在从哪里找 |
|---|---|
| `multi/device.py` | [启动和恢复](../graph_rsi/experiment/launch.py)、[Controller.run](../graph_rsi/controller.py) |
| `multi/runner.py`、`multi/skills/` | [Team](../graph_rsi/agents/team.py)、[角色指令](../graph_rsi/agents/skills)、[模拟和 CPU 流程](../graph_rsi/agents/local.py) |
| `multi/server.py`、`multi/research.py` | [角色工具权限](../graph_rsi/agents/server.py)、[源码调查](../graph_rsi/tools/research.py) |
| `prof_*.py`、`prof_lead.py` | [采样分析工具](../graph_rsi/tools/profiler)与[实验采样流程](../graph_rsi/experiment/profiling.py) |
| `npu_lead.py`、`npu_continuous.py`、`judge.py` | [设备会话](../graph_rsi/experiment/session.py)、[调度](../graph_rsi/experiment/scheduler.py)、[验收](../graph_rsi/experiment/judge.py) |
| `npu_memory.py`、`npu_bank.py`、`multi/bank.py` | [经验](../graph_rsi/memory/experience.py)、[八卡最优版本](../graph_rsi/memory/best.py)、[CPU 版本库](../graph_rsi/memory/cpu_bank.py) |
| `agent/`、`infra/`、`examples/hyperinfrarsi/dsv41/` 中的执行脚本 | [模拟](../graph_rsi/backends/simulation)、[CPU](../graph_rsi/backends/cpu)、[NPU](../graph_rsi/backends/npu)。图改写共用工具在 [tools/graph](../graph_rsi/tools/graph)。 |
| `python -m graph_rsi.multi.overlap_report` | `python -m graph_rsi.experiment.overlap_report <实验目录>` |
| `python -m examples.hyperinfrarsi.dsv41.experiment` 和同目录的 `verify` | `python -m graph_rsi.backends.npu.experiment` 和 `python -m graph_rsi.backends.npu.verify` |

仍在使用的旧策略放在 [legacy](../graph_rsi/legacy)。[历史 Pass 示例](../examples/hyperinfrarsi/dsv41)用于复现实验，也用于检查自主模式有没有照搬仓库已有实现。顶层的 `npu_remote.py` 保留容器内和远端共用的调用入口，`prof_analysis.py` 保留独立分析命令，`comm_pass.py` 供已归档源码按原路径导入。它们都转到单一实现。

已经归档的 NPU 任务保留原始目录和回执。用 `--resume` 时沿用任务原有设置，遇到 `pending` 先查任务状态，避免重复提交。基于源文件清单校验的 CPU 和模拟实验在代码变更后需要新建目录，保留旧结果供对照。

## 怎样验证一次重构

从仓库根目录运行以下命令。第一条用模拟数据走四轮，无需密钥和设备。选择未使用的输出目录。第二条发现全仓测试，CPU 训练和编译相关用例需要先按 [CPU 环境说明](graph-rsi-hyperinfra.md)配置依赖。

```sh
python -m graph_rsi api-multi --scenario memory --out runs/layout-demo --max-rounds 4
python -m unittest discover -s tests
```

打开 `summary.json` 的 `rounds`，对照 `sessions/` 下的角色记录。模拟器会让第一轮 Comm 的预取超过第 0 卡的显存上限。第二轮 Planner 把任务交给 Memory，缩小预取预算。即使模拟步时下降，显存超限的候选也不能晋级。

只想快速检查迁移，可以运行 `python -m unittest discover -s tests -p test_layout_regression.py`。[部署和复验测试](../tests/test_layout_regression.py)会单独解包部署文件，验证远端入口能独立加载，并检查两组复验中只有一组达标、对照波动过大、单卡显存超限和非持续模式下总耗时倒退都会阻止晋级。[持续模式验收测试](../tests/test_steady_acceptance.py)覆盖编译变慢、稳态变快的情况。离线回归只验证程序行为，实际收益仍需重新上卡测量。
