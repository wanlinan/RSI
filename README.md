# RSI 递归自我改进｜AI 怎样改进自己的工作方法？

**RSI（Recursive Self-Improvement，递归自我改进）** 的核心是让 AI 改进自己解决问题的方法，再用这套新方法继续改进自身。

比如，编程智能体（Agent）原本改一行代码也要重写整个文件。它给自己的编辑器增加了精确替换功能。下一轮，它就能用这个功能修改自己的代码，继续完善编辑器。**这次改进的成果，成了下一次改进的工具。** [Darwin Gödel Machine 的实验](https://sakana.ai/dgm/)展示了这种做法。

本页选取了 **11 个业界与研究项目**，从自动做实验到智能体修改自身代码。读这些案例时，先看**下一轮到底继承了什么**。

**想看代码如何根据实验结果改进？** 跳到 [Graph RSI 多 Agent 实践](#graph-rsi-多-agent-如何改进训练图)，可以直接对比一次梯度校验失败前后生成的两份 Pass 源码。

[DSV4.1 八卡持续优化 · 20 轮测试报告](docs/experiments/dsv41-8npu-20rounds/README.md) 收录逐轮步时、复验结果、Prof 分析和每轮实际送测的 Pass 源码。

## 实验跑完了，谁来决定下一步？

以 Agent 做实验为例。两种方式都由人设定目标、约束和预算。让 Agent 自己复盘后，人就省去了每轮读日志、找原因、下达新指令的工作，可以把精力放在制定验收标准、处理异常和审阅最终方案上。

```mermaid
flowchart TB
    subgraph rsi["RSI 递归自我改进"]
        direction TB
        R0["人设定目标、约束和预算"] --> R1["Agent 提方案，做实验"]
        R1 --> R2["系统验证结果，记录得失"]
        R2 --> R3["Agent 总结经验，改进方法"]
        R3 -->|用新方法再试| R1
        R3 -->|达标或预算用完| R4["人看报告，决定是否采用"]
    end

    subgraph manual["人逐轮指导"]
        direction TB
        M0["人设定目标、约束和预算"] --> M1["Agent 提方案，做实验"]
        M1 --> M2["Agent 把实验结果交给人"]
        M2 --> M3["人分析结果，决定下一步"]
        M3 -->|人给出新指令| M1
        M3 -->|决定结束| M4["人看报告，决定是否采用"]
    end

    classDef human fill:#FFF1D6,stroke:#C27A17,color:#60370A
    classDef agent fill:#E1F3EB,stroke:#218564,color:#094E3B
    classDef task fill:#EFF4FD,stroke:#6684AD,color:#203F6B
    class M0,M3,M4,R0,R4 human
    class M1,M2,R1,R2 task
    class R3 agent
    style manual fill:#FAFBFD,stroke:#B5C1D0,color:#213547
    style rsi fill:#F3FBF7,stroke:#7DB8A3,color:#114D40
    linkStyle default stroke:#738399,stroke-width:1.6px
    linkStyle 3 stroke:#138561,stroke-width:2.5px
    linkStyle 8 stroke:#AF6A10,stroke-width:2.5px
```

**自动跑完 100 轮实验，就算 RSI 吗？** 还要看反馈改变了什么。系统试了 100 组参数，找到更快的配置，说明它能自动优化这次任务。要判断它是否也改进了自己，可以看看它怎样发现和纠正自己的错误。

在 [HyperAgents 的一次论文评审实验](https://arxiv.org/html/2603.19461v1#A5.SS3.SSS3)中，智能体建议接收 99% 的论文，判断准确率只有 49%。系统给自己加了一项检查，统计“接收”和“拒绝”各占多少。一旦结果过度偏向一类，就把异常写进下一轮的改进指令。纠偏后，这次实验的准确率升到 63%。**留下来的是一套以后还能用的自查方法。**

有的系统把经验写进分工规则，有的直接修改自己的工具代码，还有的用实验记录训练模型。文字总结和更新模型参数都只是可选的做法。

## 业界在做什么？

AlphaEvolve 和 ForgeTrain 展示了怎样改进任务程序，RedRSI-RL 进一步调整实验分工，Darwin Gödel Machine 和 HyperAgents 则允许智能体修改自己的工具或提出改法的程序。以下数字来自各团队的论文或技术报告，任务、硬件和评分方式各不相同。

| 项目 | 系统怎样利用上轮结果 | 团队报告的效果 |
| --- | --- | --- |
| [Google DeepMind · AlphaEvolve](docs/alphaevolve.md) | 把候选算法和实测成绩存入程序库，下一轮参考不同解法，改进矩阵分块策略 | 相关计算[提速 23%](https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/)，Gemini 整体训练时间减少约 1% |
| [OpenBMB · ForgeTrain](docs/forgetrain.md) | 对照参考数值检查新代码，再用性能记录定位下一处瓶颈 | 优化算子装回 MiniCPM4-0.5B 引擎后，算力利用率[从 41.66% 提高到 44.13%](https://arxiv.org/html/2609.13645v1#S4.SS2.SSS2) |
| [小红书 RAI Studio · RedRSI-RL](docs/redrsi-rl.md) | 把冲突、失败和资源等待写进记录，调整下一轮的分工和测试流程 | Clip-Cov 实验中，固定初始流程每秒处理 8,610 个词元，持续调整流程达到 [11,560 个](https://github.com/redai-studio/RedRSI-RL#does-adapting-the-workflow-improve-throughput) |
| [Sakana AI 等 · Darwin Gödel Machine](docs/agents.md#dgm) | 智能体修改自己的编辑工具和检查步骤，改过的版本可以继续修改自己 | 80 轮搜索后，最佳版本在完整 Polyglot 编程题集上的通过率[从 14.2% 提高到 30.7%](https://arxiv.org/html/2505.22954v1#S4.SS4) |
| [HyperAgents](docs/agents.md#hyperagents) | 把解决任务的程序和负责分析失败、提出改法的程序放在一起，两者都能被修改 | 机器人仿真中，固定由初始版本提出改法时得分为 0.213，允许自改并保留历史分支时为 [0.372](https://arxiv.org/html/2603.19461v1#S5.SS1) |

## 两个训练项目如何从失败中学习？

### ForgeTrain 如何找到真正拖慢训练的地方？

[ForgeTrain](https://github.com/OpenBMB/ForgeTrain) 先跑一份可信的参考程序，保存训练途中应当算出的数值。Agent 改完代码，要在相同位置核对结果，防止漏算一步却跑出好成绩。

论文记录了一次[注意力反向算子的优化过程](https://arxiv.org/html/2609.13645v1#A4)。最初运行一次需要 **5.19 毫秒**。细分线程任务、增加并行后，耗时反而升到 **6.3 至 6.9 毫秒**。性能记录显示，许多线程仍在争用同一块存储。重新安排数据后，耗时降到 **2.22 毫秒**。再减少多余的数据搬运和等待，最终降到 **1.90 毫秒**。

这次失败改变了下一步的技术选择。实验直接测到的是算子速度。要判断 Agent 是否也变得更擅长找瓶颈，还需要用新任务考它。调研时，[公开仓库](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README.md#L111-L128)已提供两套训练引擎，驱动整个实验循环的程序仍标为待发布。

[深入看开发、审查和验收如何配合](docs/forgetrain.md#architecture) · [追踪一次性能记录如何变成代码和测试](docs/forgetrain.md#buckets)

### RedRSI-RL 如何减少下一轮的重复劳动？

两个 Agent 同时修改同一份文件，一个优化计算，一个优化通信。各自的测试都通过了，合并代码却发生冲突。如果每轮照旧分工，同样的冲突可能反复出现。

[RedRSI-RL](https://github.com/redai-studio/RedRSI-RL) 把这类问题也当作实验结果。系统会根据冲突、测试和设备等待情况调整分工，例如让不同分支负责不同文件。下一轮的调度器会读入更新后的流程。公开实现中，部分调整条件由开发者预先写好。

调整流程后，训练究竟快了多少？在 [Clip-Cov 对照实验](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)里，各组都能继续优化训练代码，只有最后一组可以持续调整实验流程。

| 实验流程 | 最终训练吞吐量 | 持续调整组相对该组的提升 |
| --- | ---: | ---: |
| 固定最初的流程 W0 | 8,610 词元/秒 | 约 34% |
| 固定中途找到的流程 W3 | 11,310 词元/秒 | 约 2.2% |
| 每轮允许调整流程 | **11,560 词元/秒** | — |

固定使用中途找到的 W3，就能拿到大部分收益。持续调整的额外收益约为 2.2%。解读这个差距时还要考虑，W3 是事后挑出的版本，找到它本身也花了实验预算。

在[本仓库的三轮离线核验](docs/verification.md)中，动态组实际启动的探索分支从 2 个增加到 3 个、4 个，固定组一直是 2 个。两组的模拟得分相同。这份记录能证明新流程确实执行了，真机吞吐量数据来自上面的技术报告。

[追踪一条经验如何进入下一轮计划](docs/redrsi-rl.md#trace) · [查看哪些规则控制分工变化](docs/redrsi-rl.md#evolve)

## 换个任务，AI 学到的改进方法还管用吗？

想知道一个智能体有没有变得更会做实验，可以给它一道没见过的题，看它在相同预算下能帮另一个智能体进步多少。

[HyperAgents 的迁移实验](https://arxiv.org/html/2603.19461v1#S5.SS2)先让系统在论文评审和机器人仿真中积累经验，再让它去改进一个给数学解答打分的智能体。研究者在新任务上固定了负责提出改法的程序，分别让初始版和积累过经验的版本工作，最多各试 50 轮。

研究者用验证集挑出各组的最佳版本，再看它比起点多拿了多少测试分。初始组的中位增益为 **0.000**，迁移组为 **0.630**。这个实验给出了改进方法能跨任务复用的证据，适用范围仍限于论文检验过的设置。[查看实验设计和局限](docs/agents.md#hyperagents)

读其他项目时，也可以用三件事检查结论。

1. **看改动。** 找出具体改变的代码、工具、分工规则或模型参数。
2. **看执行。** 查下一轮的日志，确认系统实际用到了这项变化。
3. **看对照。** 给新旧方法相同的时间、算力和尝试次数，换一组没参与优化的任务再比较。

## 更多项目，按问题选读

| 想了解的问题 | 项目怎样做 | 看结果时注意什么 |
| --- | --- | --- |
| 怎样搭一个能自己跑一晚的实验？ | [autoresearch](docs/related.md#autoresearch) 每次改训练代码，固定训练五分钟，再决定保留或撤回 | [短时训练的成绩](https://github.com/karpathy/autoresearch)还需要长训练验证 |
| 单独尝试会超显存的改法还有用吗？ | [InfraRSI](docs/related.md#infrarsi) 把代码和配置放在一起搜索，记录失败条件 | 四个训练负载的加速比几何平均为 [1.83 倍](https://arxiv.org/html/2611.11558v1#S6.SS1) |
| 专家写的算子还能改得更快吗？ | [ForgeKernel](docs/related.md#forgekernel) 将验收过的实现交给下一代继续改 | 一个分组查询注意力前向算例最终比专家实现[快约 15%](https://arxiv.org/html/2611.04998v1#S4.SS3) |
| 推理服务的瓶颈变了，怎么重新分工？ | [RedRSI-Serve](docs/related.md#redrsi-serve) 根据尝试结果调整不同角色的数量和任务 | 同一模型在两套引擎上分别达到原吞吐量的 [4.73 倍和 1.31 倍](https://arxiv.org/html/2612.18163v1#S5.SS3) |
| 什么时候值得训练模型参数？ | [SIA](docs/related.md#sia) 分阶段改程序和训练任务模型 | LawBench 首选答案正确率从 13.5% 提到 50.0%，再到 [70.1%](https://arxiv.org/html/2605.27276v1#S7.T3) |
| 能用成功实验教会另一个助手做训练吗？ | [RSI-Dojo](docs/related.md#rsi-dojo) 筛选实验记录，微调训练助手 | 在 28 项任务中，助手成功提升目标模型成绩的任务数从 [11 项增至 26 项](https://arxiv.org/html/2611.03698v1#S5.T2) |

**想让 Agent 优化训练框架？** [训练性能调优的目标和 Skill 怎么写](docs/training-infra.md)解释了为什么 MFU 提高时，吞吐量仍可能下降。文中对照 HyperInfraRSI、TorchTitan 和 ATTUNE，给出了 Codex 任务模板和三次离线实验。

**想看实验经验怎样写回代码？** [HyperInfraRSI 源码拆解](docs/hyperinfrarsi.md)追踪一次训练实验，解释 Agent 怎样选改动、怎样处理失败，以及怎样把有效的检查方法留给下一轮。文末附 HyperParallel 静态图扩展方案和离线验证。

## 本仓库的实践示例

[从一次失败到下一轮少跑一次实验](docs/graph-rsi-hyperinfra.md)记录了一个完整的 RSI 闭环。Agent 从性能采样设计改写，HyperInfraRSI 复测并记录经验。第二个任务读取这份经验，直接避开已知会超限的方案。

单会话用法见 [Agent 实验指南](docs/graph-rsi-agent.md)、[对照实验设计](docs/experiment.md) 和 [Graph RSI 工具手册](graph_rsi/README.md)。下文介绍新加入的多 Agent 入口。

## Graph RSI 多 Agent 如何改进训练图

**已经在 Linux 训练容器里？** 按[容器内启动指南](docs/graph-rsi-autonomous.md#启动与续跑)拉取代码、登录 Codex，指定 DSV4.1 配方与八张已分配的 NPU。用 `--backend codex --executor local` 让一个 Codex 主 Agent 直接查 Prof、写 Pass 和复盘，独立 Reviewer 审查，Python 控制器负责调度和验收。控制器无需 SSH 或 Docker 命令，调用在线模型仍需联网。

**想读源码，可以沿着一轮实验往下看。** 从[主循环](graph_rsi/controller.py)进入[角色会话](graph_rsi/agents/team.py)，再看[实验调度](graph_rsi/experiment/scheduler.py)和[经验库](graph_rsi/memory/experience.py)。[源码导读](docs/graph-rsi-code-map.md)用一轮未能晋级的八卡实验串起这几步。

一次真实的 CPU 实验中，Graph Agent 发现三个张量拼接可以合并。第一版代码算出的输入梯度与参考值有微小差异，Python 拒绝了它。下一轮，Graph Agent 收到失败记录，保留了一条分支，只合并另一条。第二版的损失、梯度和参数更新都与参考值一致，**性能复测仍有波动**。这是理解这个项目的好起点。

**想知道某个 Agent 究竟看到了什么？** [Graph RSI 手册](graph_rsi/README.md#各个-agent-怎么做决定)链接到两份 NPU 角色说明，说明谁能查源码、谁能送测，以及失败原因如何传回下一轮。

| 想验证的事 | 从哪里开始 | 下一轮继承什么 |
|---|---|---|
| 模拟一次显存超限，观察 Planner 换人 | [离线模拟](#一条命令看完整流程) | 本轮观测、复盘建议和已验收的配置 |
| 让 Profiler 查表、写分析脚本，再换一张图复用 | [CPU 双闭环](docs/graph-rsi-profiler-loop.md) | 验证通过的分析方法和实验记录，保存在 `--analysis-skills` |
| 让主 Agent 自查 Prof、研究 HyperParallel 源码并提交 Pass | [八卡自主优化与源码核验](docs/graph-rsi-autonomous.md) | 经复测的父版、候选归因、历史测量与风险 |
| 看一次局部指标改善却没有晋级的实验 | [三轮八卡实测](docs/graph-rsi-overlap-validation.md) | 第一次继续修订，第二次换方向，第三次回退 |

**每一轮会传下去什么？** Python 保留通过验收的父版和测量事实，八卡主 Agent 结合最近提案与回执总结经验。模型权重、基础角色提示词和验收门槛保持固定。启用 CPU 调查模式后，框架还可以把新分析脚本与验证结果打包成独立的 Skill，供后续任务重新检验。

### 一条命令看完整流程

在仓库根目录运行。建议使用 Python 3.11 或更新版本，每次指定新的输出目录。默认使用标准库和本地模拟器，无需密钥或加速卡。

```sh
python -m graph_rsi api-multi --out runs/team-demo --max-rounds 4
```

打开 `runs/team-demo/summary.json` 看四轮汇总。想知道第二轮为什么换人，可以对比 `sessions/reflection/0001.json` 和 `sessions/planner/0002.json` 中的建议与决定。

### 七个角色如何分工

```mermaid
flowchart TD
    A["Python 测量父版，提供性能采样和计算图"] --> B["Profiler 指出瓶颈"]
    B --> C["Planner 选择一个方向或停止"]
    C --> D["Comm 调整通信"]
    C --> E["Memory 控制预取显存"]
    C --> F["Graph 设计图改写，源码模式可编写新 Pass"]
    D --> G["Python 检查提案和父版"]
    E --> G
    F --> G
    G --> H{"Reviewer 同意送测吗"}
    H -->|同意| I["Python 校验数值，测量开销并按门槛复测"]
    I --> J["Reflection 归纳失败原因或下一步方向"]
    H -->|源码被拒绝| J
    J -->|建议| C
    I -->|测量事实和保留的父版| A
```

每轮只选一个开发角色。下表展示配置模拟和 CPU 的权限。CPU 源码模式启用 Profiler、Planner、Graph、Reviewer 和 Reflection 五个角色。八卡模式由主 Agent 提交源码，详见[两份 NPU 角色说明与循环图](graph_rsi/README.md#各个-agent-怎么做决定)。

| 角色与 Skill | 允许读取的证据 | MCP 工具及允许提交的内容 |
|---|---|---|
| [Profiler](graph_rsi/agents/skills/profiler/SKILL.md) | 算子耗时、通信占比、FX 匹配位置或联合图 | `read_profiler`、`submit_profiler` 提交瓶颈与证据 |
| [Planner](graph_rsi/agents/skills/planner/SKILL.md) | 诊断、上轮测量、复盘建议、剩余轮次 | `read_planner`、`submit_planner` 选择开发者或停止 |
| [Comm](graph_rsi/agents/skills/comm/SKILL.md) | 父版配置、通信占比与可用动作 | `read_comm`、`submit_comm` 选择参数预取、归约重叠或分桶 |
| [Memory](graph_rsi/agents/skills/memory/SKILL.md) | 父版、上轮显存增量与上限 | `read_memory`、`submit_memory` 选择更小的在途预取预算 |
| [Graph](graph_rsi/agents/skills/graph/SKILL.md) | 热点、图依赖、布局、父版及已有的失败证据 | `read_graph`、`submit_graph` 在模拟中选配置，CPU 源码模式下独有提交 Python Pass 的权限 |
| [Reviewer](graph_rsi/agents/skills/reviewer/SKILL.md) | 提案、图证据、约束，源码模式还可看完整代码和摘要 | `read_reviewer`、`submit_reviewer` 只能批准送测或否决并解释原因 |
| [Reflection](graph_rsi/agents/skills/reflection/SKILL.md) | 实际改图、数值、内存、初筛及复测记录，或被拒绝的原因 | `read_reflection`、`submit_reflection` 提交经验和下一步建议 |

[编排器](graph_rsi/agents/team.py) 为每个角色分配独立会话 ID、Skill 和记录目录。CPU 和 API 直连模式按决策调用 [MCP 进程](graph_rsi/agents/server.py)。[八卡 Codex 模式](docs/graph-rsi-autonomous.md)让主 Agent 保持一条持续会话，自行查询证据、写 Python 分析 Prof、提交完整实现。独立 Reviewer 审查后，控制器负责实验、验收和经验继承。

**API Key 管模型访问，MCP 管工具权限。** [API 客户端](graph_rsi/agents/client.py) 支持共享 `OPENAI_MODEL`、`OPENAI_API_KEY`，也可用 `GRAPH_RSI_GRAPH_MODEL`、`GRAPH_RSI_REVIEWER_API_KEY` 等变量为单个角色覆盖设置。独立密钥方便分别管理用量，角色隔离由编排器和服务端执行。用量见 `sessions/<角色>/session.json`。

### 从 CPU prof 到新 Pass

Pass 是一段在编译阶段改写计算图的程序。性能采样（prof）告诉我们时间花在哪里，FX 联合图告诉我们前向和反向的算子如何连接。打开 `--write-pass` 后，Graph Agent 可以直接编写 `rewrite(gm)`，不用先把算法注册到已有规则库。

1. **读取父版**。Python 运行 HyperParallel 的 `TextTrainer.train_step`，在计时窗口外采集热点和 FX 图。可加 `--prof <单卡导出目录>` 提供 Ascend 采样线索。Profiler 将耗时与图中的实际节点对应起来。
2. **编写候选**。Planner 给出待验证的目标。Graph Agent 结合自己的旧稿、失败记录和建议，提交热点、节点、等价性依据、预期收益、否定条件及完整源码。缺少依据时可以停止。
3. **检查与审查**。Python 校验语法、热点、节点、重复提案和父版。Reviewer 检查别名、读写、前反向、重计算及通信边界。送测前再次核对源码 SHA-256 与上下文，防止审查后被替换。源码被拒可按反馈改稿。
4. **接入训练器**。Python 将候选插入 [HyperParallel PassPipeline](graph_rsi/tools/graph/pipeline.py)，在原有优化之后、切图或后端执行之前运行。检查图结构、接口、是否真正修改了图，以及重复执行能否保持不变。
5. **独立验收**。[CPU 验证程序](graph_rsi/backends/cpu/codebench.py) 比较 eager、原图和候选的损失、参数梯度、输入梯度及 SGD 更新。通过后每版预热 6 步，交替测量各 20 步，比较中位步时和每步分配量。达到目标才启动独立复测。
6. **反馈下一轮**。[源码编排器](graph_rsi/backends/cpu/authoring.py) 把验收记录作为 `previous`、复盘建议作为 `reflection` 传给下一轮。失败方案不被继承。查看 `draft-0001/feedback.json`、`sessions/graph/0002.json` 和 `draft-0002/draft.py` 可以追踪修订过程。

### 两次早期离线验证的结果

**实验一验证角色切换。** 下表是模拟数据。未优化步时固定为 101 ms。框架检查每张卡的已分配和预留显存，增幅超过 3% 或增量超过 1024 MiB 都拒绝。第二轮从原始基线重试，通过后再叠加新的优化。

| 轮次 | 开发者和改动 | 初筛步时 | 最大显存增量 | 相对原始基线的确认降幅 |
|---|---|---:|---:|---:|
| 1 | Comm 开启参数预取 | 95.950 ms | 1536.00 MiB | 超限淘汰 |
| 2 | Memory 将在途上限从 0.25 减至 0.0625 GiB | 95.950 ms | 81.92 MiB | 5.00% |
| 3 | Comm 提前发起梯度归约 | 92.617 ms | 163.84 MiB | 8.30% |
| 4 | Graph 将等待操作后移 | 90.496 ms | 245.76 MiB | 10.40% |

**实验二验证能否根据失败改写源码。** [拼接小模型](examples/hyperinfrarsi/python/concat_readout.py) 在 CPU 上实际训练。两步采样中，`cat` 占算子自耗时的 64.28%。[第一版源码](examples/hyperinfrarsi/python/offline/flatten_cat_6_8.py.txt) 把两条支路都展开，输入梯度未通过精确比较。[第二版源码](examples/hyperinfrarsi/python/offline/flatten_cat_7_8.py.txt) 保留左支路的梯度累加边界，只展开右支路。下方用伪代码画出变化。

```python
原图 = cat([cat([a, b]), cat([b, a])])
第一版 = cat([a, b, b, a])
第二版 = cat([cat([a, b]), b, a])
```

| CPU 测量 | 原图中位步时 | 第二版中位步时 | 加速比 | 每步 CPU 分配量变化 | 判定 |
|---|---:|---:|---:|---:|---|
| 初筛 | 4.819 ms | 2.847 ms | 1.693× | −24.9% | 保留候选 |
| 复测 1 | 2.429 ms | 1.974 ms | 1.230× | −24.9% | 波动超限 |
| 复测 2 | 2.845 ms | 2.234 ms | 1.273× | −24.9% | 波动超限 |

**正确性通过，性能未确认。** 两个随机种子的四项数值检查全部通过，每步 CPU 分配量减少约 3 MiB。两次复测的加速比相对初筛偏差都超过 5%，达到复测上限后停止，记录为 `target_confirmed=false`。可查阅[精简实验记录和源码摘要](examples/hyperinfrarsi/python/offline/evidence.json)。CPU 分配量无法说明 NPU 峰值显存，这两组数据也不能用于推断八卡加速比。

### 如何运行 CPU 源码模式

准备 [HyperParallel 指定版本](https://github.com/mindspore-ai/hyper-parallel/tree/6c7d5462017fa1d025bc54aec34869229924100e) 的干净检出，在本地设置 `HP_ROOT` 或传入 `--hp`，安装 CPU PyTorch 和训练依赖。请在可信隔离环境运行，`--trust-python` 会以当前用户权限执行负载和生成的代码。源码检查与 MCP 权限无法替代系统沙箱。

```sh
python -m graph_rsi api-multi --write-pass --trust-python --workload-py examples/hyperinfrarsi/python/concat_readout.py --out runs/team-cat --max-rounds 3
```

默认的 [离线生成器](graph_rsi/backends/simulation/synthesis.py) 根据图和反馈演示重复计算复用与拼接展开。要看真实模型在 CPU 上怎样修订源码，可阅读[模型实验与复现限制](docs/graph-rsi-multi-validation.md)。显式选择 `--backend openai` 或 `--backend codex` 会将角色获准查看的证据和源码交给模型服务，可能产生费用。

可用 `python -m unittest discover -s tests -p "test*multi*.py" -v` 核对角色隔离、反馈改稿和 Skill 复用。缺少训练依赖时，部分 CPU 测试会跳过。详见 [API 与权限配置](docs/graph-rsi-api-multi.md) 和 [Pass 编写、验证与复盘](docs/graph-rsi-pass-author.md)。
