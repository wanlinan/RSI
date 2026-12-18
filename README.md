# RSI 递归自我改进｜AI 怎样改进自己的工作方法？

**RSI（Recursive Self-Improvement，递归自我改进）** 的核心是让 AI 改进自己解决问题的方法，再用这套新方法继续改进自身。

比如，编程智能体（Agent）原本改一行代码也要重写整个文件。它给自己的编辑器增加了精确替换功能。下一轮，它就能用这个功能修改自己的代码，继续完善编辑器。**这次改进的成果，成了下一次改进的工具。** [Darwin Gödel Machine 的实验](https://sakana.ai/dgm/)展示了这种做法。

本页选取了 **11 个业界与研究项目**，从自动做实验到智能体修改自身代码。读这些案例时，先看**下一轮到底继承了什么**。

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

想自己动手，可以从 [Agent 实验指南](docs/graph-rsi-agent.md) 或 [对照实验设计](docs/experiment.md) 开始。[HyperParallel 静态图优化工具](graph_rsi/README.md) 和配套 [Skill](.agents/skills/graph-rsi/SKILL.md) 演示了如何让实验反馈影响下一轮决策。已完成离线演练和 CPU 图改写验证，八卡训练收益仍待实测。
