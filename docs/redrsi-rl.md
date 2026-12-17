# RedRSI-RL 如何让下一轮实验少走弯路

[调研总览](../README.md) · [对照阅读 ForgeTrain](forgetrain.md) · [源码快照](https://github.com/redai-studio/RedRSI-RL/tree/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e) · [技术报告 PDF](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf) · [离线核验及复跑步骤](verification.md)

两个智能体同时改进一套训练代码。一个优化算子，一个优化跨卡通信。二者恰好改了同一份模型文件，各自测试都能跑，合并时却冲突了。如果下一轮照旧分工，时间很可能又花在解决冲突上。

RedRSI-RL 把这类损失也记录下来。它有两个目标，**让强化学习训练的每一步更快，也让有限时间里能试完的有效方案更多**。

[技术报告](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)署名为小红书 RAI Studio 的 RedRSI Team，作者单位还包括上海交通大学和北京大学。本文按公开提交 `ad8ba7b` 解释实现。论文真机数字、公开代码中的默认行为和本仓库的离线观察分别列出。

**先说结论。** 这个系统能把实验结果写进经验库，改变下一次大模型收到的任务，也能调整下一轮有多少个分支、分别改哪些文件、怎样申请设备。控制这些调整的部分规则由开发者写在 Python 里。公开版本没有展示每轮都重写 `SKILL.md` 的过程。

**阅读路线**　[架构与入口](#architecture) → [角色与权限](#agents) → [并行实验与合并](#dag) → [验收及代码去留](#gates) → [经验如何读写](#memory) → [一条经验的实际去向](#trace) → [工作流如何改变](#evolve) → [论文结果](#results) → [审计与借鉴](#audit)

<a id="architecture"></a>
## 一、同一轮实验会留下三种成果

一次“实验轮次”可以并行试多套改法，也可能运行多次训练。这里的 Step 1、Step 2 指优化系统的轮次，训练程序自己还有参数更新步数。分析日志时要先分清这两种计数。

```mermaid
flowchart TD
    U["用户目标、任务配方、目标代码仓库"] --> C["RSIController 准备验收，测基线"]
    C --> S["确定当前阶段及必须通过的检查"]
    S --> P["规划 Agent 提出文件级方案"]
    W["本轮工作流和资源配置"] --> D["调度各分支开发和小规模试验"]
    P --> D
    D --> V["合并候选，完整验证"]
    V --> A["代码结果：工作版本和已验证最佳版本"]
    V --> B["经验结果：近期记录和长期经验库"]
    V --> T["过程结果：失败原因、冲突、设备等待"]
    A -.->|下一轮的开发起点| P
    B -.->|检索并拼入提示词| P
    T --> E["阶段决策和流程调整"]
    E -.->|更新阶段目标| S
    E -.->|更新任务图| W
```

三条反馈共享同一轮测量结果，更新的对象各不相同。一次改动可能修好启动问题、值得继续开发，但还无法参与性能排名。另一次改动虽然被拒绝，却暴露了两个分支总是改同一文件，下一轮仍可以据此调整分工。

### 1.1 从哪个入口开始读代码

| 模块 | 收到什么 | 内部工作和输出 |
| --- | --- | --- |
| [任务配方](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/recipes/dapo_math500/redrsi.yaml)和[命令入口](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/redrsi_cli.py#L260-L374) | 目标仓库、设备、编程模型、优化目标、验收方式 | 解析参数，组合运行配置。不同输入可以复用现成检查，或请求系统生成检查 |
| [`cli_launcher.py`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/cli_launcher.py#L833-L1012)和[`run_rsi.py`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/run_rsi.py#L112) | 启动或恢复请求 | 前台路径直接调用控制器。后台路径可把配置保存后交给独立工作进程，恢复时重新载入检查点 |
| [`RSIController`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L287-L418) | 当前运行目录、目标代码、种子工作流 | 初始化编程模型客户端、经验库、调度器、工作流演化器和可选的 Relax 客户端。把种子复制成此次运行使用的 `workflow.yaml` |
| [检查准备与基线](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1950-L2015) | 当前任务的检查脚本、原始代码 | 创建初始状态，检查验收入口，探测 Relax。首次运行对原版做完整评估，恢复任务时可沿用保存的状态 |
| [`metrics_schema.py`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/metrics_schema.py#L63-L138)和[Web 页面后端](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/webui/server.py#L389-L514) | 当前状态、指标定义和实验文件 | 组织展示字段、单位、曲线及各节点记录。查证一个结论时，还应回到原始结果和日志 |

### 1.2 为什么启动时先决定“现在能做什么”

[`_ensure_agent_stage_plan`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1041-L1095)在缺少计划时，读取代码目录摘要，把任务、目标、基线运行状态和速度交给 [`plan_stages_with_agent`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/plan_agent.py#L74-L146)。每个阶段都有目标和必须满足的检查项，称为 `required_subgates`。

| 基线现状 | 控制器如何选起点 | 这么选的理由 |
| --- | --- | --- |
| 程序跑不起来 | 必要时在开头插入只要求 `smoke` 的修复阶段 | 没有完成训练的程序，速度无法解释 |
| 程序能跑，数值还没对上 | 寻找暂不要求 `perf` 的阶段 | 先定位参考输出和训练输出的差异 |
| 启动和数值都通过 | 定位到第一个包含性能要求的阶段 | 把预算留给吞吐和延迟优化 |

`smoke` 表示基本运行检查，`parity` 表示与参考结果对齐，`perf` 表示性能检查。究竟比对哪些量、允许多大差异，取决于所用的验收程序。

<a id="agents"></a>
## 二、到底有几个 Agent，哪些部分是代码在做决定

先看谁真的调用了大模型。名字含有“规划”或“演化”的组件很多，职责各不相同。下表按调用点区分。

| 角色 | 何时被调用 | 输入和交付物 |
| --- | --- | --- |
| [PlanAgent](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/plan_agent.py#L865-L968) | 从自然语言目标生成验收程序时 | 从目标和仓库提取检查要求，生成并验证脚本。可按反馈修复自动生成的检查 |
| [Stage Architect](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/plan_agent.py#L109-L148) | 需要制定阶段计划时 | 把大任务拆成多个阶段，给每个阶段指定目标和检查要求 |
| [`plan_root`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1642-L1686) | 每轮默认的第一个节点 | 读取当前阶段、最佳指标和检索到的经验，提出具体到文件的修改计划 |
| [`explore_*`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1688-L1764) | 各开发分支 | 读取规划结果和本分支职责，修改候选工作目录，输出策略标签、修改摘要和参数 |
| [Stage Evolver](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1104-L1174) | 整轮评估后 | 根据错误日志、通过的检查、代码变化和调度指标，判断是否调换阶段或重新规划 |
| [WorkflowEvolver](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L137-L215) | 控制器处理完阶段反馈后 | Python 规则接收本轮指标和原任务图，生成下一版分工、资源配置及变更理由 |

### 2.1 不同角色怎样共享同一个模型

[`CodexClient.complete`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/codex_api/client.py#L239-L350)接收 `agent_id`、系统提示、当前任务、工作目录和写入选项，再根据配置选择 CLI、HTTP 模型后端或离线合成器。离线实现用确定性的条件和关键词构造回答，适合检查调用顺序与状态传递。

| 机制 | 源码中的具体做法 | 实际边界 |
| --- | --- | --- |
| 区分角色 | `agent_id` 标记调用方，提示词定义任务 | 可以共用基础模型。一个名字不等于一台独立机器或一个常驻进程 |
| 区分上下文 | [取最近对话](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/codex_api/client.py#L239-L250)时保留本角色、`plan_root` 和 `coordinator` 的相关历史。阶段决策调用设 `include_history=False` | 角色之间有选择地共享信息。关掉历史后仍可显式传入诊断和指标 |
| 区分工作目录 | 开发分支在独立 Git worktree 中处理候选，规划者的默认调用不请求写入 | 不同分支不会直接在同一份候选文件上工作。文件系统权限仍需执行环境保证 |
| 区分写入方式 | [CLI 适配器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/codex_api/client.py#L556-L614)根据写入选项组装命令。HTTP 模式可由控制器解析 `file_edits` 后落盘 | 路径约定、角色提示和系统级只读挂载提供的保障不同 |

[默认工作流](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/workflow/default_workflow.yaml)包含 `scope_globs`，用于描述每个分支负责的文件。公开版的[离线分支提示](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1743-L1764)显式列出了范围，真实开发分支的[提示模板](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1692-L1717)主要传入角色、工作目录、目标、检查脚本和总体方案。单靠 YAML 里的范围字段，无法证明真实后端只修改了这些文件。还要检查实际差异。

举例来说，分支 A 可以读到规划者对通信瓶颈的判断，分支 B 在自己的目录里修改算子。两个分支共享了计划，候选文件却分开存放。要判断“隔离”是否成立，应分别检查上下文、文件目录和工具权限。

### 2.2 Skill、Prompt 和工作流分别写在哪里

该提交没有随项目提供角色专用的 `SKILL.md`。主要行为要求写在控制器和评估模块的提示词中，任务顺序写在 YAML，历史记录则通过 Python 在调用前取出。下面是按真实字段压缩后的中文示意，方便理解两次调用之间传递什么。

```text
规划者收到
  当前任务和阶段目标、目标代码位置、验收项
  已验证的最好成绩、最近三轮记录、相关历史经验
规划者交付
  本轮要动哪些文件，准备验证什么改法

开发者收到
  分支角色、独立工作目录、当前阶段、检查脚本路径、上游计划
开发者交付
  工作目录中的实际改动，以及策略名、摘要、参数
```

[开发者的真实提示模板](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1695-L1717)要求读仓库、修改真实文件、避免伪造基准、保持差异可审查，并返回结构化摘要。审计时可以对照 `selected_strategies`、`summary`、`knobs` 和 Git 差异。仅有一份看起来合理的 JSON 不能证明代码已生效。

<a id="dag"></a>
## 三、沿默认工作流跑完一次并行实验

[`default_workflow.yaml`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/workflow/default_workflow.yaml)描述的是一张有向无环图（DAG）。一个节点只有等依赖的节点完成后才能启动。两个探索节点之间没有依赖，因此可以同时执行。跨轮反馈发生在图外。

```mermaid
flowchart TD
    P["plan_root 制定计划"] --> A["explore_0 改算子"]
    P --> B["explore_1 改通信与并行"]
    A --> C["probe_0 申请 2 卡做小测试"]
    B --> D["probe_1 申请 2 卡做小测试"]
    C --> M["merge_mvcc 合并可用改动"]
    D --> M
    M --> V["verify_full 申请 8 卡验证组合"]
    V --> E["evolve_dag 在时间线上标出阶段"]
    E --> T["控制器取得全轮数据后调用演化器"]
    T -.->|下一轮| P
```

图中卡数是默认资源请求。实际设备分配还取决于可用池、验证脚本和后端。离线运行也会出现这些节点，看到 `verify_full` 不能直接推断有八张设备执行了真实训练。

以 `probe_0` 为例，[配置文件](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/workflow/default_workflow.yaml#L30-L36)用 `depends_on` 指定它等待哪一个开发节点，用 `resources` 描述卡数、设备亲和性和预计耗时。[YAML 读写模块](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/yaml_lite.py#L393-L418)把文件变成 Python 数据结构，演化器随后可以直接改这些字段并保存快照。

### 3.1 怎样让并行分支互不覆盖

[`DAGResourceScheduler`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L546-L598)解析任务图，检查循环依赖，根据各节点到任务尾部的预计耗时计算优先级。[执行循环](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L651-L764)反复找出已经就绪的节点，结合整机请求和优先级安排到线程池。申请不到设备的节点暂时等待，已完成的节点释放资源。

[`BuddyGPUAllocator`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L168-L247)按设备池中的顺序挑选连续且对齐的编号块。例如两卡请求优先分到相邻的一对。整机请求等得过久时，分配器会暂缓接收小任务，让空闲卡逐渐凑齐。这里的碎片率是根据申请成功、空闲数量和能否凑出所需块估算的调度指标，与模型显存碎片率含义不同。

[`_allocate_namespace`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L599-L649)为任务分配可见设备、分布式端口、推理服务端口段和 Triton 编译缓存目录。开发分支有各自的 Git worktree，小测试沿用上游开发者的目录，完整验证沿用合并产生的目录。这样能回答一个容易忽略的问题，测量的到底是哪份代码？

### 3.2 什么时候提前停止一个候选

[小规模检查](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1781-L1821)在当前分支调用 `rung="probe"`。判断有先后顺序。

1. 如果已通过最终检查、已满足当前阶段，或者通过的检查项严格增加，先保留候选。
2. 其余候选再按当前必需项判断。需要启动却启动失败，需要对齐却不一致，或需要性能且加速比低于当前最佳的 90%，都可能中止。
3. 把判断、分数、实际修改文件和工作目录传给合并节点。

例如，基线原来连启动都失败，某个候选刚修好运行入口。即使还没有可靠吞吐，它也可能满足当前阶段，获得继续开发的机会。把 90% 理解成对所有阶段生效的硬淘汰线，会漏掉这条路径。

### 3.3 两个分支都通过，怎么合并

[合并器 `WorktreeMVCC`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L325-L475)先按小测试速度排序，再对候选两两检查重叠文件，用共同起点和两份修改做三方合并。

| 发生的情况 | 代码如何处理 |
| --- | --- |
| A 改算子文件，B 改通信文件 | 将各自改动复制到独立的合并目录 |
| 两者都改同一个 Python 文件 | 使用 `git merge-file` 尝试三方合并。重叠文件不一定产生冲突 |
| 两者都改 `rsi_optim_config.json` | 合并策略列表，按键比较参数。双方把同一键改成不同值时，优先保留排名靠前的版本并记录冲突 |
| 一部分文本改动无法合并 | 记录冲突文件和候补分支。合并按文件进行，最终要以合并目录的实际差异为准 |

[完整验证](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1845-L1927)对合并结果重新测试。若真实后端存在上游合并记录，却没有任何合入的分支和文件，就直接记录拒绝，避免把原版重新测一次算到候选名下。即使文本无冲突，两个分支也可能同时改变张量布局和通信顺序，合起来仍需检查。

### 3.4 Relax 如何减少一次实验的启动成本

模型已经加载到设备上时，进程重启还要重复加载权重、初始化通信和预热。若 [Relax 控制服务](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L393-L433)可用，控制器会在完整验证路径中尝试运行时更新。

- [五类尝试](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L711-L889)覆盖算子代码热替换、训练词元打包、并行拓扑、SGLang 推理资源上限以及生成端权重同步频率。各项是否能执行取决于服务和目标是否可用。
- [两阶段更新](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L434-L564)先提交目标、候选值和期望版本，请服务生成计划，再申请应用，等待回执。检查版本可以避免用过期状态覆盖近期变化。另有[显式回退接口](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L565-L606)。
- 服务离线时跳过热调优，仍能走普通验证。收到“已应用”只说明配置被接受，端到端收益还需要测量。

**容易混淆的分数来源。** 在[一条回执解析路径](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L547-L551)中，更新成功却缺少速度字段时可能使用 `0.025` 作为缺省增益。[评估器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/gate_runner.py#L599-L618)在未直接得到 `speedup`、有性能数值、启动与精度通过等条件下，还可能把正的热调优增益计入加速比，增益上限为 0.25。审核时应分别查原始步时、服务回执和最终分数，避免重复计算。

<a id="gates"></a>
## 四、一个方案能继续开发，为什么还不一定是最佳版本

### 4.1 谁定义检查，谁执行检查

[`PlanAgent.synthesize`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/plan_agent.py#L865-L1064)可以把自然语言目标变成检查套件。生成过程中会检查文件是否齐全、Python 语法、能否按指定参数运行、返回的 JSON 是否符合约定。失败信息可以进入下一次生成请求。对于已有的人工脚本，[`gate_runner.py`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/gate_runner.py#L103-L179)有单独的准备路径。

[`execute_gate_chain`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/gate_runner.py#L661-L748)依次执行已启用的检查。自动生成的套件能按照当前阶段选择子项，人工提供的必过检查仍要执行。多个检查并存时，执行器汇总通过状态和最大误差，性能字段来自带性能数据的结果。对照实验要固定检查版本，尤其要弄清多个脚本中哪份结果提供了分数。

[`_normalize_eval_subgates`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1258-L1318)再统一字段。启动失败时不能同时宣称精度或最终验收通过。数值未对齐时也不能最终通过。`stage_accepted` 按当前必需项计算，`final_accepted` 还依赖评估器返回的总判定。若评估器本身漏读了指标，仅靠字段整理无法补齐这些证据。

### 4.2 为什么保存两个提交指针

[控制器的版本选择](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2094-L2168)维护两条记录。

| 字段 | 哪些情况会推进 | 下轮如何使用 |
| --- | --- | --- |
| `working_commit` | 有实际修改、原有通过项不退步，并扩大通过范围或满足不要求性能的当前阶段。刷新最佳时也更新 | 作为可继续修复和开发的代码版本 |
| `verified_best_commit` | 通过最终验收，同时为首次通过、通过范围扩大或主评分更高等情况，且有可提交的候选 | 标记经过最终检查的最佳实现，便于复核和交付 |

例如，第一轮只修复了启动崩溃，第二轮修正了梯度，第三轮才取得可比较的速度。两个指针让前两轮的工作可以保存，又避免把“能运行”误报成“最快”。即使候选进入长期记忆，仍要单独核实它是否成为最佳提交。

### 4.3 运行中谁能修复检查程序

[阶段决策模块](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1119-L1209)会把各节点错误摘要、当前阶段、剩余阶段、通过项、历史最佳成绩和调度数据拼入提示词。若检查脚本不接受调度器规定的参数，或错误要求候选必须先提交，它可申请修复检查程序。[修复路径](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L682-L752)查找 `agent_goal` 类型的自动生成检查，将证据交给 [`PlanAgent.repair_gate`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/plan_agent.py#L740-L808)。找不到这种检查时会记录跳过。

这是与 ForgeTrain 很有价值的区别。ForgeTrain 论文要求开发阶段冻结验收脚本。RedRSI-RL 允许修复特定的自动生成脚本，并保留人工检查。若验收代码发生变化，建议用同一份独立测试重新测量新旧版本，避免把测量方法变化算成性能提升。

<a id="memory"></a>
## 五、实验结果到底写到哪里，怎么返回 Agent

[技术报告第 3.1 节](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)描述两类团队知识。一类是跨训练任务的生产经验，按模型、设备、序列长度等查找配方和数值问题。另一类是 RSI 自身的调优与组织经验，包含阶段变化、分工安排和走不通的方向。下面只按公开代码可追踪的接口解释，无法从仓库确认内部生产服务用了哪款数据库。

```mermaid
flowchart TD
    R["第 N 轮结果"] --> S["本次运行的详细记录，含策略和误差"]
    R --> L["write_lesson 写入本地长期经验库"]
    S -->|最近三轮| P["组装下一轮的规划提示词"]
    L --> Q["按任务和阶段检索"]
    X["可选外部 Memory Skill"] -->|只看到查询接口| Q
    Q -->|合并后最多五条| P
    P --> A["plan_root 调用模型"]
    A --> E["开发分支读取规划结果"]
    A --> C["检查回答中是否出现经验 ID"]
    C --> I["memory_audit.jsonl"]
```

### 5.1 两个同名文件，内容完全不同

| 路径 | 什么时候写 | 下一轮怎么读 |
| --- | --- | --- |
| `<run_dir>/experience_bank.json` | 每轮先向内存列表追加一条详细记录，[保存检查点时写盘](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1396-L1407) | [规划提示词](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1650-L1665)直接取最后三条，包含策略、步时、吞吐、误差、是否通过与是否改善 |
| `memory/experience_bank.json` | [`write_lesson`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L225-L270)把精简记录插到前面，并尝试持久化到仓库中的 JSON | [初始化时载入](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L31-L80)，按任务相关性检索。后续使用同一份经验库的任务也能读到 |
| `<run_dir>/memory_bank_writes.jsonl` | 将本次运行新增的长期条目单独追加一份 | 用来核查哪一轮写了哪一个 ID |
| `<run_dir>/memory_audit.jsonl` | 记录查询、命中、写入及显式引用 | 可把查询结果与下一次请求、回答对应起来 |

`<run_dir>` 表示某一次优化任务的输出目录。近期记录保存了这次尝试用了哪些策略，长期记录更像按任务建立的索引。若要找失败根因，还要查发生错误的那个节点。

### 5.2 长期库里有多少真正可复用的经验

我按固定提交的[原始 JSON](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/memory/experience_bank.json)统计，避免把运行后追加的本地记录也算进去。

| 来源 | 条数 | 能从记录中知道什么 |
| --- | ---: | --- |
| `verl-project/verl` 的 PR | 300 | 可作为外部项目的实现线索 |
| `THUDM/slime` 的 PR | 300 | 可作为其他训练系统解决相关问题的参考 |
| `rsi_lesson` | 53 | 33 条 `promoted`、17 条 `accepted`、3 条 `rejected` |
| 合计 | **653** | 条数不能直接代表适用于当前任务的有效经验数 |

[写入调用](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2259-L2274)根据是否改善、是否通过，把结果标为刷新最佳、通过但未刷新、拒绝。53 条自生成记录的摘要都采用相同的四项格式，包含提交、启动状态、对齐状态和每秒词元数。举例来说，[三条拒绝记录](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/memory/experience_bank.json#L112-L156)显示启动和对齐均失败，无法仅靠摘要判断是依赖缺失、输入错误，还是优化代码本身出了问题。

<details>
<summary>在 RedRSI-RL 仓库根目录复核这组统计</summary>

以下 Python 片段只读取 Git 中指定提交的文件。检出目录需要包含该提交，运行后不会把新经验写回仓库。

```python
import json
import subprocess
from collections import Counter

ref = "ad8ba7bac6747e849553eeb49ab87dcdd6450c6e"
raw = subprocess.check_output(
    ["git", "show", f"{ref}:memory/experience_bank.json"]
)
records = json.loads(raw)["records"]
print(len(records))
print(Counter(r["source"] for r in records if r["kind"] == "pr"))
print(Counter(r["outcome"] for r in records if r["kind"] == "rsi_lesson"))
```

</details>

### 5.3 从几百条记录中选哪五条

[`MemoryBank.query`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L145-L213)的本地打分可以手算。查询由任务名、用户目标、当前阶段目标组成。历史记录则取标题、摘要、标签和来源。两边转成不重复的词集合。

1. [分词函数](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L35-L36)只识别长度至少为 2 的英文字母、数字和下划线组合。纯中文查询容易没有有效词，建议保留模型名、算子英文名和错误码。
2. 查询有有效词时，用共同词数除以查询词数。没有交集的记录先排除。查询没有有效词时使用统一的基础分 0.1。
3. 匹配到的 `rsi_lesson` 额外加 0.25，失败记录也享受这一权重。分数表示文本相关性，不能当成成功概率。
4. 本地候选按分数排序，外部返回的记录排在本地结果前面，再截断到上限。默认规划调用的上限是五条，并未对内外来源的分数做统一重排。

举个例子，查询为 `MoE GEMM kernel optimization`，某条本地经验命中四个词中的三个，基础分为 0.75。如果它来自 RSI 自动写入的记录，分数会变成 1.00。即使该条曾被拒绝也一样，需要保留结果标签和失败原因，避免把弯路当作推荐做法。

### 5.4 外部 Memory Skill 是一个怎样的接口

[`_query_skill_backend`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L90-L143)支持两条可选查询路径。可以把它接到同一台机器上的检索脚本，也可以接到团队共享服务。称为“外部”只表示检索由另一个程序提供。

| 入口 | 控制器如何调用 | 适合对接什么 |
| --- | --- | --- |
| `REDRSI_MEMORY_SKILL_CMD` | 启动命令，把 JSON 经标准输入送入，读取标准输出 | 查询本地 SQLite、实验文件或向量索引的脚本 |
| `REDRSI_MEMORY_SKILL_URL` | HTTP POST 查询，配置 `REDRSI_MEMORY_SKILL_TOKEN` 时可带认证信息 | 团队沉淀的训练配方、算子经验和故障案例服务 |

示意请求如下。默认总上限为 5 时，公开代码向每个已配置的外部通道请求最多 2 条。

```json
{"query":"dapo_math500 actor kernel overlap","top_k":2}
```

接口可以返回列表，或用 `results` 包装列表。下面的内容仅为接口示例。

```json
{
  "results": [
    {
      "id": "example-17",
      "source": "team-library",
      "title": "检查通信等待位置",
      "summary": "合并与参数同步相关的改动后，先确认首个消费者和数据就绪事件，再测端到端吞吐。",
      "score": 0.82
    }
  ]
}
```

返回记录经过[格式化](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L272-L280)，每条带 ID、来源、种类、标题及至多 220 个字符的摘要。控制器把它们放入规划者的提示词，再把规划结果交给各开发分支。公开的 `write_lesson` 写向本地 JSON 和本次运行日志，未看到对应的外部写回调用。若接入团队服务，还要另外安排发布、去重和验证流程。

<a id="trace"></a>
## 六、追踪一次真实发生的“写入 → 命中 → 决策”

下面的日志来自[本仓库已有的三轮离线对照](verification.md)。它使用仓库自带的 DAPO 样例、离线编程后端和合成评分。没有连接真实模型、GPU、NPU 或 Relax 服务。以下 ID 只属于那一次运行，重新执行会生成新 ID。

### 6.1 第一轮留下的记录到底有没有送到第二轮

| 核对位置 | 实际观察 | 可以得出的结论 |
| --- | --- | --- |
| 第一轮 `memory_bank_writes.jsonl` | 追加 `rsi_bd453cfa4a9c`，标记为 `promoted`，模拟分数 1.8778 | 经验被写入本次运行的记录 |
| 第二轮 `memory_audit.jsonl` | 排名第一的是 `rsi_bd453cfa4a9c`，来源为本地 JSON | 这条记录被检索到 |
| `node_details/step_002_plan_root.json` | 同一 ID 出现在 `prompt` 中，另有第一轮的完整策略列表 | 规划请求确实带上了长期摘要和近期结果 |
| 该文件的 `cited_memory_ids` | 空列表 | 回答没有明确引用这条 ID，不能据此断言采用了其中的建议 |
| 第三轮规划请求 | 第一个命中 `rsi_4aaf13a391ce` 来自第二轮，第二个命中来自第一轮 | 近期实验可以继续影响后面几轮的输入 |

[引用记录的实现](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1665-L1678)只检查模型回答中是否出现命中的 ID，然后调用 [`mark_cited`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L215-L223)。出现 ID 可能只是复述，没出现 ID 也不等于完全忽略。要证明使用效果，至少还要查下一步改了什么，最好做去掉该信息的对照。

### 6.2 为什么第二轮规划结果多了一项算子融合

第一轮开发分支的汇总策略中已有 `fused_rmsnorm_swiglu_epilogue`。第二轮，规划者收到了这份详细记录。[离线后端](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/codex_api/client.py#L803-L820)在输入里查找关键词，遇到 `rmsnorm`、`swiglu`、`fuse` 或 `fusion` 就加入该融合方向。

我对第二轮保存的提示词做了一次**只读文本对照**。保持其余文字不动，按源码重新统计四组关键词有几组匹配。该轮没有额外的人工指令。

| 输入变化 | 命中的策略组数 | 哪条信息起了作用 |
| --- | ---: | --- |
| 完整提示词 | 4 | 矩阵乘法、注意力、融合、生成与通信重叠 |
| 删掉长期经验检索段 | 4 | 其余内容仍覆盖四组词 |
| 删掉最近实验记录 | 2 | 只剩矩阵乘法和生成与通信重叠 |
| 仅去掉那项融合策略名 | 3 | 少了融合方向 |

这说明在本次离线样例中，近期记录里的策略名足以触发一条匹配规则。这里只重算了关键词分支，没有重跑训练，也没有衡量模型是否理解了失败原因。三轮的合成分数均为 1.8778。

<details>
<summary>从自己的离线日志复核提示词和策略匹配</summary>

按[离线核验步骤](verification.md)完成三轮后，在包含 `traces/` 的目录运行下列 Python。它只读取日志，输出中没有原始对话。已有经验、任务名称和上游代码版本都可能影响结果。

```python
import json
import re
from pathlib import Path

run = Path("traces/evolve")
rows = [json.loads(line) for line in
        (run / "session_history.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()]
turn = [r for r in rows if r["agent_id"] == "plan_root"][1]
assert turn["backend"] == "offline" and not turn["applied_steering"]
p = turn["prompt"]
marker = "[MEMORY BANK RETRIEVAL"
tail = "Inspect the repository"
assert marker in p and tail in p and "and recent experience " in p
variants = {
    "all": p,
    "without_retrieval": p[:p.index(marker)] + p[p.rindex(tail):],
    "without_recent": re.sub(r"and recent experience [^\n]*", "", p),
    "without_tag": p.replace("fused_rmsnorm_swiglu_epilogue", ""),
}
groups = ("gemm|moe|grouped", "flash|attention|kv",
          "rmsnorm|swiglu|fuse|fusion", "rollout|sglang|overlap")
for name, prompt in variants.items():
    print(name, sum(bool(re.search(g, prompt.lower())) for g in groups))

detail = json.loads((run / "node_details/step_002_plan_root.json")
                    .read_text(encoding="utf-8"))
print("hits", [h["id"] for h in detail["memory_hits"]])
print("explicit citations", detail["cited_memory_ids"])
```

</details>

<a id="evolve"></a>
## 七、谁把新经验变成了新工作流

很多读者会先找 `evolve_dag` 节点。在[节点执行器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1928-L1945)里，这个节点只返回状态和目录，方便在时间线上标记。真正的决策发生在一轮调度完成后。[控制器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2169-L2199)先向阶段决策模块询问下一步，处理检查程序的修复请求，再把本轮结果交给工作流演化器。

### 7.1 大模型决定下一阶段的目标

[`_agent_evolve_stage_plan`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1104-L1255)给模型看本轮启动和数值状态、阶段和最终验收状态、代码变更摘要、探测与验证失败日志、已经停留的轮次和调度统计。它要求模型给出结构化决定，控制器解析并执行。解析失败时默认留在当前阶段。

| 返回的决定 | 接下来会发生什么 |
| --- | --- |
| `stay` | 继续处理当前阶段的目标，例如修复还没有解决的数值偏差 |
| `advance` | 有后续阶段时向前推进。由不要求性能切到要求性能时，会重新评估当前代码 |
| `replan` | 提供有效的新阶段列表时替换原计划，重置阶段索引和停留轮次，保存计划 |
| `evolve_gate` | 对符合条件的自动生成检查提交修复反馈，记录理由。是否还要推进阶段由当前通过情况决定 |

控制器为这次决策显式传入现场证据，并关掉普通会话历史。它与下一轮 `plan_root` 读取最近三轮和长期知识的方式不同。

### 7.2 Python 决定下轮怎样组织实验

[`SchedulerTelemetry` 的构造](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L766-L805)把时间、资源与代码冲突汇总成一组数值。[工作流演化器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L158-L371)结合这些数据和是否取得进步来修改任务图。下表列出默认阈值和主要分支。

| 信号 | 动作 | 读代码时要注意 |
| --- | --- | --- |
| 有探索节点却缺少小测试 | 补入默认两卡的预筛节点 | 先补缺失节点，再考虑其他分支 |
| 等整机设备的时间占本轮耗时 **超过 18%** | 把普通多卡小测试降到一卡 | 恰好 18% 不触发，显式整机测试和完整验证保留 |
| 存在合并冲突或冲突文件 | [按仓库模块重分范围](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L415-L433)，调整角色和对应小测试 | 最终还要看每个分支实际修改了什么 |
| 连续两轮未改善、至少两个分支且无冲突 | [合并相邻分支的部分责任范围](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L435-L463) | 同一个分支可以同时看相关模块，分支数可能不变 |
| 未改善且调度碎片率低于 35% | 未达上限时增加一个分支，默认最多四个 | 这是扩展分支的优先判断 |
| 碎片率超过 45% 或小测试中止率超过 70% | 上一判断未触发时缩减一个分支，默认至少一个 | 不能把这些条件理解成同时触发的独立操作 |
| 首轮结束，尚有分支扩展空间 | 在对应开关开启且前述分支数规则未触发时，主动增加一个方向 | 因此第一轮即使成绩变好也可能扩展 |
| 从本轮开始到第一次分配设备的等待超过默认 2 秒 | 收紧计划节点中的超时配置 | 修改了配置字段，并不能证明实际推理时间已经减少 |

**回退规则优先处理。** [历史最佳工作流](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L158-L209)优先考虑本轮是否满足它定义的通过条件，再比较速度。丢掉通过状态，或加速比低于历史最佳的 95%，都可能计作退步。连续两轮退步且当前版本不同于最佳版本，就复制历史最佳任务图并分配新版本号。这里恢复的是分工和资源安排，代码提交由第四节的逻辑另行选择。

[结构检查](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L103-L135)要求存在探索与验证节点、依赖目标存在、图中没有环。它不逐条证明所有候选必经指定验证路径。若检查失败，保留旧图并记录失败原因。[保存逻辑](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L343-L371)和[快照写入](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L526-L538)留下新图及差异。下一轮[调度器实际接收](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2058-L2063)的是更新后的 `workflow_dict`。因此，验收一个“流程真的改了”的说法，还要查下一轮节点启动事件。

### 7.3 离线日志中的 W1、W2 和 W3

| 轮次 | 实际使用 | 探索分支 | 结束时发生的事 |
| --- | --- | ---: | --- |
| 1 | W1 | 2 | 首轮后主动扩展，生成 W2。阶段也从调整生成并发，转向训练算子和权重同步重叠 |
| 2 | W2 | 3 | 未刷新成绩，调度碎片率为 0，扩展到四个分支，生成 W3 |
| 3 | W3 | 4 | 连续停滞且没有冲突，合并部分模块范围，生成 W4 |

[控制器的日志写法](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2224-L2272)解释了一个容易读错的细节。`dag_gantt.json` 记录刚执行完的 `from_version`，`steps.jsonl` 和长期经验标题写入 `to_version`。所以第一轮记录中的 `wf=W2` 指向下一版，第一轮实际跑的是 W1。这里的 W4 只完成了生成。

[固定流程对照](verification.md)三轮始终运行两个分支，分数与动态组相同。动态组共启动 9 个分支，固定组为 6 个。因此下一步要比较同样时间或设备预算内，哪种方式能更早找到有效实现。固定组复跑时需要的兼容修补也记录在核验页中。

<a id="results"></a>
## 八、分别衡量实验效率和训练性能

下列结果均来自作者[技术报告](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)中的实验，未在本次调研中复现真机结果。各子节的模型、预算和指标要分别解读。

### 8.1 多开几个 Agent，实验就能做得更快吗

[技术报告](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)第 4.4 节在 Inkling-2-Mini 上做了 20 分钟、10 轮实验。首轮发现多个分支在共享的模型定义上发生冲突。系统随后把工作拆到专家模块、卷积与注意力、归一化与输出层、配置等不同范围。候选先跑小规模检查，明显有问题的提前停掉。

| 观察什么 | 直接并行 | 完整流程 |
| --- | ---: | ---: |
| 有效候选 / 总候选 | 8 / 15 | 23 / 27 |
| 中途失败比例 | 46.7% | 14.8% |
| 第 2 至 10 轮的合并冲突率 | 25.0% | 0% |
| 最终吞吐量，每秒处理的词元数 | 44,800 | 48,800 |

**23 个候选有效，其中 11 个被合并。** 有效只意味着它值得进一步评估。完整流程还改变了测试排程和资源安排，表 5 的差距是这些改动的合计效果。

### 8.2 历史经验能让新任务更快跑通吗

[报告第 2.2 节图 2b](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)记录了从头接入协方差裁剪强化学习算法的对照。没有先前经验的实验到第 5 轮才通过全部四项检查，使用经验库的实验在第 1 轮就全部通过。这个案例衡量的是**首次通过检查用了几轮**。它无法单独回答训练每步快了多少，也不能据此推导出某条记忆或某个外部服务的独立贡献。

### 8.3 最终训练每步省了多少时间

[技术报告第 4.2 节表 4](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)的 DAPO 任务给各方法四小时优化时间。下表是最后得到的训练程序，单步时间越短越好。

| 方案 | 测试的提案数 | 单步耗时 | 相对起点的速度 |
| --- | ---: | ---: | ---: |
| 原始实现 | — | 139.95 秒 | 1.00 倍 |
| 适配后的 InfraRSI | 10 | 127.39 秒 | 1.10 倍 |
| Codex（/goal） | 16 | 113.52 秒 | 1.23 倍 |
| RedRSI-RL | 26 | 104.39 秒 | 1.34 倍 |

相对原始实现，每步节省 **35.56 秒**，耗时约降 25.4%。相对表中 Codex 结果，每步节省 **9.13 秒**，速度约为其 1.09 倍。前者衡量整体优化成果。后者有助于判断已有编程智能体之外还能获得多少收益。

### 8.4 如果直接把好流程固定下来，还需要继续调吗

[技术报告图 11a](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)在另一个任务 Clip-Cov 上，把不同时间保存的流程从头重跑。每组都还能优化训练代码，区别在于分工流程能不能继续变化。

| 使用的流程 | 每秒处理的词元数 | 持续调整比该方案多出 |
| --- | ---: | ---: |
| 固定初始版本 W0 | 8,610 | 约 34.3% |
| 固定中期版本 W3 | 11,310 | 约 2.2% |
| 固定后期版本 W5 | 10,810 | 约 6.9% |
| 允许持续调整 | **11,560** | — |

右列按图中已取整的吞吐量计算，例如 `11,560 ÷ 11,310 − 1 ≈ 2.2%`。报告正文对 W0 和 W5 给出 34.4% 和 7.0%，与取整值计算结果略有差异。

这张表比单看加速倍数更有解释力。**一套选得好的固定流程已经能拿到大部分收益。** 后期流程 W5 从头开始还输给了中期 W3，说明不同阶段的需求可能不同。W3 是事后从已有运行中挑出的版本，获得它本身也有成本。单次终值不足以判断 2.2% 的优势能否在重复实验里稳定出现。

### 8.5 为了提速，会不会放过算错的结果

[报告附录 C](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)给了一个 16 张昇腾 910C 的例子。两次尝试的多词元预测损失偏差分别是 0.0072 和 0.0063，都超过 0.006 的容许值，因而被拒绝。这个结果依赖该任务自己的检查。

公开仓库另有一条[根据训练命令自动生成检查脚本的路径](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/redrsi_cli.py#L337-L351)。在[离线小实验](verification.md)里，我们给这个模板喂入退出码为零、却没有可比损失值的日志，发现它也可能返回通过。这个观察针对通用模板，不能用来推断论文专用检查也做了同样的判断。

<a id="audit"></a>
## 九、怎样从一份报告追到实际执行

从一次具体运行出发，先看它跑的是什么后端，再看是否能把一次决策从输入跟到结果。下表路径均相对本次运行目录，仓库级的长期经验库另列于第五节。

| 想核查的事 | 优先打开的文件 | 如何交叉验证 |
| --- | --- | --- |
| 用的是哪种编程后端 | `config.json`、`session_history.jsonl` | 以每次调用实际记录的 `backend` 为准。自动选择模式可能走不同分支 |
| 规划者实际收到了什么 | `node_details/step_002_plan_root.json` | 看 `memory_hits`、`prompt`、`response`、`cited_memory_ids`。[节点详情](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1668-L1678)会截断长文本，需要时再查会话记录 |
| 阶段和分工是否变化 | `stage_plan.json`、`workflow_history/workflow_diff_001.json`、`workflow_history/workflow_step_001.yaml` | 将变更的触发条件与 `events.jsonl` 的节点启动记录、`dag_gantt.json` 的执行版本比对 |
| 推荐版本从何而来 | `steps.jsonl`、`state.json` 和对应 Git 提交 | 工作提交、最佳提交、原始检查日志以及实际执行的训练配置应该能够对应 |
| 暂停以后如何继续 | `checkpoint.json`、`active_workflow_checkpoint.yaml`、`experience_bank.json` | [保存状态](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1344-L1407)和[恢复函数](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L498-L549)处理阶段索引、轮次、指标、经验和活动工作流。恢复前还应核对目标仓库版本 |

如果要从测试看懂实现，可以先读[双指针测试](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/tests/test_dual_pointer_promotion.py#L14-L147)里的分阶段通过与不退步要求，再看[验收脚本契约测试](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/tests/test_plan_agent_gate_contract.py#L19-L87)如何识别缺少参数、拒绝未提交候选等错误。最后用[端到端测试](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/tests/test_end_to_end.py#L204-L400)串起调度、合并、暂停、注入指令和恢复。这里引用的是测试设计，本次只复核了已有日志并运行本文的只读示例。

### 三个容易得出错误结论的地方

- **把模拟器当成真实训练。** [样例评估器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/eval_dapo_math500.py#L14-L30)能用[预设系数](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/base_evaluator.py#L258-L292)合成分数。论文第 4.1 节的编程模型与[公开配方](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/recipes/dapo_math500/redrsi.yaml)的设置也有差异。复跑样例只能验证这条样例路径。
- **把一次命中当成一次学习。** 先看经验是否写入、是否被读到、计划是否改变，再用固定预算的对照检验改变是否有益。若只想测长期库贡献，应保留最近三轮、阶段规则和工作流，只切换长期检索。
- **把工作流更新当成 Skill 自动重写。** 公开版本改变了任务图、阶段和输入上下文，分支扩缩等条件由固定代码决定。若要研究智能体修改这些条件本身，可对照 [HyperAgents](agents.md#hyperagents)。

### 如果把这些经验用于 Graph RSI

建议把“某次显存超限”分成三个层次记录。先保存原始证据，包括各卡峰值、步时、训练工作量和候选差异。再让复盘者写清假设、适用模型、可能的失败原因和下次要改的变量。最后，只有跨多个任务重复出现且经独立对照证明有效的经验，才考虑写进长期工作方法。

例如，某次参数预取令显存上升，只能确认这组配置下发生了超限。可先在相同模型和输入下缩短预取距离，保持其他条件不变。若多个留出任务都证明“先核对张量生存期再选预取距离”能减少无效试验，才有依据把它变成 Skill 的默认检查项。这是一种迁移建议，尚无本文实验支持具体的 HyperParallel 加速值。

[离线核验及复跑步骤](verification.md) · [设计真机对照](experiment.md) · [阅读 ForgeTrain](forgetrain.md) · [返回调研总览](../README.md)
