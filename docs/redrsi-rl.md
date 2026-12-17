# RedRSI-RL 怎样用上一轮的结果，改变下一轮的做法？

[返回总览](../README.md) · [对照阅读 ForgeTrain](forgetrain.md) · [直接看 HyperParallel 的三轮实验](#hyperparallel)

假设两个 Agent 分头给训练提速。一个改算子，另一个改通信，两个方案都通过了小测试，合并时才发现它们改到了同一段代码。下一轮，是让它们重写，还是先重新分工？

小红书 RAI Studio 的 [RedRSI-RL](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf#page=6) 会同时看两张成绩单。**第一张给训练程序打分，决定哪版代码留下。第二张给实验过程打分，决定下一轮谁改哪里、先跑什么测试。** 相比 [ForgeTrain](forgetrain.md)，这里多了一条会改变实验流程的回路。

```mermaid
flowchart LR
    A["① 制订计划"] --> B["② 分头试验"]
    B --> C["③ 合起来验证"]
    C --> D["④ 记经验，调分工"]
    D -->|用经验和新分工指导下一轮| A
    style D fill:#DCFCE7,stroke:#16815D,color:#064E3B
    linkStyle 3 stroke:#16815D,stroke-width:2.5px
```

## 1. 先看两条回路在哪里接上

把第 ④ 步展开，就能看到两条返回的箭头。一条把经验送回规划，另一条把新分工送回执行。

```mermaid
flowchart TD
    U["原版代码、目标和验收要求"] --> P["规划 Agent 选方向"]
    P --> D["开发 Agent 分头试验"]
    W["本轮分工和测试顺序"] --> D
    D --> V["合并可用改动，做完整验证"]
    V --> A["训练有多快，结果对吗？"]
    V --> T["分支冲突吗？设备等多久？"]
    A --> B["保留代码，记下成败"]
    B -->|下一轮改什么| P
    T --> E["调整分工和测试顺序"]
    E -->|下一轮怎么试| W
    style B fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style E fill:#ffedd5,stroke:#c2410c,color:#7c2d12
```

**真正重复执行的是 [`core/controller.py` 中 `RSIController.run()` 的 `for step in step_iter`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2042-L2063)。** 这里一次 `step` 是一轮研发实验，里面可以跑许多步训练。把源码压缩成下面几行，就能看出两张成绩单怎样生效。以下是示意，省略了异常处理和暂停恢复。

```text
读入初始工作流 workflow_dict
在轮数预算内重复，收到停止指令就退出
    用当前 workflow_dict 派发任务，收集训练结果和过程记录
    按验收结果决定保留哪版代码，判断下一步的阶段目标
    用过程记录和实测结果更新 workflow_dict
    把本轮策略、误差、速度和结论写入经验记录
    下一轮用新的 workflow_dict 派工，规划时再读经验记录
```

有个地方容易找错。任务图末尾的 [`evolve_dag` 只是占位节点](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1928-L1945)。控制器拿到整轮结果后，才[调用 `self.evolver.evolve(...)`，保存返回的新工作流](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2169-L2199)。下一次 `execute_step` 直接使用它，新的安排才会落地。

## 2. 哪些是 Agent，哪些是程序？怎么分工？

这是[默认配置](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/workflow/default_workflow.yaml#L12-L60)里一轮的展开图。卡数是该配置申请的资源，离线演练会模拟这些任务。

```mermaid
flowchart TD
    P["plan_root · 制订计划"] --> A["explore_0 · 尝试算子融合"]
    P --> B["explore_1 · 重叠通信和计算"]
    A --> C["probe_0 · 两卡小测"]
    B --> D["probe_1 · 两卡小测"]
    C --> M["merge_mvcc · 检查与合并"]
    D --> M
    M --> V["verify_full · 八卡验证"]
    V --> E["控制器记经验、调分工"]
    E -.->|下一轮| P
```

| 谁 | 拿到什么 | 交出什么 |
| --- | --- | --- |
| [规划 Agent](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1642-L1686) | 目标、验收项、当前最佳结果、近期记录、检索到的经验 | 具体到文件的计划 `plan_response` |
| [开发 Agent](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1688-L1721) | 计划、自己的角色和独立的 Git 工作目录 | 实际改动，以及用过的策略、参数和摘要 |
| 测试、合并和验收程序 | 各分支的代码和测试要求 | 小测结果、合并冲突、完整验证指标 |
| [阶段决策 Agent](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1104-L1174) | 当前阶段、失败原因和进度 | 建议继续、进入下一阶段、重新规划，或修正自动生成的检查 |
| [流程调整程序](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L218-L284) | 冲突率、等待时间、连续几轮没有进展 | 按 Python 规则修改下一轮的任务分配 |

这些角色**不需要各自写一份 `SKILL.md`**。控制器根据任务类型拼接不同的提示词，调用模型时传入 `agent_id` 和工作目录。在线开发分支拿到自己的可写工作副本，可以同时修改同一个文件，合并时仍可能发生冲突。独立目录解决了相互覆盖的问题，不能代替操作系统的权限隔离。

控制器还区分[开发中的版本和最终通过的版本](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2102-L2167)。假设上轮连模型都加载不了，这轮可以加载了，原来通过的检查也都还通过，系统就有机会把这份进展记到 `working_commit`，留给下轮继续修。只有满足最终验收和晋级条件，才更新 `verified_best_commit`。这样不会把“终于能跑了”报成“已经提速了”。

<a id="trace"></a>

## 3. 实验结果怎么反馈给 Skill？跟踪一条记录

**接收反馈的是下一轮的规划 Agent。** 它收到的提示词中多了实验记录。项目中提到的 Memory Skill 是控制器可以调用的外部检索工具。即使没有接入外部服务，近期记录和本地经验库也能工作。

```mermaid
flowchart TD
    R["第 N 轮结束，汇总结果"]
    R --> S["本次运行的详细记录"]
    R --> L["写入本地经验库"]
    S -->|最近三轮| P["组装下一轮的规划提示词"]
    L --> Q["按任务和阶段目标检索"]
    X["可选的外部 Memory Skill"] -.->|返回相似案例| Q
    Q -->|合并后最多五条| P
    P --> A["规划 Agent 给出修改计划"]
    A --> E["开发 Agent 根据计划改代码"]
    style P fill:#dcfce7,stroke:#16815d,color:#064e3b
```

**先写入。** [控制器保留的本轮明细](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2206-L2219)包含实际试过的策略、速度、误差等，[保存在运行目录的 `experience_bank.json`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1398-L1403)。它还会[提炼一条摘要](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2259-L2274)，标记为刷新最佳、通过或拒绝，通过 [`write_lesson`](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L225-L270)写入项目的 `memory/experience_bank.json`。两个文件同名，后者可以供其他任务检索。

**再读出。** 下一轮的[规划代码](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1642-L1684)使用 `self.experience_bank[-3:]` 和 `memory_bank.query(..., top_k=5)`。前者回答“我刚试过什么”，后者回答“以前有没有做过类似任务”。两份内容与当前目标、最佳成绩一起进入 `prompt`，然后才调用 `self.codex.complete(...)`。开发 Agent 接着读规划结果。

**外部 Memory Skill 怎么接？** [适配器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L90-L143)支持通过 `REDRSI_MEMORY_SKILL_CMD` 调一个检索脚本，或通过 `REDRSI_MEMORY_SKILL_URL` 查询 HTTP 服务。例如团队可以让脚本查历史实验表，输入 `{"query":"同类模型的通信重叠","top_k":2}`，返回带编号、标题和摘要的记录。[合并逻辑](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L153-L197)优先放外部命中，再补本地结果。公开实现展示了查询外部服务和写入本地经验库，没有自动把本轮结果发回外部服务或改写 Skill 的步骤。

### 怎么确认下一轮真的用到了它？

以本仓库[三轮离线核验](verification.md)中的 DAPO 样例为例，可以分别查三处证据。

| 查哪份记录 | 这次看到什么 | 能证明什么 |
| --- | --- | --- |
| 第 1 轮 `memory_bank_writes.jsonl` | 写入编号 `rsi_bd453cfa4a9c` | 摘要存下来了 |
| 第 2 轮 `memory_audit.jsonl` | 检索结果排第一的正是这个编号 | 下一轮找到了它，但回复没有显式引用这个编号 |
| 第 2 轮 `node_details/step_002_plan_root.json` | 提示词的近期记录和新计划里都有 `fused_rmsnorm_swiglu_epilogue` | 上轮尝试过的融合方向进入了下轮计划 |

再做一步对照。只从提示词里删掉这个策略名，重新执行[离线规划器的关键词匹配](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/codex_api/client.py#L803-L820)，计划从 4 个方向变成 3 个，少的正是这项融合。**这次能追到的是近期记录影响了离线规则。** 仅凭长期经验检索排第一，还无法断定它影响了真实模型的判断。

<a id="evolve"></a>

## 4. 另一条回路怎样改分工？效果有多大？

[技术报告图 4](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf#page=7)画出了团队从集中排错到并行探索、再到联合优化的过程。哪些情况会触发调整？看[流程调整程序](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L213-L284)就能知道。以下三个条件可以直接在代码里找到。

| 观察到什么 | 下一轮怎样变 |
| --- | --- |
| 两个分支改到同一处，合并冲突 | 重新划分能改的文件范围，减少互相覆盖 |
| 凑齐所需设备的等待占比超过默认的 18% | 把允许缩小的预检改为单卡，保留必须整机执行的验证 |
| 至少连续两轮没有进展，仍有多个分支且没有冲突 | 尝试让同一个分支联合修改两个相关模块，检查单独优化时看不到的收益 |

**作者在真机上观察到什么？** [技术报告第 14–15 页](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf#page=14)记录了第一轮多个分支都改到模型定义，冲突率达到 25%。重新划分代码范围并加入快速预检后，第 2 至第 10 轮的冲突率为 0。另一组 Clip-Cov 对照中，固定初始流程每秒处理 8,610 个词元，持续调整流程达到 11,560 个。比初始流程高约 34%，比表现最好的固定流程 W3 的 11,310 个高约 2.2%。

**本仓库离线验证到什么程度？** 动态组实际启动的分支数从 2 变成 3、再变成 4，固定组一直是 2。两组模拟分数都为 1.8778。可见调度确实改变了，单靠这次演练还不能说训练提速了。

<a id="hyperparallel"></a>

## 5. HyperParallel 已经能借鉴哪一部分？

先看一个我们已经跑过的例子。目标是让 `graph_trainer` 步时更短，显存增幅受控。用一个外层 Codex 就能跑通反馈循环，Python 负责核对数值、显存和耗时。**下面所有步时和显存都是模拟值，用来观察 Agent 怎样改变决定。**

```mermaid
flowchart TD
    I["agent-init 测两次原图"] --> C["Codex 按 Skill 读 context.json"]
    C --> P["写一份 proposal.json"]
    P --> S["agent-step 测这一个候选"]
    S --> D{"初筛过关吗？"}
    D -->|否| R["保留原方案，记录原因"]
    D -->|是| V["交错复测，达标才考虑替换"]
    R --> F["写反馈和新上下文"]
    V --> F
    F -->|还有预算和新假设| C
    F -->|达到停止条件| Z["汇总结果"]
    style F fill:#dcfce7,stroke:#16815d,color:#064e3b
```

[这次离线演练](graph-rsi-agent.md)的原图步时是 101.00 毫秒，通信等待占阶段耗时的 38%。第 1 轮只建立基线。接下来三个候选都要检查数值、逐卡显存和步时。

| 轮次和动作 | 步时 | 单卡最大显存增量 | 这条结果怎样影响下一轮 |
| --- | ---: | ---: | --- |
| 第 2 轮，提前取回参数，预算 0.25 GiB | 95.950 毫秒 | 1,536 MiB | 第 0 卡增幅 4.41%，超过 3% 和 1,024 MiB 两个上限。拒绝这版，保留预取思路 |
| 第 3 轮，只把预取预算缩到 0.0625 GiB | 95.950 毫秒 | 81.92 MiB | 相同步时，显存过关。两组复测都缩短 5%，成为新的最佳方案 |
| 第 4 轮，在最佳方案上增加梯度归约与计算重叠 | 92.617 毫秒 | 163.84 MiB | 两组复测都比原图缩短 8.30%，更新最佳方案 |

**最关键的一步发生在第 2 轮和第 3 轮之间。** 若只告诉 Codex“失败了”，它可能直接放弃预取。现在它读到的却是“快了，但第 0 卡多出了 1,536 MiB”。因此它继续预取，只把同时在途的数据量减到四分之一。下面摘出第 3 轮提案的关键内容，用简短的话重述理由。

```json
{
  "parent": "baseline",
  "reflection": "上轮快了，但显存超限。先只缩小预算，观察能否保留收益。",
  "changes": {
    "fsdp_allgather_prefetch": true,
    "max_in_flight_gb": 0.0625
  }
}
```

第 2 轮没有通过，所以第 3 轮仍从 `baseline` 出发。第 3 轮通过后，第 4 轮才可以选择 `best`。[完整提案](../graph_rsi/agent/proposal.py#L27-L63)还必须包含当前上下文编号、证据和假设。

### 真正接入 Agent 的位置在哪里？

[`graph-rsi/SKILL.md`](../.agents/skills/graph-rsi/SKILL.md)告诉 Codex 每轮读什么、如何提案、遇到显存超限该查什么、何时停止。[Python 控制器](../graph_rsi/agent/controller.py#L29-L74)一次只做一轮，写完本轮 `feedback.json` 和新的 `context.json` 就返回。[记录函数](../graph_rsi/agent/context.py#L77-L104)保存失败原因和复测收益。[新上下文](../graph_rsi/agent/context.py#L17-L34)带着最近 12 条记录、当前最佳方案和剩余轮数，供下一轮读取。**反复读取反馈、决定是否再发起一次 `agent-step` 的是外层 Codex。** 单独执行 `agent-init` 只完成初始化，`demo` 和 `run` 使用内置搜索策略。

下一步可以借鉴 RedRSI-RL 的第二条回路。比如连续两轮图改写都没有命中，就先拿实际图结构做匹配检查，确认命中后再安排多卡实验。还可以把“哪类图、哪张卡、怎样失败、后来怎样修复”做成可检索的经验。当前 [`--experience`](../graph_rsi/agent/context.py#L34-L49) 能带入同模式旧实验的部分观察。自动调整分工和跨任务检索服务仍属于改进建议。
