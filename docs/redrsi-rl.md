# RedRSI-RL 如何让下一轮实验少走弯路

[返回报告](../README.md) · [项目仓库](https://github.com/redai-studio/RedRSI-RL) · [技术报告 PDF](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf) · [离线核验及复跑步骤](verification.md)

两个智能体同时改进一套训练代码。一个优化算子，一个优化跨卡通信。二者恰好改了同一份模型文件，各自测试都能跑，合并时却冲突了。如果下一轮照旧分工，时间很可能又花在解决冲突上。

RedRSI-RL 把这类损失也记录下来。它有两个目标，**让强化学习训练的每一步更快，也让有限时间里能试完的有效方案更多**。

## 一、沿着一次实际冲突看反馈怎么生效

[技术报告](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)第 4.4 节在 Inkling-2-Mini 上做了 20 分钟、10 轮实验。首轮发现多个分支在共享的模型定义上发生冲突。系统随后把工作拆到专家模块、卷积与注意力、归一化与输出层、配置等不同范围。候选先跑小规模检查，明显有问题的提前停掉。

| 观察什么 | 直接并行 | 完整流程 |
| --- | ---: | ---: |
| 有效候选 / 总候选 | 8 / 15 | 23 / 27 |
| 中途失败比例 | 46.7% | 14.8% |
| 合并冲突率 | 25.0% | 调整后第 2 至 10 轮为 0% |
| 最终吞吐量，每秒处理的词元数 | 44,800 | 48,800 |

**23 个候选有效，其中 11 个被合并。** 有效只意味着它值得进一步评估。完整流程还改变了测试排程和资源安排，表 5 的差距是这些改动的合计效果。

## 二、它到底怎样跑完一轮

[默认配置](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/workflow/default_workflow.yaml)把一次实验画成一张有先后顺序的任务图，常简称 DAG。下面按默认配置画出八个节点。虚线表示本轮结束后产生下一轮的任务图。

```mermaid
flowchart TD
    P["制定本轮计划"] --> A["分支 A 改算子"]
    P --> B["分支 B 改分布式训练"]
    A --> C["申请 2 卡做小测试"]
    B --> D["申请 2 卡做小测试"]
    C --> M["筛选并合并补丁"]
    D --> M
    M --> V["申请 8 卡做完整验证"]
    V --> E["记录结果和调度问题"]
    E -.->|"调整分工和资源"| P
```

1. **制定计划。** [控制器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1642-L1668)把当前阶段、历史最好成绩、最近三轮和检索出的五条相关经验交给规划模块。[本地经验检索](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/memory_bank.py#L145-L198)主要靠词语重合度匹配，失败记录也能留下。检索到的经验只是线索。
2. **分开试。** [不同分支各用一份独立的 Git 工作目录](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1688-L1764)，可以同时改代码。[小规模检查](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1781-L1927)先拦住明显会失败的候选，减少占用整机测试的机会。
3. **合并与验证。** [合并器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/dag_scheduler.py#L325-L426)跳过已经中止的分支，参考加速表现安排合并，处理修改冲突。两个补丁单测都通过，合起来仍可能算错，必须重新验证。部分场景还能通过 [Relax 运行时](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L711-L889)在进程中尝试配置，减少重启开销。
4. **决定保存哪份代码。** [控制器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2094-L2168)分别维护当前可继续工作的版本 `working_commit` 和已经完整验证的最佳版本 `verified_best_commit`。例如，修好了启动问题、扩大了已通过的检查范围，可能足以继续开发。刷新最佳记录还需满足最终阶段、验证范围和分数等条件。
5. **决定下一轮怎么做。** 图末的 `evolve_dag` 节点用于标记阶段。真正把执行统计交给演化器、接收新任务图的地方在[控制器的轮次末尾](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2169-L2199)。下轮用的分支数、负责的文件和申请的卡数都可能变。

还有一条独立的决策线。[阶段管理](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L1104-L1170)可以让当前任务继续、前进或重新规划。在允许的配置下也能调整自动生成的检查。审计时应分开记录代码版本、分工版本和判分版本，尤其要用同一份独立测试复核新旧冠军。

## 三、谁决定下一轮该怎么改

最值得读的是 [workflow_evolver.py](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L137-L371)。以下是核查版本的默认行为。它用可读的 Python 条件做决策，阈值可以通过配置调整。

| 这一轮的信号 | 下一轮的变化 | 为什么有用 |
| --- | --- | --- |
| 凑齐所需设备的等待时间占比超过 18% | 普通小测试从两卡减到一卡，整机验证保留 | 减少早期筛选时的排队 |
| 出现文件冲突 | 重新划分各分支负责的文件范围 | 避免重复改同一处。范围提示本身不构成文件写入权限控制 |
| 连续两轮没进步且没有冲突 | 尝试把相关范围重新合并 | 分工过细可能漏掉必须一起改的两个模块 |
| 没有刷新成绩，资源碎片率低于 35% | 满足上限条件时加一个分支，默认最多四个 | 有空闲资源就多试一个方向 |
| 资源碎片率超过 45%，或小测试中止率超过 70% | 前一条没有触发时，减少一个分支，默认至少一个 | 防止并发反而拖累进度 |
| 当前流程版本与历史最佳不同，连续两轮退步 | 恢复历史最佳分工，分配一个新版本号 | 避免在较差的安排上继续花预算 |

规则有执行顺序。第一轮即使刷新成绩，也可能主动扩充分工。[回退逻辑](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L158-L209)优先考虑能通过验证的流程，再看加速表现。丢掉原有通过状态，或本轮加速比低于历史最佳的 95%，都可能被记为退步。恢复的是任务图，训练代码的取舍由另一套逻辑管理。

因此，公开实现展示了**根据结果改变工作流程**的能力。负责改变流程的上述 Python 规则由开发者预先写好。若要看智能体连这些规则也能自己编写的例子，可以接着看 [HyperAgents](agents.md)。

## 四、究竟提高了多少

### 问题 A　最终训练每步省了多少时间

[技术报告第 4.2 节表 4](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)的 DAPO 任务给各方法四小时优化时间。下表是最后得到的训练程序，单步时间越短越好。

| 方案 | 测试的提案数 | 单步耗时 | 相对起点的速度 |
| --- | ---: | ---: | ---: |
| 原始实现 | — | 139.95 秒 | 1.00 倍 |
| 适配后的 InfraRSI | 10 | 127.39 秒 | 1.10 倍 |
| Codex（/goal） | 16 | 113.52 秒 | 1.23 倍 |
| RedRSI-RL | 26 | 104.39 秒 | 1.34 倍 |

相对原始实现，每步节省 **35.56 秒**，耗时约降 25.4%。相对表中 Codex 结果，每步节省 **9.13 秒**，速度约为其 1.09 倍。前者衡量整体优化成果。后者有助于判断已有编程智能体之外还能获得多少收益。

### 问题 B　如果直接把好流程固定下来，还需要继续调吗

[技术报告图 11a](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)在另一个任务 Clip-Cov 上，把不同时间保存的流程从头重跑。每组都还能优化训练代码，区别在于分工流程能不能继续变化。

| 使用的流程 | 每秒处理的词元数 | 持续调整比该方案多出 |
| --- | ---: | ---: |
| 固定初始版本 W0 | 8,610 | 约 34.3% |
| 固定中期版本 W3 | 11,310 | 约 2.2% |
| 固定后期版本 W5 | 10,810 | 约 6.9% |
| 允许持续调整 | **11,560** | — |

右列按图中已取整的吞吐量计算，例如 `11,560 ÷ 11,310 − 1 ≈ 2.2%`。报告正文对 W0 和 W5 给出 34.4% 和 7.0%，与取整值计算结果略有差异。

这张表比单看加速倍数更有解释力。**一套选得好的固定流程已经能拿到大部分收益。** 后期流程 W5 从头开始还输给了中期 W3，说明不同阶段的需求可能不同。W3 是事后从已有运行中挑出的版本，获得它本身也有成本。单次终值不足以判断 2.2% 的优势能否在重复实验里稳定出现。

### 问题 C　为了提速，会不会放过算错的结果

[报告附录 C](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/docs/RedRSI-RL_Technical_Report.pdf)给了一个 16 张昇腾 910C 的例子。两次尝试的多词元预测损失偏差分别是 0.0072 和 0.0063，都超过 0.006 的容许值，因而被拒绝。这个结果依赖该任务自己的检查。

公开仓库另有一条[根据训练命令自动生成检查脚本的路径](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/redrsi_cli.py#L337-L351)。在[离线小实验](verification.md)里，我们给这个模板喂入退出码为零、却没有可比损失值的日志，发现它也可能返回通过。这个观察针对通用模板，不能用来推断论文专用检查也做了同样的判断。

## 五、如何审查一条“今天又快了”的记录

- 看测速来源。[样例评估器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/eval_dapo_math500.py#L14-L30)能用[预设系数](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/base_evaluator.py#L258-L292)合成分数。部分热调优路径也有[缺数据时的估算](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/relax_autotune.py#L547-L551)和[条件性回退](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/gate_runner.py#L604-L617)。要拿出原始计时记录并说明是否有估算。
- 看是哪一版流程真正执行了。用 [事件与版本日志](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2224-L2274)核对实际启动的节点。刚生成的新版本只能说明计划发生变化。
- 看硬件和模型是否一致。论文第 4.1 节列出的编程模型与[公开 DAPO 配方](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/recipes/dapo_math500/redrsi.yaml)中的默认值有差别。直接启动仓库示例不能等同于复现表 4。

[下一篇 · 用零张加速卡核对工作流程是否真的改变](verification.md)
