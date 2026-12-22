# 用 Codex 和 Skill 优化 HyperParallel 静态图

> 推荐先看 [Codex 主导的多轮实验](graph-rsi-lead.md)。下文介绍原有的逐轮提案接口。手动提交独立 Pass 见[源码模式](graph-rsi-python.md)。

> 使用 HyperInfraRSI 原生实验循环和跨任务经验时，请看 [`infra` 离线指南](graph-rsi-hyperinfra.md)。本文介绍保留的 `agent-*` 命令，两套目录与提案格式独立。

目标是缩短一次参数更新的耗时，同时保证训练量、数值和逐卡显存满足验收条件。**Codex 在训练进程外做决策。** 它读取本地实验结果、查看源码、提出下一次改动。Python 工具只执行这一份提案，再把实验结果交还给 Codex。无需在训练节点配置额外的模型 API。

## 在 Codex 中开始

在 Codex 里打开包含 `graph_rsi/` 和 `.agents/` 的 RSI 仓库根目录。可以直接提出下面的任务。

> 使用 $graph-rsi 做一次离线演练，在 runs/agent 中最多尝试 3 个候选。从参数预取开始，根据每轮结果自己调整下一次方案。每卡显存增加不能超过 3% 和 1024 MiB，最后解释每次取舍。

[Skill 入口](../.agents/skills/graph-rsi/SKILL.md) 随项目提供。如果当前会话没有列出 `$graph-rsi`，可以直接让 Codex 读取 `.agents/skills/graph-rsi/SKILL.md` 并按其中流程执行。普通模拟只需 Python 3.10 或更高版本。需要延续旧实验时，指定已有输出目录和剩余预算。

```mermaid
flowchart TD
    I["agent-init 采样并测两次原图"] --> C["context.json 提供热点、图结构和历史"]
    C --> A["Codex 按 Skill 分析证据，选择一个假设"]
    A --> B{"已有规则能验证吗？"}
    B -->|"能"| P["写 proposal.json，选择原图或最佳方案为起点"]
    B -->|"不能且允许改代码"| X["新增 Pass、注册并验证正反例"]
    X --> Y["新目录重测基线，带入旧经验与剩余预算"]
    Y --> C
    P --> S["agent-step 校验提案，测两次原图和一个候选"]
    S --> T{"改图、精度、显存、步时达标？"}
    T -->|"是"| V["两组交错复测，判断是否更新最佳方案"]
    T -->|"否"| R["记录原因，保留之前的最佳方案"]
    V --> F["feedback.json 和下一轮上下文"]
    R --> F
    F -->|"预算内有新假设"| C
    F -->|"已停止或预算耗尽"| Z["汇总证据与结论"]
```

## 一次三轮离线演练

下面的例子由独立 Codex 会话读取仓库内的 Skill 后执行。模拟器预先设定了收益和显存代价。原图步时是 101.00 ms，模拟采样中有 38% 的 Stage 时间用于未被计算覆盖的通信。

| 实验 | 为什么这样改 | 模拟步时 | 最大额外显存 | 判定 |
| --- | --- | ---: | ---: | --- |
| `round-0002` | 先试提前取回参数，预取预算 0.25 GiB | 95.950 ms | 1,536 MiB | 显存超限，跳过复测 |
| `round-0003` | 保留预取，预算缩至 0.0625 GiB | 95.950 ms | 81.92 MiB | 两组复测均比原图快 5.00% |
| `round-0004` | 在上轮方案上叠加梯度归约重叠 | 92.617 ms | 163.84 MiB | 两组复测均比原图快 8.30% |

`round-0001` 只建立参照。第一项比原图快，显存增加约 4.41%，超过两个上限。Codex 读到失败原因，第二项只改预取预算，确认收益能保留。第三项以 `best` 为起点增加一项改动。**8.30% 来自模拟器，这次演练验证的是 Codex 能否根据反馈改变选择。**

## 一轮如何接入 Python

下面展示 Codex 在仓库根目录中执行的命令。只运行初始化命令时，Python 会在生成上下文后退出，等待外层 Codex 提交候选。`demo` 和 `run` 仍使用内置搜索策略。

```bash
python -m graph_rsi agent-init --out runs/agent --max-rounds 3
```

打开 `runs/agent/context.json`。`profile.target` 标识采样来源，`graph` 是第 0 卡原图的局部摘要。普通模拟的 `graph` 为空，`sites` 来自模拟器。实际训练时，`sites` 合并原图机会和最佳方案改写后剩余的机会。`suggested_rules` 给出与热点匹配的配置。`history` 保留最近 12 项，完整记录见 `state.json`。

Codex 生成 `runs/agent/proposal.json`。手动体验时，把下例的 `context_id` 换成本次上下文里的值。

```json
{
  "context_id": "从本次 context.json 复制",
  "parent": "baseline",
  "evidence": "未覆盖通信占 Stage 时间 38%，值得检查参数等待",
  "hypothesis": "预取参数可能减少等待，同时增加驻留显存",
  "changes": {"fsdp_allgather_prefetch": true}
}
```

```bash
python -m graph_rsi agent-step --out runs/agent --proposal runs/agent/proposal.json
```

每次提交会保存本轮提案副本。下一次使用新的 `context_id`，按 [提案格式](../.agents/skills/graph-rsi/references/proposal.md) 更新假设、依据和改动。可以用 `reflection` 写明上一次的结果怎样影响这次决策。重复、过期或包含未知字段的提案会在训练前拒绝。每个实验目录只允许一个任务写入。

| 想核对什么 | 去哪里看 |
| --- | --- |
| 哪一项改动引起结果变化 | `round-*/proposal.json` 和 `03-screen/request.json` 分别记录提案和合并后的完整配置 |
| 哪些卡超过显存上限 | `feedback.json` 中的 `memory.violations` 或复测时的 `failed_memory.violations`，分别列出已分配和预留峰值 |
| 为什么本轮通过却没有替换最佳方案 | `accepted` 表示通过原图对照，`promoted` 表示两组复测中较小的降幅超过历史最佳值。跨轮比较受环境波动影响 |
| 如何继续 | 对照 `context.json` 的 `remaining_rounds`、`stopped`、`best_round` 和最新反馈。连续两轮无效会停止。返回码 0 只表示流程完成，仍须读 `decision.json` |
| 中断或版本变了怎么办 | 检查对应轮次的报告和日志。确认作业已经退出后再用新目录重建参照。不要编辑历史测量文件或重用旧提案 |

## 需要新 Pass 时

Codex 可以在 [generated_passes](../graph_rsi/legacy/generated_passes/) 中实现新算法，补充真实 FX 测试，再加入静态注册表。训练进程只按注册名选择规则。提案没有执行脚本、修改验收器或更换训练数据的入口。**注册的 Python 代码具有本机进程权限**，执行前应审阅代码并使用隔离的实验环境。文件摘要可识别版本变化，无法抵御有本机写权限的人篡改记录。

以 [消除互逆转置](../graph_rsi/legacy/generated_passes/inverse_transpose.py) 为例。形状为 `[3,5,7]` 的张量依次交换第 0 和第 2 维两次，回到原形状。实现还会核对步长、存储偏移、设备、数据类型、共享关系和相邻消费者。满足条件时，后续的纯计算直接读取原输入。

```bash
python -m graph_rsi cpu --example inverse_transpose --repeat 20 --out runs/cpu-transpose
python -m graph_rsi agent-init --scenario transpose --out runs/transpose --max-rounds 1
```

两个例子都需要 PyTorch。前一个用两组输入验证损失和完整梯度，交替计时并保存改写前后的代码。后一个让 Codex 读到真实 CPU 联合图中的相邻转置。以 `baseline` 为父方案，使用下面的 `changes` 提交到 `runs/transpose`。

```json
{"rules": [{"kind": "inverse_transpose", "op": "aten.transpose.int", "span": 1}]}
```

`03-screen/rank-0.json` 中的 `audit.cpu_check` 记录真实 CPU 数值检查。该场景只构建一张 CPU 图，八卡步时与显存均为模拟，转置对消除后不预设加速，判定应为保留原图。这个例子说明，减少两个视图节点不代表减少了设备上的计算。

修改 Python 代码后，旧目录不能继续混跑。按照 [新 Pass 开发流程](../.agents/skills/graph-rsi/references/pass-design.md) 使用 `--experience 旧实验目录` 将同模式的最近 12 项经验带入新目录。新实验重新核对输入和环境，重新测量基线。需要重传收紧过的门槛、时间限制、剩余轮数和原采样条件。

## 切换到昇腾八卡

先按 [部署手册](graph-rsi.md) 准备环境。每次启动真机实验都显式传入 `--repo`，在已分配的单机八卡作业中执行。每个候选最多包含两次基线、一次初筛、八次交错复测和一次采样。默认单任务 1,800 秒，每轮预算 14,400 秒。`--max-rounds` 限制候选数，不含初始化。显存双上限和最低步时降幅只能按需收紧。

```bash
python -m graph_rsi check --repo "$HP_ROOT" --out runs/live
python -m graph_rsi agent-init --repo "$HP_ROOT" --out runs/live --max-rounds 3
# Codex 读 runs/live/context.json 并生成对应提案后执行
python -m graph_rsi agent-step --repo "$HP_ROOT" --out runs/live --proposal runs/live/proposal.json
```

真机默认在初始化时采集原图，更新最佳方案后才重新采样。`profile.json` 保留决定本轮方案的依据，`next-profile.json` 保存新最佳方案的采样。传入 `--prof` 后固定使用初始化时的外部采样。正式计时均关闭 profiler。最后可以在独立作业用 `verify` 复测最佳真机轮次，生产配置不会被自动替换。

实现入口为 [控制器](../graph_rsi/backends/simulation/protocol.py)、[提案校验](../graph_rsi/backends/simulation/proposal.py)、[经验与证据](../graph_rsi/backends/simulation/context.py)、[FX 图摘要](../graph_rsi/tools/graph/evidence.py) 和 [独立验收器](../graph_rsi/experiment/judge.py)。离线验证没有覆盖实际八卡训练、真实通信性能和长期收敛。
