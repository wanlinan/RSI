# 让 Codex 主导一次静态图优化

> 本页介绍 CPU 工作流。要让 Codex 完成远端八卡训练、失败重试、交错复测和设备经验归档，见 [NPU lead](graph-rsi-npu-lead.md)。

把目标交给一个 Codex 会话，它会先看耗时和图，再写出可以执行的 Pass。改动没有命中时，它能回看刚才提交的源码，找到不适用的条件，重新设计。实验结束还要回答两个问题。下一次遇到什么现象可以借鉴这次经验？在什么情况下这条经验会失效？

[真实工具调用和结果](../examples/hyperinfrarsi/python/lead-evidence.json) · [第一次会话的 Pass](../examples/hyperinfrarsi/python/rectangular.py) · [第二次会话的 Pass](../examples/hyperinfrarsi/python/adjacent_gate.py) · [独立的 DSV4.1 八卡实验](graph-rsi-dsv41.md)

## 谁在做决定

```mermaid
flowchart TD
    U[人给出目标、预算和权限] --> C[Codex 读取 Skill 和历史经验]
    C --> B[baseline 测量原图]
    B --> I[inspect 查看 prof、图、历史或失败]
    I --> A[Codex 解释瓶颈并编写 Python Pass]
    A --> T[trial 只测这一次改动]
    T --> J{实验结果}
    J -->|失败或收益不足| I
    J -->|保留| F[confirm 复测相同源码]
    F -->|波动过大| I
    F -->|达到目标| E[Codex 用 finish 提交复盘]
    I -->|无可靠方向或用尽预算| E
    E --> K[核对证据、去重、分别保存成功方法和失败条件]
    K -->|下个任务读取| C
```

| 位置 | 具体工作 |
| --- | --- |
| [启动器](../graph_rsi/agents/lead.py) | 固定负载、可选旧 Pass、经验目录、总时间与试验次数。调用一次 `codex exec`，把 [Skill](../.agents/skills/graph-rsi/SKILL.md) 和[操作流程](../.agents/skills/graph-rsi/references/lead.md)原文交给它。一次任务内使用同一会话，续跑会新开会话。 |
| [MCP 工具](../graph_rsi/tools/instrument.py) | 提供图中的五个动作。图可以分页查看。每次 `trial` 接收 Agent 写的完整 `rewrite(gm)`、热点、图节点、机制与可检验预期。没有固定算子链菜单。 |
| [实验控制](../graph_rsi/backends/cpu/campaign.py) | 沿用 [HyperInfraRSI 的预算、判分和台账](graph-rsi-hyperinfra.md)。旧上下文、过期预算、改过的文件或不合时机的动作会被拒绝。Agent 不能把失败自行改判成成功。 |
| [经验回写](../graph_rsi/backends/cpu/learning.py) | Agent 提交实验 ID、触发条件、原因、适用范围和反例。工具核对证据摘要、分类和去重，交给上游学习模块。下次使用相同 `--memory` 即可回读。 |

`lead` 是新的入口。旧的 `infra run --codex` 仍由 Python 按轮次请求模型写代码，方便复现旧实验。直接在交互式 Codex 中也可以调用 `$graph-rsi`，让当前会话使用分步工具。

## 一次真的失败，Agent 怎么修

我们主动选了一个迁移任务。把已经能在正方形矩阵上工作的[旧实现](../examples/hyperinfrarsi/python/codex_generated.py)交给 Codex，要求它先原样试一次。新[负载](../examples/hyperinfrarsi/python/migrate.py)的矩阵是 `384×640` 和 `640×448`。没有向控制器注入失败，修复代码由 Agent 在看到结果后生成。

| 试验 | 工具返回的事实 | Codex 接下来的动作 |
| --- | --- | --- |
| 000 | 采样里 `mm` 占 CPU 算子自身耗时约 81%，图里有两条分支 | 检查输入、图和旧源码，提交原样迁移 |
| 001 | `no_effect`，图没有改变 | 回看源码、失败记录和图，找到写死的 `512×512` 限制 |
| 002 | 新代码将两次相同输入的矩阵乘共享，配对步时 4617.1 → 2711.0 μs，1.703× | 保持源码不变，请求独立复测 |
| 003 | 1.577×，相对上次的波动超过 5%，判为 `unstable` | 检查历史，确认是复测记录，回到候选 ID 核对源码并再次复测 |
| 004 | 4264.0 → 2627.1 μs，1.623×，复测通过 | 提交成功与失败两条经验，结束任务 |

新实现检查矩阵内维能否相乘、步幅是否合法、两个输入是否逐一相同、分支是否存在副作用，再让门控分支复用激活前的投影。仍然要求 CPU、FP32、特定局部拓扑和布局。直接删除所有形状判断可能让不兼容的图也命中。

**经验传递有独立记录。** 第一轮归档 5 条，其中 Agent 写了两条。`diagnose-square-matrix-guard` 记录迁移失败的原因，`share-gated-matrix-projection` 记录何时可以安全复用。另 3 条来自框架。我们随后启动全新的 Codex CLI 会话，换成[另一份负载](../examples/hyperinfrarsi/python/workload.py)，没有传入旧 Pass。第二次 `baseline` 的工具响应确实包含这 5 条经验。Agent 自己写出 `share_adjacent_gate_mm`，复测 5232.6 → 3193.8 μs，1.638×，并补充检查门控位置的经验。没有做移除记忆的对照，无法把这次提速单独归因于记忆。

两个会话共调用 32 次工具。记录中也保留 3 次查询错误，包括把复测 ID 当作候选 ID、查询没有提供的旧源码。Agent 在会话中自行纠正。真正的改图失败与工具参数错误分开统计。

## 自己跑两轮

按[离线环境准备](graph-rsi-hyperinfra.md#自己跑一遍)安装 PyTorch 与训练器依赖，用 `HP_ROOT` 指向干净的 HyperParallel `6c7d546` 工作区。确认 Codex CLI 已登录并可通过 PATH 调用，然后从 RSI 仓库根目录执行。下面使用 Bash。

**执行权限**　`--trust-python` 允许实验进程以当前用户权限执行负载和模型生成的 Python。Codex 的只读沙箱不隔离 MCP 子进程中的 Python。请使用隔离的低权限环境、无密钥的可信负载和可向模型提供的图、源码及采样摘要。离线指训练评测在本地 CPU 完成，调用 Codex 仍需模型服务。工具配置仅对本次启动生效。

```bash
python -m graph_rsi lead --trust-python \
  --workload-py examples/hyperinfrarsi/python/migrate.py \
  --seed-pass examples/hyperinfrarsi/python/codex_generated.py \
  --memory runs/lead-memory --out runs/lead-real \
  --target-speedup 1.10 --max-trials 6 --budget-s 1500

python -m graph_rsi lead --trust-python \
  --workload-py examples/hyperinfrarsi/python/workload.py \
  --memory runs/lead-memory --out runs/lead-recall \
  --target-speedup 1.10 --max-trials 4 --budget-s 1050
```

- 初次运行用空的新输出目录名。省略 `--seed-pass` 可以从零设计。可以传 `--prof 单卡CSV目录` 辅助选热点，仍需提供能重现相关计算的 CPU 负载。输入文件、代码或随机状态变化后，Agent 的设计与速度可能不同。
- 中断后检查 `job/graph_context.json` 的 `pending` 和剩余预算。没有悬挂试验时，用 `python -m graph_rsi lead --trust-python --out runs/lead-real --resume` 续跑。不会重置原截止时间。
- `session-*/events.jsonl` 保存 Codex 事件，`tools.jsonl` 记录调用，`requests/` 保留每次提交，`job/GRAPH_REPORT.md` 查看配对结果。`job/rsi/review.json` 和 `applied.json` 用于核对归档。执行完成还应查看 `target_confirmed`，仅归档完成并不代表达标。
- 经验目录中的 `.agent/learning/registry.json` 保存索引，`.agent/skills/graph-rsi/references/experience/` 保存细节。失败必须关联失败凭据，正向经验需通过保留与复测。经验以文件传递，模型权重保持不变。原始事件含源码和上下文，请留在本地。

**怎么看速度**　实际调用 HyperParallel 的 `TextTrainer.train_step`，使用合成小模型、CPU 及两组种子。对齐 eager 输出、梯度和两次更新。每轮原图与候选各预热 6 步，再交替测 20 步，比较中位步时。第一轮最终 CPU 分配量减少约 23.4%，该量按 profiler 正分配字节累计。显存峰值和真实模型吞吐请看[八卡实测](graph-rsi-dsv41.md)。
