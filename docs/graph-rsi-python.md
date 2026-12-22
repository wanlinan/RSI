# 从 prof 出发，让 Agent 写一个新 Pass

> 让同一个 Codex 会话按 Skill 自行调用工具、处理失败和提交经验，请使用 [lead 入口](graph-rsi-lead.md)。本页保留分步操作和由 Python 每轮请求 Codex 编写源码的用法。

以一次实际实验为例。两步训练里，矩阵乘法 `mm` 调了 8 次，占 CPU 算子自身耗时的 77.42%。仅凭这两个数字，还不能删掉任何一次计算。Agent 接着查看 HyperParallel 编译出的前反向联合图，发现其中两次前向矩阵乘法的 **两个输入节点、输入顺序和布局都相同**，输出却流向不同分支。

```text
原图    mm(a,b) ──► tanh ───┐
        mm(a,b) ──► > 0.25 ─┴─► mul ─► 后续计算

新图    mm(a,b) ─┬► tanh ───┐
                 └► > 0.25 ─┴─► mul ─► 后续计算
```

Codex 写了一个 [Python Pass](../examples/hyperinfrarsi/python/codex_generated.py)，让比较节点读取第一次乘法的结果，删除第二次乘法。它检查前向阶段、重计算标记、数据类型、步幅、消费者和中间操作。这份代码只处理它验证过的 512×512 CPU FP32 片段。交换输入、增加消费者或进入反向阶段都应跳过，见[反例测试](../tests/test_infra_codepass.py)。

**特定匹配条件只属于这次生成的文件。** [给 Agent 的任务说明](../graph_rsi/backends/cpu/author.py)没有预填这条链或提供候选菜单。换一个负载，Agent 可以重新写遍历、判断和改图逻辑，例如调整计算顺序、改变布局或合并多个分支。框架允许节点数相同甚至增加，最终看整个训练步的收益。旧的[规则搜索模式](graph-rsi-hyperinfra.md)仍可单独使用。

## 一轮实验如何变成下一轮的输入

| 阶段 | 谁做什么 | 下一轮读到什么 |
| --- | --- | --- |
| 采样 | Python 跑原图，保存算子耗时、次数和实际联合图。有外部 prof 时也保留其汇总 | `graph_context.json` 里的 `profile`、`imported_profile`、`joint_graph` |
| 定位与写代码 | Agent 把一个热点对应到当前父图的调用节点，解释瓶颈、改法、预期和什么结果会推翻假设，给出 `rewrite(gm)` | 提案和完整源码。框架核对热点及节点存在，二者的因果关系需要靠实验检验 |
| 验证 | Python 按顺序应用已保留的 Pass，再运行这次新增的文件，检查图、数值和资源开销 | 实际改动的节点、重新采样的热点、训练步耗时、分配量或报错 |
| 决策 | HyperInfraRSI 的实验循环保留更好的版本，失败时沿用原父版，达到目标时用相同源码独立复测 | `history` 含成功和失败记录。自动写代码时也给出历次尝试的源码，同一父版拒绝重复源码 |
| 复盘 | 把经过核验的方法和适用范围写入经验目录。后续实验共用 `--memory` 时读回相关经验 | `lessons` 提示下一次查什么、避开什么。重新检查实际图，不自动启用旧代码 |

例如，`no_effect` 表示没有改动，应核对实际算子重载和节点元数据。`numerical_mismatch` 表示需要检查依赖、梯度和别名。若热点次数已减少，整步却没变快，下一轮应看新采样里剩下的主要耗时。Agent 也可以在证据不足时停止并留下 `author_stop.json`。

## 如何运行

按[环境准备](graph-rsi-hyperinfra.md#自己跑一遍)安装 CPU 版 PyTorch 和训练器依赖，设置 `HP_ROOT` 指向固定版本的干净 HyperParallel 工作区。从 RSI 仓库根目录运行命令，每次新实验用新目录。

**执行边界**　`--trust-python` 会以当前用户权限执行负载和 Pass 源码。图检查、文件摘要和 Codex 的只读写作模式都无法隔离任意 Python。只在无敏感数据、无高权限凭据的隔离测试环境使用可信代码。`--codex` 还会把采样摘要、图结构、历史源码和经验等上下文交给配置的模型服务，请先确认允许发送这些内容。需要先审查代码时，选下面的分步方式。

### 自动写代码和迭代

准备好已登录的 Codex CLI，运行下面的命令。CPU 验证不需要 NPU，自动写代码可能需要联网。

```bash
python -m graph_rsi infra run --codex --trust-python --workload-py examples/hyperinfrarsi/python/workload.py --out runs/auto --memory runs/methods --target-speedup 1.10 --max-trials 5 --budget-s 1200
```

目标是配对训练步加速 1.10 倍。基线之后最多再试 5 次，失败和独立复测都占预算。运行中断后可先用 `python -m graph_rsi infra status --out runs/auto` 检查状态，在预算内用 `python -m graph_rsi infra resume --out runs/auto --trust-python --codex` 继续。优先看 `GRAPH_REPORT.md` 和 `trials/`。`pass.json` 给出保留文件的顺序和摘要。

### 由当前 Agent 写，或完全离线重放

不传 `--codex` 时，下面的框架命令不会调用模型。可以让当前会话里的 [graph-rsi Skill](../.agents/skills/graph-rsi/references/python-pass.md) 读上下文、写文件，审查后提交。

```bash
python -m graph_rsi infra init --trust-python --workload-py examples/hyperinfrarsi/python/workload.py --out runs/replay --memory runs/methods --target-speedup 1.10 --budget-s 1200
```

若只想重放上面的实例，先核对当前上下文里有 `mm` 热点和 `mm_1` 节点，再在仓库根目录运行下面的 Python 片段。`context_id` 和 `parent` 必须来自本轮，过期提案会被拒绝。

```python
import json
from pathlib import Path

run = Path("runs/replay")
ctx = json.loads((run / "graph_context.json").read_text(encoding="utf-8"))
proposal = dict(
    context_id=ctx["context_id"], parent=ctx["parent"],
    name="share_forward_mm_tanh_gate", hotspot="mm", node="mm_1",
    observation="前向两次矩阵乘法按相同顺序读取相同输入。",
    mechanism="让比较分支复用前面矩阵乘法的结果，删除重复计算。",
    expected_effect="两步训练少执行两次矩阵乘法，降低中位步时。",
    falsifier="梯度变化、分配量超限或整步无收益时放弃。",
    compatibility="仅限已核对布局、消费者和阶段的连续前向片段。",
)
(run / "proposal.json").write_text(json.dumps(proposal), encoding="utf-8")
```

```bash
python -m graph_rsi infra step --trust-python --out runs/replay --proposal runs/replay/proposal.json --pass-py examples/hyperinfrarsi/python/codex_generated.py
python -m graph_rsi infra status --out runs/replay
```

若下一步为 `confirm_best`，执行 `python -m graph_rsi infra step --trust-python --out runs/replay`，无需重复给源码。若是 `write_pass`，重新读取上下文，生成新提案和新文件。结束时运行 `python -m graph_rsi infra finalize --out runs/replay`。

### 换成自己的瓶颈

参考[样例负载](../examples/hyperinfrarsi/python/workload.py)写一个能复现目标计算的最小训练任务。`inputs(seed)` 返回三个有限的 CPU FP32 张量 `(weight, a, b)`。`loss(weight, a, b)` 返回对三者均可求导的 FP32 标量。可改变计算拓扑。保留真实的形状、步幅、分支和依赖，不能复现时应记录差距。

把 `--workload-py` 换成这个文件。可在 `init` 或 `run` 时追加 `--prof /path/to/op_statistic.csv` 使用对应的单卡 Ascend 采样指导选题。CSV 只有算子统计，无法单独还原完整模型、跨卡通信时序和实际显存峰值。框架会在 CPU 上重新采样并验证这份负载。

## 这次实测能说明什么

下表来自一次真实 Codex CLI 生成和 HyperParallel `TextTrainer.train_step` 离线实验。使用上面故意包含重复计算的小模型，生成后先只读检查，未修改源码。每轮原图和候选各预热 6 步，交替执行各 20 步并取中位数，采样另跑。两步采样中的 `mm` 次数从 8 降至 6。

| 阶段 | 同轮原图 | 优化后 | 加速比 | 每步 CPU 分配量变化 |
| --- | ---: | ---: | ---: | ---: |
| 首测 | 6812.5 μs | 4061.6 μs | 1.677× | −23.4% |
| 相同源码独立复测 | 6613.2 μs | 4023.5 μs | 1.644× | −23.4% |

[图检查](../graph_rsi/tools/graph/codepass.py)要求保留接口、产生实际改动，重复执行同一变换时图不再变化。[数值验证](../graph_rsi/backends/cpu/codebench.py)使用两个固定种子，对照 eager、原图和候选的 loss、输入梯度、参数梯度及两步 SGD 更新结果。有限样例通过仍需针对目标模型增加反例。

分配量按 profiler 中各事件自身分配的正字节数求和，再除以步数。增幅超过 3% 或增加超过 1024 MiB 时拒绝候选。上游台账中的 MFU 字段用 `30 × 加速比` 换算以适配控制器。**这里实测的是单进程 CPU 小模型，尚未验证 NPU 训练吞吐、硬件 MFU 或峰值显存。**
