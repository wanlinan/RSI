# 让 Profiler 学会分析，让 Graph Agent 验证判断

举个例子。一次采样里最贵的是矩阵乘，图中却只有一次必要的矩阵乘。同时有几次拼接把刚拼好的小张量又拼了一遍。按耗时排序很容易错过第二个问题。现在 Profiler 可以写一个小程序，把每次调用的成本和图中可能省掉的调用放在一起比较。Graph Agent 用实际训练检验这个猜测。下次再遇到新图，Profiler 可以带着这个办法重新分析。

这份说明对应 `api-multi --write-pass --investigate-prof`。当前接入本地 HyperParallel CPU 实验，可读离线 Ascend CSV。真机 NPU 调度仍走已有流程。不开新开关时继续使用原来的单轮诊断。

## 两个循环如何连接

```mermaid
flowchart TD
    A[当前父图、采样和上轮反馈] --> B
    subgraph P[性能分析循环]
      B[Profiler 查表、查 rank 和 FX 依赖] --> C{有适用的分析 Skill 吗}
      C -->|有| D[在本轮数据上重跑历史脚本]
      C -->|没有| E[编写评分脚本]
      E --> F{解释器与反例检查}
      D --> F
      F -->|失败，返回具体错误| B
      F -->|通过| G[核对选中节点，申请保存方法]
    end
    G --> H
    subgraph T[图优化循环]
      H[Planner 决定是否继续] --> I[Graph Agent 编写 Pass]
      I --> J[Reviewer 检查代码与证据]
      J -->|通过| K[独立训练、数值检查、配对计时和复测]
      J -->|拒绝| L[保留父版，记录原因]
      K -->|失败| L
      K -->|通过| M[保留经验证的图版本]
      L --> N[复盘后缩小改写或调整目标]
    end
    N --> A
    M --> O{相同算子的调用减少且独立复测确认吗}
    O -->|通过且已申请| Q[保存分析 Skill 与实验凭据]
    O -->|证据不足| R[保留实验记录，方法不入库]
    Q -->|下一次任务| A
    R -->|还有预算和可行假设| A
```

**两个循环各自改变什么？**

- Profiler 改的是“如何找值得做的优化”。它可以调整查询顺序、要检查的表、计算公式、跨卡比较和筛选条件。它会看到上一个脚本、脚本错误和上一次图实验的结果。
- Graph Agent 改的是“如何在这个父图上实现优化”。例如上一轮输入梯度有偏差，下一轮可以保留一条分支，只消除另一条分支的中间结果。
- 两者共享可核对的热点、节点与实验事实。Graph Agent 不接收 Profiler 的脚本、私有对话或原始 CSV。Profiler 没有运行训练、提交 Pass、修改评判规则或直接向方法库写文件的权限。
- `--analysis-skills` 保存跨负载分析方法。`--memory` 继续负责原有图实验经验和 Pass 链。两者用不同目录，可以单独启用。模型权重不发生更新。

## 自己跑两次，观察 Skill 是否迁移

使用已有的 [HyperParallel CPU 环境](graph-rsi-pass-author.md)，`HP_ROOT` 指向干净的 `6c7d5462017fa1d025bc54aec34869229924100e` 检出目录。以下命令从 RSI 仓库根目录执行。每次使用新的输出目录。训练负载与图 Pass 会以本地用户权限运行，`--trust-python` 仅限可信隔离环境。

第一轮任务选择有嵌套拼接的负载。初次验证请使用一个空的方法库。

```sh
python -m graph_rsi api-multi --backend offline --write-pass --trust-python --investigate-prof --workload-py examples/hyperinfrarsi/python/concat_readout.py --analysis-skills runs/analysis-bank --max-rounds 3 --out runs/investigate-cat
```

第二轮任务换成默认的重复投影负载。只共享分析 Skill，两个任务不共享图代码。

```sh
python -m graph_rsi api-multi --backend offline --write-pass --trust-python --investigate-prof --analysis-skills runs/analysis-bank --max-rounds 2 --out runs/investigate-mm
```

先看第一个输出目录的 `summary.json`，找到 `rounds[].analysis.skill`。再看第二个输出目录的 `rounds[].analysis.reused`。两者相同代表第二个任务实际重跑了该方法。即使成功复用，也要重新检查本轮的 `corroborated` 和图实验结果。第一组如果因测量噪声或数值问题没有生成 Skill，第二组会自行分析，不能算跨负载复用。

默认 `--backend offline` 使用确定性决策程序模拟模型。训练、FX 改写、分析脚本执行和配对测量均在本机真实运行。接入 [已有模型后端](graph-rsi-api-multi.md) 时，模型自行决定每一步操作和脚本内容。离线测试以模拟响应覆盖了这个接口，未调用在线模型。在线后端会发送角色可见的查询结果、历史方法、脚本和图证据，使用前需确认这些数据可外发。

### 可选输入与预算

| 选项 | 行为 |
| --- | --- |
| 不提供采样路径 | 使用本轮父版预热后两个训练步的 CPU 算子统计，CPU 只有汇总表 |
| `--prof DIR` | 读取一次单卡导出，可提供单个 `op_statistic.csv` 或 `kernel_details.csv`。要同时分析两个表请传目录 |
| `--prof-ranks DIR` | 目录形如 `rank_0/ASCEND_PROFILER_OUTPUT`、`rank_3/ASCEND_PROFILER_OUTPUT`。也支持 `sampling/profile/rank_N`。保留实际 rank 编号，用 rank 0 绑定优化目标，其他 rank 辅助分析。与 `--prof` 二选一 |
| `--analysis-steps 12` | 单轮调查最多 12 次操作，可设 1 到 24。每次仍经过一次读、一次提交。操作预算用完时停止，不自动选择未验证的目标 |
| `--analysis-skills DIR` | 指向独立、可信的共享目录。默认在本次输出的 `analysis-skills/` 下，不安装到用户全局目录 |
| `--budget-s` / `--max-rounds` | 原有实验总时间预算和图优化轮数，分析占用同一时间预算 |

## Profiler 实际能干什么

[Profiler 调查 Skill](../graph_rsi/agents/skills/profiler-investigation/SKILL.md) 描述角色权限、字段和脚本语法。每个操作沿用 `read_profiler → submit_profiler` 这对 MCP 工具。模型提交 `action` 和 `payload`，控制器执行白名单操作，下一步的 `trace` 包含上一步的真实结果。下面是操作名，协议没有额外开放 shell。

| 操作 | 返回或者改变什么 |
| --- | --- |
| `list_prof_files` / `inspect_schema` | 表名、rank、记录规模、字段和事件覆盖。只返回逻辑表信息 |
| `query_prof` | 精确查算子或按 offset 翻页，查看耗时、次数、占比、可对应的前向节点数量 |
| `compare_ranks` | 查同名算子在每张卡的观测，缺少记录显示 null |
| `query_timeline` | 按 rank、step、name 查询计算 kernel。传 `{"table":"steps"}` 查步时和未覆盖通信，不用 kernel 耗时之和推断步时 |
| `query_fx_graph` | 查阶段、形状、输入和消费者，核对选中的算子。每页 8 行，超长依赖列表保留前 32 个并给出总数 |
| `run_analysis_script` | 提交源码或 `{"skill":"prof-…"}`。程序处理完整的已授权算子集合和同名事件，模型看到分页证据、失败原因和评分结果 |
| `save_analysis_skill` / `finish` | 申请保存当前方法、结束调查。重写脚本会清除旧结论和保存申请。未核对 FX 时不能提交已选热点 |

脚本输入 `row` 是一行算子和图统计，`events` 是该算子的计算 kernel。时间单位为微秒。CPU 的 `us` 是算子自耗时，设备的 `us` 是采样中同名算子的累计时间。输入刻意省略算子名，避免按例子写死名称。下面是嵌套拼接任务最终保存的脚本。

```python
def score(row, events):
    cost = row["us"] / max(1, row["count"])
    repeat = row["duplicates"]
    edges = row["chains"]
    edges = min(edges, 1)
    return cost * (repeat + edges) if row["fx_count"] > 1 else 0
```

它先估算单次成本，再看有多少同签名的重复计算、同类算子间有多少依赖。第一轮数值失败后，脚本把链式依赖的权重上限收紧到 1。这个分数只决定先验证哪个算子。具体保留哪条拼接分支由 Graph Agent 根据输入梯度反馈决定。重复签名本身无法证明变换等价。

脚本也可以遍历 `events`，按 rank、step、耗时做自定义统计。解释器支持数值变量、算术、条件、单层循环及少量数学函数。缺失的时间字段不可直接参与运算。对未携带时间线的 CPU 负载，事件列表为空。

### 为什么不让模型自己判断脚本有效

1. **脚本检查。** 控制器使用隔离子进程内的受限 Python 语法解释器，逐个节点解释，不调用 `eval` 或 `exec`。限制为 4096 字节、256 个语法节点、400 万次解释操作、每次进程最长 6 秒。禁止导入、文件、网络、任意函数和属性访问。解析失败会把错误送回 Profiler。
2. **反例检查。** 无映射的算子不能得正分。对第一名移除 FX 证据或将成本归零，得分必须为零。将该算子成本缩到 37% 时得分必须下降，反转事件顺序应能复现。这里是构造的检查样本，后面还需要真实训练验证。
3. **绑定提案。** 控制器从实际采样和当前父图重建热点与节点。默认只发给图角色前 32 项时，会单独补入被选中的低排名算子。提案必须命中选定热点和所列节点，还需通过原有审查与训练验收。
4. **独立复测。** 仅在当前父版、试验编号、Pass 摘要与审计改动匹配，候选保留、损失和梯度及更新一致、分配量合格、步时改善，且最后一次独立复测确认为达标时入库。被选中的算子要在相同两个 CPU 步里减少调用，复测必须复现同样的次数。如果算子从统计表消失，不推定为零。这个保守条件会漏掉完全消除算子或仅改善调度的好方法。
5. **重新使用。** 按采样来源和脚本内容寻址，读取最多 8 个同来源 Skill。核对脚本、说明和凭据的摘要，在新数据上重做脚本检查。共享目录应由用户信任，摘要只能发现文件损坏，不能证明第三方文件的身份。

单次数据导入限制为 128 个 rank、64 MiB 的指定 CSV、15 万条算子汇总及时间线记录，解释器输入另限 32 MiB。超过限制会报错。没有开放任意文件和原始二进制 prof 的访问。跨卡统计需要采集窗口可比。当前选题以可映射到前向 FX 的计算算子为主，无法独立定位所有通信和调度问题。

## 离线实测与复盘

以下数据来自同一工作区的两次独立 CPU 任务。采用 HyperParallel `TextTrainer.train_step`，两步统计调用次数，另用配对训练步的中位数比较耗时。模型后端为 offline，未连接 NPU 或付费 API。

| 任务 | 两步调用 | 最终配对步时，原版 → 候选 | 步时下降 | 加速比 | 每步 CPU 分配量变化 |
| --- | --- | --- | --- | --- | --- |
| 嵌套拼接，学习方法 | cat 8 → 6 | 2340.55 → 2008.50 μs | 14.19% | 1.165× | −24.92% |
| 重复投影，复用同一方法 | mm 8 → 6 | 9741.55 → 5975.60 μs | 38.66% | 1.630× | −23.43% |

**第一组的失败很重要。** 最开始只按总耗时排序，反例检查发现没有 FX 映射的算子也有正分。脚本改为同时考虑调用次数与图结构。Graph Agent 第一次把两条内部拼接都展开，输入梯度有 8 个元素不一致，最大绝对误差约为 `4.66e-10`。框架保留父版，拒绝入库。第二次压低长链的权重，图改写保留前一分支，只展开后一分支。候选初筛为 1.207×，第一次复测为 0.899×，标记为不稳定。最后一次复测为 1.165×，由既有控制器确认。计时有波动，表中给出的是最后确认窗口。

**第二组验证了方法能迁移。** 新任务使用同一个 `prof-c502491efbc5fc18e143d431`。脚本用重复签名特征定位到 `mm`，Graph Agent 重新编写了复用计算结果的 Pass。两组采用不同负载、不同 Pass。配对结果衡量各自图改写相对原版的表现，未对比开启或关闭 Profiler 的净收益。CPU 分配量描述分配流量，无法推断 NPU 峰值显存。

**另做了一组故意隐藏目标的测试。** 合成 rank 0 和 rank 3 的三个 CSV 表，在 40 个无匹配节点的算子后放入 `MatMul`。它在 rank 0 仅占 0.74%，位列第 41。Profiler 共做 12 次操作，程序遍历 4 条 kernel 事件并计算跨卡耗时差，最终选出与 `mm` 匹配的 `MatMul`。Graph Agent 收到补入的目标，在本地 CPU 训练上把两步调用从 8 降到 6，并通过复测。此测试只验证离线数据通路和 CPU 图改写。

### 先看这些文件

| 路径 | 可核对的事实 |
| --- | --- |
| `investigations/0001/input.json` | 本轮父版、采样来源、可见表与上一轮反馈 |
| `investigations/0001/step-*.json` | 每次提交的操作、响应、错误与调用用量 |
| `investigations/0001/method-*.py.txt` | 每一版评分脚本，失败的版本也留在本次实验内 |
| `investigations/0001/diagnosis.json` | 实际选择的算子、方法摘要、可用节点与复用标记 |
| `draft-0001/draft.py` 和 `draft-0001/feedback.json` | 图 Pass 源码、数值差异、计时和复测 |
| `investigations/0001/feedback.json` | 调用数前后对比、最终确认编号、是否入库 |
| `<方法库>/prof-*/SKILL.md`、`scripts/score.py`、`receipt.json` | 适用范围、可重跑程序、首次通过的验证凭据。后续复用记录留在各任务目录 |
| `summary.json` | 每轮分析、图实验、复盘和最终状态 |

### 代码入口与测试

- [调查控制器](../graph_rsi/agents/analysis/__init__.py) 按需反复调用 Profiler，传入上次实验的真实反馈。[数据层](../graph_rsi/agents/analysis/data.py) 对齐 CPU、CSV 和 FX。
- [受限解释器](../graph_rsi/agents/analysis/worker.py) 计算分数。[校验逻辑](../graph_rsi/agents/analysis/validate.py) 检查反例与独立训练结果。[方法库](../graph_rsi/agents/analysis/library.py) 生成和复核 Skill。
- [图实验入口](../graph_rsi/backends/cpu/authoring.py) 约束优化目标并回传实验凭据。[离线策略](../graph_rsi/agents/analysis/fixture.py) 可重复演示脚本修改与复用，在线模型使用现有角色后端。
- [新增测试](../tests/test_multi_investigation.py) 包括模拟 API 自写脚本与纠错、来源隔离、越权拒绝、反例、跨任务复用、低排名热点、失败后禁止入库及文件损坏处理。运行 `python -m unittest discover -s tests -p test_multi_investigation.py` 即可单独验证，不需要 API Key 或 NPU。
