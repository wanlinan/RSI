# Graph Agent 怎样从 prof 写出新 Pass

假设 CPU 采样里 `cat` 占了六成算子时间。为什么会花这么久？Graph Agent 可以沿着联合图找到两次内部拼接，再看到它们的结果马上被第三次拼接消费。把输入按同样顺序直接交给外层拼接，可能省掉中间张量。要判断训练是否仍然正确，还需逐项检查梯度和参数更新。

[Graph Agent 的 Skill](../graph_rsi/agents/skills/graph/SKILL.md) 现在有一个专门的 `write_pass` 模式。该模式接收完整的 `rewrite(gm)` 源码，允许在原有规则库之外提出优化。下文用一次实际失败后改稿的离线实验说明工作原理。

## 先复现

准备与仓库 [离线控制器](../graph_rsi/backends/cpu/upstream.py) 一致的 HyperParallel 独立检出目录，版本为 `6c7d5462017fa1d025bc54aec34869229924100e`。使用带 CPU PyTorch 和 HyperParallel 训练依赖（含 transformers、torchdata）的 Python 环境。下面的命令假设已设置环境变量 `HP_ROOT`，也可以加 `--hp <检出目录>`。每次使用新的输出目录。

> **执行边界**　`--trust-python` 允许实验进程以当前用户权限执行负载与生成的代码。只在可信、无敏感资产的隔离环境中启用。框架会过滤传给训练进程的环境变量，并检查源码和审查意见。这些检查无法替代操作系统沙箱。MCP 的工具隔离也不能约束运行中的任意 Python 代码。

```sh
python -m graph_rsi api-multi --write-pass --trust-python --workload-py examples/hyperinfrarsi/python/concat_readout.py --out runs/team-cat --max-rounds 3
```

省略 `--workload-py` 会使用 [重复矩阵投影示例](../examples/hyperinfrarsi/python/workload.py)。自定义的 CPU 小模型需要给出 `inputs(seed)` 和 `loss(weight, a, b)`，前者返回三个有限的 CPU float32 张量，后者返回标量损失。可参考 [拼接示例](../examples/hyperinfrarsi/python/concat_readout.py)。

| 希望做什么 | 使用方式 |
|---|---|
| 离线演练 | 默认 `--backend offline`。本地确定性生成器读取实际采样和 FX 图并生成源码，训练器真实执行 |
| 使用外部 prof | 加 `--prof <单卡采样目录>`，支持 `op_statistic.csv` 或 `kernel_details.csv`。同时保留本地 CPU 采样 |
| 让真实模型自行设计和编写 | 加 `--backend openai`，按 [API 多 Agent 配置](graph-rsi-api-multi.md) 设置五个参与角色的模型和密钥。会向 API 发送角色输入，包括图结构、采样摘要、代码和反馈，可能产生费用 |
| 限制实验 | `--max-rounds` 限制提案轮数，默认 4。控制器为独立复测另留两次机会，`--budget-s` 默认 1800 秒，包含模型请求。`--target-speedup` 默认 1.10 |

离线生成器实现了两类示范算法，分别是复用重复的纯运算和展开同轴嵌套拼接。它根据采样占比、实际连接、布局和失败反馈生成特定于本图的 Python 文件，不能模拟大模型的开放式设计能力。真实 API 路径通过结构化工具接收模型写出的 Python 程序，既不调用离线生成器，也不要求把新 Pass 注册到 rules。[真实 API 实验](graph-rsi-multi-validation.md)记录了 GPT-6.3 Astra 怎样修复数值失败、在旧 Pass 上追加新层，以及如何消除离线生成器不支持的连续反转。下方表格保留原始离线生成器的例子，便于比较复测判定。

## 复用历史

加 `--memory runs/cpu-bank`，下个任务沿用同一经验目录并更换 `--out`。只希望召回经验时加 `--no-inherit`。需要使用已登录的 Codex CLI 时改用 `--backend codex`。各角色通过独立的临时进程返回结构化结果，控制器负责 MCP 读写。两种在线方式都会向模型发送角色证据。

每次先对两份原始版本做 A/A 配对校准。两个中位数的差除以较小值不能超过 5%。最多尝试三次，每次重建训练状态，取首次合格的结果。三次都超限就以 `baseline_noise` 结束。候选不能借此重复初筛。

## 真正的循环

```mermaid
flowchart TD
    A["Python 在 CPU 运行 TextTrainer，采集 prof 和 FX 联合图"] --> B["Profiler 定位热点与依赖"]
    B --> C["Planner 确定本轮假设"]
    C --> D["Graph Agent 生成完整 rewrite(gm)"]
    D --> E{"Python 检查源码、热点、节点和重复提案"}
    E -->|通过| F{"Reviewer 审查源码和依赖"}
    E -->|不通过| R["Reflection 记录失败原因和改进建议"]
    F -->|否决| R
    F -->|批准| G["将冻结的代码接入 PassPipeline"]
    G --> H{"图确实改变、幂等、数值一致吗"}
    H -->|否| R
    H -->|是| I["配对计时、分配量检查、按门槛独立复测"]
    I --> R
    R -->|保留或更新父版，再做下一轮| B
    R -->|达标、没有可行方案或预算耗尽| J["封存报告和源码"]
```

1. **采集证据**。[训练器](../graph_rsi/backends/cpu/codebench.py) 在单线程 CPU 上执行 HyperParallel 的 `TextTrainer.train_step`。测时窗口之外采集两个训练步的算子自耗时。采样摘要保留前 32 项。传入 Ascend CSV 时，模型从外部热点中选取引用，同时检查本地联合图能否支持该假设。单卡算子累计占比无法直接换算为整步降幅。
2. **写代码**。[编排器](../graph_rsi/backends/cpu/authoring.py) 把当前父图、热点、上轮实测、规划意见及复盘建议交给 Graph Agent。Graph Agent 还可以看到自己最近三轮的输出。它的 `submit_graph` 工具接收名称、热点、节点、解释和最多 24 KiB 的源码。开发者可以明确停止。其他角色的提交工具没有源码权限。
3. **验证与独立审查**。Python 将当前父版和 `context_id` 绑定到提案，检查语法、函数入口、常见危险语句、热点和节点，拒绝同一父版上已提交的源码摘要。Reviewer 阅读完整草案和图证据后只能批准或否决。审核通过后重新核对磁盘摘要和父版，再把内存中的同一份字节提交给控制器。否决与源码错误会产生下一轮能读取的反馈。
4. **接入真实训练器**。[PassPipeline 接口](../graph_rsi/tools/graph/pipeline.py) 只在实验进程内挂接新编译器的首次构图。候选排在原有图优化之后、切图或后端执行之前。按父版继承顺序执行已保留的源码和本轮新增文件。[图审计](../graph_rsi/tools/graph/codepass.py) 检查输入输出、原节点元数据、拓扑、实际改动、二次执行幂等性及必要的调度约束。
5. **验收训练效果**。以 eager、原图与候选对照。随机种子 1337 和 2026 下，比较 loss、参数梯度、输入梯度和 SGD 更新。每个版本预热 6 步，再交替测 20 步，比较中位步时。分配量使用 CPU profiler 正向自分配字节总数的每步均值，增幅超过 3% 或多分配超过 1024 MiB，任一成立即否决。该值不能代表 NPU 峰值显存。
6. **更新策略**。每轮数据分成两部分。`previous` 保留框架的失败代码、实际图变化、数值校验和测量，`reflection` 保留改进建议。下一轮以控制器保留的父版为起点，失败候选不会被继承。基础角色指令在运行中保持固定。另加 `--investigate-prof` 可在[独立方法库](graph-rsi-profiler-loop.md)沉淀验证通过的分析脚本。没有足够证据时应停止。

## 数值失败怎样变成新源码

可对照查看[第一轮完整源码](../examples/hyperinfrarsi/python/offline/flatten_cat_6_8.py.txt)、[第二轮修订版](../examples/hyperinfrarsi/python/offline/flatten_cat_7_8.py.txt)和[两轮观测与独立复测](../examples/hyperinfrarsi/python/offline/evidence.json)。这份早期离线记录与后续双闭环实验来自不同运行。

以下为本地运行 `api-author-verified` 的记录。采样中 `cat` 占算子自耗时 64.28%。FX 图中两个内层拼接都只有一个消费者。

```python
# 原图
left = cat([a, b], dim=1)
right = cat([b, a], dim=1)
features = cat([left, right], dim=1)

# 第一轮，全部展开
features = cat([a, b, b, a], dim=1)

# 第二轮，保留左支路，只展开右支路
left = cat([a, b], dim=1)
features = cat([left, b, a], dim=1)
```

上面是便于阅读的等价示意。真正的源码对 FX 节点执行重连和删除。第一轮触发 `numerical_mismatch`。单独定位时发现输入梯度中有 8 个元素与参考值不同，最大绝对差约 4.66 × 10⁻¹⁰。多分支梯度累加顺序改变可能造成这种差异。我们保持逐项精确比较。第二轮保留较早分支的累加边界，两个种子的检查都通过了。

| 阶段 | 结果 | 原图中位步时 | 候选中位步时 | 加速比 | 每步 CPU 分配量变化 |
|---|---|---:|---:|---:|---:|
| 全部展开 | 输入梯度未通过 | — | — | — | — |
| 只展开右支路 | keep | 4.819 ms | 2.847 ms | 1.693× | −24.9% |
| 独立复测 1 | unstable | 2.429 ms | 1.974 ms | 1.230× | −24.9% |
| 独立复测 2 | unstable | 2.845 ms | 2.234 ms | 1.273× | −24.9% |

**最终判定为性能未确认。** 两次复测都比各自的对照快，但加速比相对初筛的波动超过控制器允许的 5%。达到独立复测次数上限后停止，`target_confirmed=false`。每步 CPU 分配量减少约 3 MiB，图调用节点从 33 个减到 32 个。不同运行的 CPU 计时会波动，不能直接套用表中数值。

## 怎样复查或扩展

| 输出目录下的文件 | 可以检查什么 |
|---|---|
| `sessions/graph/0001.json` | Graph Agent 实际收到的 prof 与 FX 图，以及它提交的完整程序 |
| `draft-0001/draft.py`、`binding.json`、`proposal.json` | 第一次尝试、父版、源码 SHA-256、具体假设和失效条件 |
| `sessions/reviewer/0001.json` | 独立审查时收到的源码及判定 |
| `draft-0001/feedback.json`、`sessions/reflection/0001.json` | 验收失败和对应建议 |
| `sessions/graph/0002.json`、`draft-0002/draft.py` | 下一轮读到了什么，以及哪些代码发生了变化 |
| `experiment/trials/<编号>/audit.json` | 通过预检后产生的逐步计时、图结构、实际改动和数值证据 |
| `experiment/GRAPH_REPORT.md`、`summary.json` | 分别查看训练器台账和包括审查失败在内的角色记录 |
| `experiment/pass.json`、`experiment/rewrite_000.py` | 有保留候选时导出源码。务必检查 `target_confirmed`，导出不表示已达标 |

运行 `python -m unittest discover -s tests -p test_multi_author.py -v` 可检查权限、源码绑定、API 替身、审查否决、篡改、反馈改稿和导入 CSV 的 CPU 端到端流程。缺少 `HP_ROOT` 或训练器依赖时，最后一项会跳过。测试入口见 [test_multi_author.py](../tests/test_multi_author.py)。
