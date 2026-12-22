# 让 Agent 自己读源码、选方案和验证

这条路径用于 HyperParallel 的 DSV4.1 NPU 实验。在 Windows 上运行 `api-multi --autonomous-pass`，指定一份可重放的训练配方、预算和显存约束。Agent 自己判断哪段等待可能拖慢整个训练步，查当前训练版本的源码，决定是否调用 HyperParallel 上游 Pass 或独立实现。两种来源分别记录。禁止选用 RSI 仓库内置的变换和示例。

## 一轮实验怎样推动下一轮

```mermaid
flowchart TD
    A[原图或已复验的父版] --> B[无采样计时，再单独采集八卡 Prof]
    B --> C[Profiler 对齐卡和步，找等待和关键路径]
    C --> D[Planner 提出可证伪假设并选取图节点]
    D --> E[开发角色查询 FX 图和本次训练用的 HyperParallel 源码]
    E --> F{模型提交的源码来自哪里}
    F -->|上游| G[核实公开类、配置和源码证据]
    F -->|独立实现| H[检查图改写及其来源]
    G --> I[独立审查，调度类变换另做图回放]
    H --> I
    I -->|有反例| D
    I -->|允许上卡| J[真机数值、命中、计时和逐卡显存检查]
    J --> K[采集有效候选的 Prof，与提交时父版比较]
    K --> L[Profiler 检验预测和瓶颈转移，达标候选交替复验]
    L --> M[Reflection 写下证据、失败原因和适用条件]
    M -->|复验通过| A
    M -->|继续修改或换假设，保持父版| D
    M -->|预算耗尽| N[归档结果和经验]
```

角色用隔离会话工作。Python 从 [NPU 角色说明](../graph_rsi/agents/skills/npu) 加载每个角色的指令，通过只读工具返回证据并校验提交。通信、图、显存三个开发角色由 Planner 按轮选择一个。开发角色的指令由[角色职责与公共要求](../graph_rsi/agents/team.py)合并，通用约束见 [developer.md](../graph_rsi/agents/skills/npu/developer.md)。开发者可以发起最多三轮取证，每轮至多六个请求，包括列目录、搜索、按行读取和查询图节点。模型不能通过这个通道执行命令、访问别的仓库或随意读取训练机文件。

自主模式不向角色发送 RSI 内置变换菜单、旧方案排序或起步源码。候选分析会回到下一轮，允许根据反证修改本任务已提交的候选。失败层不能直接叠加到已接受的版本。跨任务测量摘要只取匹配训练环境和父版、且能核对原始回执的记录。要从原图开始并隔离所有旧代码，使用全新经验库，省略 `--inherit-run`。要延续本次自主实验，后续任务可复用这份独立库。

## 如何确定代码来源

- `authored` 表示模型提交了独立的 FX 图改写。控制器检查从入口能否到达改图逻辑，再由真实图验证是否命中。
- `hyperparallel` 表示直接调用训练版本的上游实现。当前接口限定为定义模块里的公开 GraphPass 子类、无参构造、标准 run 接口及仅含标量常量的 PassConfig。模型必须读到相关的类、方法并引用已读源码。设备检查类来源、配置、图接口、通信组一致性和幂等性。接口不兼容的上游实现不会自动放行。
- 两条路径都检查实际源文件和版本、模型提案、独立审查、提交层及完整链的摘要。控制器拒绝 RSI 内置接口，对照仓内示例检查整层语法树，包括简单的变量改名。这个检查无法证明两段任意程序在语义上不相同。审查和执行记录仍须保留。
- 模型提交的 Python 仅可在可信隔离环境运行。静态检查、回放和数值对照都有边界，不能当作沙箱或完整的等价性证明。

## 启动与续跑

在 RSI 仓库根目录运行。先登录本地 Codex CLI，将 SSH 别名、容器名、逗号分隔的八张卡编号和训练机上的 DSV4.1 配方目录分别写入环境变量 NPU_HOST、NPU_CONTAINER、NPU_DEVICES 和 DSV41_RECIPE。角色单独设置的 `GRAPH_RSI_<角色>_MODEL` 优先于 `--model`，可在会话记录里逐一核对。以下命令会使用在线模型和真实 NPU。

```powershell
$run = "runs/dsv41-autonomous-" + (Get-Date -Format "yyyyMMdd-HHmmss")
$recipe = $env:DSV41_RECIPE
python -m graph_rsi api-multi --backend codex --model gpt-6.3-astra `
  --out $run --npu $env:NPU_HOST --container $env:NPU_CONTAINER --devices $env:NPU_DEVICES `
  --recipe $recipe --write-pass --trust-python --autonomous-pass `
  --memory "$run-bank" --profile-memory --profile-candidates `
  --budget-s 7200 --max-rounds 6 --measured-trials 3 --min-gain 0.005 `
  --target-speedup 1.03 --patience 6 --direction-limit 6 --wait-devices-s 600
```

首次启动使用新目录。若提交前设备繁忙，控制器在剩余时间足够时分段等待，保留已审方案，不占卡、不重复向模型提案。进程退出后需重新规划尚未提交的提案。续跑使用原来的 `$run`，控制器从任务记录恢复设置和剩余时间。

```powershell
python -m graph_rsi api-multi --backend codex --model gpt-6.3-astra `
  --out $run --npu $env:NPU_HOST --write-pass --trust-python --resume
```

## 如何读结果

1. 看 `mission.json` 中的 `autonomous`、`continuous.inherited` 和设备版本。继承为空表示原图起跑。看 `api-*/sessions/*/session.json` 的模型名和实际响应次数。启用某个角色不等于它参与了本轮。
2. 看 `authorship-*.json` 里记录的两个角色文件、引用行号和来源。开发记录的 `view.research_history` 是它主动查询到的源码和图，`result.source` 是未经改写的提交文本。`t*.py` 保留实际提交的完整链。审查拒绝记录在 `api-*/rejections.json`。
3. 看 `candidate-evidence-*.json` 中同卡同步的 `cross_rank` 和 `timed`。掩盖率用共同卡步的重叠时间之和除以通信时间之和。还要看未掩盖的绝对时间、慢卡和各步方向。采样有扰动，单次变化只提供线索。
4. 看 `overlap-report.md` 和 `summary.json`。控制器按训练收益、逐卡显存和数值复验保留最优版本。判断是否同时改善通算掩盖，另查同父版的成对采样。缺少采样时不能声称掩盖率提高。可用 `python -m graph_rsi.experiment.overlap_report $run` 重新核对并生成报告。

每次计时跑 30 步，取后 22 步逐步最慢卡耗时的中位数，吞吐按整个稳态区间计算。分配和预留显存分别逐卡检查，增幅必须同时满足 3% 和 1024 MiB 两个上限。候选通过初筛后做两组 A、B、B、A 交替测试，A 为父版，B 为候选。两组稳态收益都须超过最低增益与对照波动的较大者，并且全程耗时都要缩短。另检查相对原图的累计收益和显存。

示例预算最多提交 6 次，目标拿到 3 个有效计时候选，最长两小时。没有改变图、执行失败和提交前驳回要分开统计。可用时间不足、设备阻塞或连续拒绝也可能提前结束。1.03 倍是记录目标，不能用来代替复验。
