# Graph RSI 离线实践｜在受限算子链中搜索改写

> 本文介绍早期的规则合成与模拟验收。需要让 Agent 从采样直接编写新的 Python 图优化算法，请看[自主编写 Pass 与训练器实测](graph-rsi-python.md)。

[工具说明](../graph_rsi/README.md) · [源码分析与接入方案](hyperinfrarsi.md) · [Codex 工作流](../.agents/skills/graph-rsi/references/hyperinfra.md) · [实验代码](../graph_rsi/backends/cpu/)

假设性能采样显示大量时间花在类型转换上。哪些转换能删？删完有没有改掉梯度？如果同一项优化显存超限，下一轮还会重试吗？

这版可以把这些问题放进一次可复查的实验。**用 `--trainer`，每个候选都会进入 HyperParallel 的 `TextTrainer.train_step`，在 CPU 上真正编译、反向传播、更新参数。** 它使用小模型和合成输入。多卡性能、显存和模型算力利用率（MFU）由模拟器生成，专门检验控制器会不会误收候选。

## 先看一次实际运行

默认图的左路是 `neg → abs → neg → abs`，右路是 `relu → relu → relu`。取负只改变符号，取绝对值会消除符号，左路可以缩成一个 `abs`。但先要确定中间结果没有其他用途，再检查前向和反向数值。

| 第一次实验 | 控制器如何处理 | TextTrainer 图调用数 | 模拟单卡峰值增量 | 模拟 MFU |
| --- | --- | ---: | ---: | ---: |
| 测原图 | 建立对照，固定训练量 | 36 | 0 MiB | 30.00% |
| 缩短左路，故意用大工作区 | 第 2 张逻辑卡超限，保留原图 | 33 | 400 MiB | 拒绝计分 |
| 同一条规则，改用小工作区 | 验收通过，作为新起点 | 33 | 100 MiB | 32.20% |
| 继承左路，再合并重复 ReLU | 再次晋级，超过模拟目标 | 31 | 100 MiB | 33.85% |
| 用新进程独立复测 | 核对规则、源码摘要与结果，确认达标 | 31 | 100 MiB | 33.85% |

**第二次任务也打开了同样的显存压力选项，实际只执行了 4 次。** 第一次复盘写入了显存反例、数值验证方法和两条具体改写。第二次读到反例后，直接从小工作区开始，省掉一次已知失败，另外三条经验均被识别为复用。这里的工作区大小只是模拟器参数。这个例子检验了跨任务反馈，尚不能证明真实显存下降或不同模型普遍受益。

再换成[另一张图](../examples/hyperinfrarsi/feature-chains.json)和[合成的 Ascend 格式采样](../examples/hyperinfrarsi/synthetic/op_statistic.csv)。Cast 占所列算子总时间的 92%，并且新图左路确有连续的 FP16 → FP32 → FP16。第一轮自动生成删除往返转换的规则。第二轮重读图，把右路 `abs → neg → neg → neg` 缩成 `abs → neg`。训练器调用数依次为 **35 → 33 → 31**。单独把采样换成只有 MatMul 的文件，当前能力找不到合适改写，测一次基线后停止，无候选导出。

## 闭环在哪里

```mermaid
flowchart TD
    A["固定目标、负载、预算和显存限制"] --> B["上游控制器建立原图基线"]
    B --> C["读取最佳图、采样和历史经验"]
    C --> D["Codex 或内置规划器提出一个新改写"]
    D --> E["独立进程编译候选，核对命中、数值与显存"]
    E -->|显存超限| F["记录反例，保留父图"]
    F --> C
    E -->|通过| G["上游控制器比较模拟 MFU"]
    G -->|继续搜索| C
    G -->|达到目标| H["同一候选重新编译并复测"]
    H --> I["核对所有实验并回写经验"]
    C -->|无匹配或预算耗尽| I
    I -->|下一个任务| C
```

| 谁负责 | 做了什么 |
| --- | --- |
| [HyperInfraRSI 控制器](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py) | 直接加载上游 `initialize`、`run_trial`、`status`、`recover` 和 `report`，管理预算、当前最佳、晋级、复测与台账。旧 `agent-step` 不参与这一轮判定 |
| [Codex Skill](../.agents/skills/graph-rsi/SKILL.md) 与 [规划器](../graph_rsi/backends/cpu/planner.py) | 把最佳图、当前采样、以前失败的改写、可用规则和剩余预算放进 `graph_context.json`。Agent 提出可证伪的假设，或让 Python 自动提案 |
| [规则合成](../graph_rsi/backends/cpu/fx.py) 与 [插入位置](../graph_rsi/tools/graph/pipeline.py) | 从实际 FX 算子链推导更短的等价写法，生成内容 ID，构造 `SynthesizedPass`。在原生调度之后、流水线切分和终端后端之前插入。进程退出前还原钩子 |
| [执行与验收](../graph_rsi/backends/cpu/adapter.py) | 五个阶段分别负责预检、基准、采样、验证、清理。预检在独立进程完成 CPU 计算与分开的计时和采样。后续阶段生成模拟台账，核对原始记录、工作量、各卡数据与证据摘要 |
| [经验适配](../graph_rsi/backends/cpu/learning.py) 和[上游经验模块](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py) | 从上游台账读出成功和失败的全部事件，逐项绑定证据。调用上游 `synchronize` 去重、写入独立的 Skill 和经验注册表。下个任务重新读取，不修改原仓库或模型权重 |

[入口](../graph_rsi/backends/cpu/upstream.py)核对上游 Git 版本和相关目录，适配 Windows 单进程锁和超时，给实验凭据补充摘要和模拟标志。只对可信的干净工作区和自己的运行目录执行。摘要用于发现错用或改动，不能隔离有本地写权限的代码。

## 自己跑一遍

在 RSI 根目录使用独立的 Python 环境。实测为 Python 3.12、PyTorch 2.9.1 CPU、Transformers 5.13.0、torchdata 0.11.0 和 OmegaConf 2.3.0。需要 Git。准备好依赖和代码后运行阶段无需联网，不需要权重、数据集、NPU 或模型服务。

```bash
git clone https://github.com/mindspore-ai/hyper-parallel.git ../hp-infra
git -C ../hp-infra checkout --detach 6c7d5462017fa1d025bc54aec34869229924100e
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ../hp-infra/requirements.txt transformers==5.13.0 torchdata==0.11.0
```

如果已有上游工作区，可直接指定相同提交的独立检出目录。下文命令显式给出 `--hp`，也可设置环境变量 `HP_ROOT` 后省略。Windows PowerShell 建议先执行 `$env:PYTHONUTF8 = "1"`，让上游读写中文时使用 UTF-8。旧八卡入口使用的版本保护保持原样。

```bash
python -m graph_rsi infra run --hp ../hp-infra --trainer --out runs/first --memory runs/knowledge --stress-memory
python -m graph_rsi infra run --hp ../hp-infra --trainer --out runs/second --memory runs/knowledge --stress-memory
python -m graph_rsi infra run --hp ../hp-infra --trainer --out runs/cast --memory runs/knowledge --graph examples/hyperinfrarsi/feature-chains.json --prof examples/hyperinfrarsi/synthetic
```

- `--out` 每次用新目录。`--memory` 第一次传空目录或新路径，之后可以共用。省略时只在当前任务下存经验。独立经验库适合串行复用。
- `--trainer` 增加训练器验证和采样。省略时仍会跑真实 [GraphCompiler](../graph_rsi/backends/cpu/native.py) 和独立 FX 对照。`--stress-memory` 专门注入大工作区反例，正常搜索默认用小工作区。
- `--prof` 接收一张卡的 `op_statistic.csv`、`kernel_details.csv` 或对应导出目录。CSV 提供算子时间占比，不能还原模型依赖。`--graph` 描述小模型的两条输入链。缺省用内置图。外部热点、训练器图和编译器图都支持时才会试。
- `--target-mfu 33` 表示模拟目标 33%。`--max-trials 5` 表示基线后最多再执行五次，失败和复测都计数。`--budget-s 900` 是默认秒数。没有达到目标也要复盘。

## Agent 怎样提出一条自己设计的规则

`infra run` 由 Python 确定性地选择下一项实验，不会在后台发起模型请求。要让 Codex 自己归因、撰写提案和补充经验，打开仓库根目录，直接交给它这条任务。

> 使用 $graph-rsi 的 HyperInfraRSI 离线工作流，加 --trainer。用默认图测基线，目标模拟 MFU 31%，基线后最多两次。先只验证取负是否多余，保留两次 abs。成功后独立复测，记录怎样区分删除取负和合并 abs 的效果。不要上真机。

执行顺序如下。每一步都读取刚刚产出的上下文，示例路径中的 `proposal.json` 和 `notes.json` 由 Agent 按本轮证据填写。

```bash
python -m graph_rsi infra init --hp ../hp-infra --trainer --out runs/agent --memory runs/agent-knowledge --target-mfu 31 --max-trials 2
python -m graph_rsi infra status --hp ../hp-infra --out runs/agent
# 当 next_action 为 propose，读取 graph_context.json，写好 proposal.json
python -m graph_rsi infra step --hp ../hp-infra --out runs/agent --proposal runs/agent/proposal.json
# 只在 next_action 为 confirm_best 时不带提案，重测同一改写
python -m graph_rsi infra step --hp ../hp-infra --out runs/agent
# 可省略 --lessons，基础复盘仍会自动执行
python -m graph_rsi infra finalize --hp ../hp-infra --out runs/agent --lessons runs/agent/notes.json
```

**这次 Agent 特意没有选最短形式。** 内置规划器倾向把四个调用缩成一个 `abs`。Agent 为了区分两个因素，提出只删两次 `neg`，保留 `abs → abs`。框架独立计算规则 ID，复测时仍是同一条规则。训练器图从 36 个调用降到 34 个，下一份采样和图中仍能看到可单独研究的重复 `abs`。

从最新的 `graph_context.json` 里取 `suggestion` 对象作为草案。下列尖括号是占位符，不要照抄。不同任务的父版本和上下文不同。

```json
{
  "context_id": "<本轮 context_id>",
  "parent": "<本轮 parent>",
  "scope": "bounded",
  "rule": {
    "pattern": ["neg", "abs", "neg", "abs"],
    "replacement": ["abs", "abs"]
  },
  "observation": "图中两次取负的结果都只进入 abs，CPU 采样也有 neg。",
  "mechanism": "取绝对值会消除符号，先只删两次取负。",
  "expected_effect": "减少两个调用，保留两次 abs 供后续单独归因。",
  "falsifier": "若仍有该取负链，或损失、梯度、参数更新有差异，放弃改写。",
  "compatibility": "仅限同阶段、单消费者的有限浮点输入，检查正负零。"
}
```

`notes.json` 是数组。下例用本次实际试验 ID 演示，复现时换成自己台账中的 `keep` 和 `confirmed` 记录。每个文件上限为 16 KiB。正文只写可核实的方法和适用范围，设备性能结论会暂缓。限制说明若提及性能，原文保留在本次草案，经验库使用统一的离线适用声明。

```json
[
  {
    "id": "isolate-negation",
    "event_ids": ["001-b6788503", "002-6dc1a9b4"],
    "title": "单独验证取负的删除",
    "keywords": ["negation", "absolute", "pair"],
    "trigger": "两次取负分别只被紧邻的取绝对值操作读取。",
    "mechanism": "取负只改变符号，取绝对值会消除这个差异。",
    "claim": "可先只删取负，保留两次取绝对值，分别验证两种改动。",
    "applicability": "单消费者静态特征链的有限浮点输入。",
    "limits": "换图后须复查其他使用者和零点梯度。"
  }
]
```

中断后用 `infra status` 检查。若有 `pending`，确认旧进程已退出，再用 `infra recover` 登记中断并清理。`infra resume` 可以交给内置规划器完成剩余实验和复盘。都需要同一 `--hp` 和 `--out`。已经复盘的任务不会继续试新方案。

## 结果如何读，经验留在哪里

| 文件 | 最有用的内容 |
| --- | --- |
| `GRAPH_REPORT.md` | 按实验列出是否接受、两种原生图的调用数、CPU 计时、模拟显存与 MFU，最后列出改写和每条经验的去向 |
| `graph_context.json` | 下一步动作、当前最佳、已试方案、采样热点、匹配位置、已有经验和建议提案 |
| `trials/<id>/audit.json` | 规则是否执行、图指纹、两组种子的数值检查、原生采样和未开 profiler 的单步计时。加 `--trainer` 后有额外的训练器对照数据 |
| `trials/<id>/result.json` 和 `failure.json` | 控制器的判定与具体失败原因。显存超限由验证器退出，上游记作 `crash`，本地细分为 `memory_limit` |
| `controller.json` 和 `pass.json` | 先看 `target_confirmed`。只要有被接受的改写，复盘时就导出当前最佳规则，预算用完也可能有文件。导出不代表已经复测或获准部署 |
| `rsi/review.json`、`rsi/report.json` 和 `RSI_REPORT.md` | `complete` 表示台账已审完。`new` 表示新增，`reuse` 表示复用，`defer` 表示只保留在本次任务。两者要分开看 |
| `<memory>/.agent/learning/registry.json` 和 `<memory>/.agent/skills/graph-rsi/` | 跨任务使用的经验、索引与说明。它们与仓库里的 Codex 入口 `.agents/skills/` 分开 |

自动复盘保留有证据的反例。具体改写只有通过独立复测并达标后才会作为匹配线索写入。没有外部采样时，内置规划器按能删掉的已采样调用数排序，历史命中只在同等条件下影响先后。有外部采样时按可删算子的时间份额排序。Agent 可以结合经验文字选择另一项实验。任一分支都必须重验，不能直接继承上次分数。

## 验证边界

**哪些是实际执行的？** [训练器适配](../graph_rsi/backends/cpu/trainer.py)使用真实的 [TextTrainer.train_step](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/trainer/text_trainer.py#L302-L358) 和 BaseTrainer 的图模式分支。用一个参数的小模型、合成批次和 CPU 同步替代分布式环境初始化，关闭 FSDP、流水线、重叠和设备后端。原图和改写图各自与 eager 对照两次更新，另采样两步。独立 FX 检查还比较输入梯度与带符号的零。示例环境的 PyTorch 会提示缺少 `torch.compiler._patch_engine_backward`，这些用例的对照均已通过，更复杂的反向图仍须重验。

**能设计多广的 Pass？** 目前在连续、单消费者、已知布局的链内生成新规则。支持 2 到 8 个 `neg`、`abs`、`relu` 的组合，枚举更短的子序列，核对有限浮点输入为负数、负零、正零、正数时的值和反向梯度。Cast 仅考虑前向 FP16 严格升精度再返回的精确路径。FP32 先降到 FP16 再转回会损失信息，不能删。遇到未知布局、额外消费者、别名风险或通信边界就跳过。提案不能执行任意 Python。新算子族、通信调度和组合融合仍需添加匹配、证明与测试，再开新基线。

**模拟数据怎么来的？** 两个逻辑 rank 记录 22 步，取第 3 至 22 步。固定训练量为每步 60 GFLOP，每个逻辑设备的峰值为 1 TFLOP/s。模拟整步时间等于 50 ms 加上 50 ms 乘以独立 FX 图剩余调用数与原始调用数的比值。这张图包括 SGD 更新，节点数不同于训练器图。上游控制器要求相对提升超过 2% 的噪声带，并独立复测。逐卡检查 allocated 和 reserved 相对最初基线的增量，超过 3% 或 1024 MiB 即拒绝。模拟器特意让大工作区在一张卡上增长 4%，以测试否决是否生效。CPU 计时来自单独的 GraphCompiler 小模型，预热 3 步后取 20 步中位数，不参与晋级。节点减少不能证明 NPU 的整步耗时下降。

**怎样接自己的训练图？** 可参考[原生编译器测试](../tests/test_infra_compiler.py)。在独立进程、关闭终端捕获的基线上，用 `design_for(baseline_compiler, profile)` 从已有联合图合成规则。新训练器第一次调用 `train_step` 时用 `with training_pass(trainer.base.graph_compiler, rules) as audit:` 包住这次调用，退出后检查 `audit["hits"]`。钩子临时替换进程内的 `PassPipeline.build`，不能在并发训练服务中使用。把真实大模型接入自动晋级前，还要提供目标负载、各卡时间线与显存、分布式数值对照，并换掉模拟计分。

## 回归测试

在同一个 Python 环境设置 `HP_ROOT` 指向上面的干净检出目录。PowerShell 用 `$env:HP_ROOT = (Resolve-Path ../hp-infra).Path`，Bash 用 `export HP_ROOT="$(cd ../hp-infra && pwd)"`。

```bash
python -m unittest discover -s tests -v
python examples/hyperinfrarsi/check_contract.py ../hp-infra
```

没有 `HP_ROOT` 时会跳过上游集成测试。缺少训练器可选依赖时，检查是否跳过了 `test_text_trainer_runs_the_agent_rule_and_reprofiles`。上游工作区、原始 prof 和各次运行产生的经验均留在本机。
