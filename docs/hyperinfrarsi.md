# HyperInfraRSI 源码拆解｜从一次训练实验到下一条优化规则

> 最新实践见[从 prof 编写 Python Pass](graph-rsi-python.md)。Agent 可以在不修改控制器或扩展注册表的情况下实现新的 FX 图优化。

> **配套实现**　[从 prof 设计 Pass，跑通 HyperInfraRSI 离线闭环](graph-rsi-hyperinfra.md)。已经接通原生控制器、联合图改写和经验回写。本文保留当时的源码分析和多卡扩展设计。第六节的多通信等待调度仍待验证。

[返回总览](../README.md) · [目标](#goal) · [Skill 分工](#skills) · [实验循环](#loop) · [经验回写](#learn) · [静态图扩展](#graph) · [首轮实验](#first) · [离线复现](#test)

假设 Agent 试了一个图优化，训练快了 6%，但第 7 张卡显存多用了 2 GiB。下一轮应该从哪个版本出发？这次失败能留下什么？

在 HyperInfraRSI 里，**代码和经验走两条路**。每轮从当前比较系列里通过检查的最佳版本继续。失败记录也交给 Agent，帮助它决定下一步该缩小预取范围、改调度，还是放弃这个方向。真正值得长期保留的结论，再写回下一次任务会读到的 Skill 或会执行的检查。

这里还有一个容易漏掉的前提。**公开控制器没有内置逐卡显存上限。** 我们用它的原版函数跑了一个反例。即使在结果里填上 `memory_budget.passed=false`，一个速度更快的候选仍会得到 `keep`。接入 `graph_trainer` 时，必须让独立验证器在超限时阻止晋级。[看离线复现](#test)

> **阅读范围**　分析固定到 HyperParallel [`6c7d546` 的 `.agent/` 目录](https://github.com/mindspore-ai/hyper-parallel/tree/6c7d5462017fa1d025bc54aec34869229924100e/.agent)和本仓库 [`2ca4de9` 的 `graph_rsi`](https://github.com/wanlinan/RSI/tree/2ca4de94b9451691027eaea565640f46a3eb557c/graph_rsi)。前四节解释公开实现，第五、六节给出接入设计。最后一节是本次运行的离线检查。没有启动 NPU 训练。

## 一张图看懂谁在循环

下图按公开源码重画，展示默认模式下的实验和复盘过程，论文原图见 [图 1](https://arxiv.org/html/2612.05885v1#S2) 和 [图 8](https://arxiv.org/html/2612.05885v1#S4)。[官方设计说明](https://github.com/mindspore-ai/hyper-parallel/issues/1519)把调研、模型适配、单机正确性、分布式等价性放在性能优化之前。已经验收过的训练基线可以直接进入性能阶段 S4。

```mermaid
flowchart TD
    U["人设目标、约束和预算"] --> B["建立训练基线"]
    B --> A["Agent 读最佳版本的采样和失败记录"]
    A --> P["选一个瓶颈，写出可检验的假设"]
    P -->|"可选"| L["autoresearch 局部实验"]
    L -->|"失败，记原因"| A
    L -->|"通过"| T["mfu-riser 完整训练试验"]
    P -->|"直接试验"| T
    T --> K["判分并保存证据<br/>通过且提速才更新最佳版本"]
    K --> S{"Agent 读 status"}
    S -->|"继续优化"| A
    S -->|"正式达标"| C["独立复测相同方案"]
    C -->|"不稳定或未达标"| S
    C -->|"稳定且达标"| R["Agent 复盘全部实验"]
    S -->|"预算用尽"| R
    R --> W["校验、去重，写回 Skill 和测试"]
    W -.->|"后续任务复用"| A
```

第一圈让**这次训练更快**。第二圈改变**今后做实验的方法**。例如“把预取设为 0.25 GiB”只是一份配置。“试预取时先分离等待后移和提前发起，分别验证通信时间及显存”才是一条可复用的实验方法。它仍须经过证据审查。

<a id="goal"></a>
## 1. 目标怎样变成能执行的判断？

### 先算还差多少毫秒

[`step_time_budget()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L92-L105) 用已有的完整步时和 MFU（模型算力利用率）反推时间预算。假设卡数、设备峰值和每步有效模型工作量都固定，当前一步 100 ms，MFU 30%，目标 33%。

```text
目标步时 = 当前平均步时 × 当前 MFU ÷ 目标 MFU
         = 100 × 30 ÷ 33 = 90.91 ms
还要节省 = 100 − 90.91 = 9.09 ms
```

如果通信总长 18 ms，已有 15 ms 藏在计算下面，单靠消掉剩余等待最多直接挽回 3 ms。即使做到了也还差约 6 ms。Agent 应同时寻找另一项独立开销，或者重新评估目标。跨流并发时间不能重复相加。

[`validate_measurement()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L322-L384) 按整个窗口重新计算成绩。它检查每一步的 FLOPs、token 数和时间，再做汇总。

```text
窗口 MFU (%) = 100 × 全局有效模型 FLOPs 总和
                  ÷ (完整训练步耗时总和 × 设备数 × 单设备峰值 FLOP/s)
每卡吞吐     = 全局有效 token 总和 ÷ 完整训练步耗时总和 ÷ 设备数
```

- **固定负载时**，MFU 和吞吐的排序一致。把重计算算进有效模型工作会奖励额外开销。实际执行的工作量可另报 HFU，并写明计数器覆盖了哪些步。[工作量核算](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/acceptance.md#L17-L44) · [HFU 计算](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L248-L279)
- **改变批量或序列长度时**，吞吐和 MFU 可能反向变化。上游允许对事前声明的容量字段另开关联实验，重新测基线。本文的图优化固定这些字段，避免把换负载产生的变化归给 Pass。[跨系列规则](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L176-L199)

上游还配了一个[微批次数估算脚本](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/plan_accumulation.py#L68-L128)。它先测一份、两份微批次的完整更新时间，拟合“固定开销 + 每份微批次开销 × 份数”，再用其他观测值检查预测误差。已有观测超出容差时就停止外推。这个思路可以借给图优化，例如先判断节省量主要来自每个微批次都会重复的计算，还是每次参数更新才发生一次的操作。预测只用于安排实验次序。

### 把不可妥协的条件写进实验配置

| 要决定的事 | 源码中如何表达 | 对静态图优化的影响 |
| --- | --- | --- |
| 比谁快 | `workload` 冻结模型、权重身份、数据、优化器、精度、路由、并行规模、峰值、计时范围等 | 相同模型和输入重新启动，逐步核对 token 和有效 FLOPs |
| 达到什么程度 | `target_mfu_percent` 是绝对目标，`noise_fraction` 是相对当前最佳的最小改善门槛 | 目标 33% 和噪声 2% 含义不同。30% 提至 30.5% 仅相对提升 1.67% |
| 允许试多久 | `max_trials`、`max_seconds`、`command_timeout_seconds` | 基线占首条记录，之后失败和复测都占次数。预算要预留复测 |
| 证据要多强 | `performance_policy.validation_level` 可选 `screening` 或 `acceptance` | 快筛仍须验证实现正确和路径命中。正式验收需要数值等价，默认至少 20 个计时步 |
| 何时更新经验 | `rsi_mode` 默认 `acceptance`，也可选 `continuous` | 前者收尾集中复盘，后者每次清理完成后就处理。这个开关与上面的验收等级独立 |

配置约束见 [`validate_config()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L108-L174)、[实验预算判断](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L167-L183) 和 [`run.json` 范例](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/contracts.md#L9-L96)。范例中的设备峰值、目标、次数和噪声值需由任务方指定或用实际测量确定。

### 论文里有个值得借鉴的归因案例

[第 5.7 节](https://arxiv.org/html/2612.05885v1#S5.SS7)利用已有的 DeepSeek V4.1 Flash 实验记录分析 25% MFU 目标。一次快筛达到 17.55%，但标量正确性检查失败，因此不能充当后续比较基线。另一次距目标还差 2.16 秒，四张采样卡上暴露的通信和未覆盖时间约为 1.72 至 2.75 秒。只盯一张卡会对可挽回时间作出不同判断。

最终同负载配对的完整更新从 22.499 秒降到 19.304 秒，MFU 从 22.62% 升到 26.36%。论文明确说明最终组合方案由独立工作开发，HyperInfraRSI 用于分析和评估。这组数据能支持组合方案的效果，无法单独证明某个 Pass 有多快，或是 Agent 自主发现了整套方案。

<a id="skills"></a>
## 2. Skill 怎么配合？Agent 接在哪里？

[`mfu-riser/SKILL.md` 开头](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/SKILL.md#L11-L22)直接指定当前 Agent 做规划。用 Codex 时，读性能报告、定位源码、选择改动、写提案和复盘的就是当前 Codex 会话。Python 脚本中没有另一个模型替它规划。只运行一次 `trial`，会得到一次试验的结果。

[官方目录](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/AGENTS.md#L8-L69)列出多种 Skill。按一次训练优化所需的输入和输出来读，比逐个读目录更容易理解。

| 当前要回答的问题 | Agent 读取的 Skill | 对下一步有用的输出 |
| --- | --- | --- |
| 现有并行方案和显存能支撑这个目标吗？ | [parallel-strategy-analyzer](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/parallel-strategy-analyzer/SKILL.md) 和 [strategy-validator](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/strategy-validator/SKILL.md) | 并行布局、内存和时间估算，能复跑的基线与校验方法。估算只用于排序 |
| 最慢的训练进程在等什么？ | [profiling](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/profiling/SKILL.md)、[memory-analysis](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/memory-analysis/SKILL.md)，必要时 [moe-profiler](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/moe-profiler/SKILL.md) | 稳定步的时间线、算子形状、显存峰值和路由负载。缺失项标明未知 |
| 这个症状以前如何处理？ | [perf-playbook](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/perf-playbook/SKILL.md#L34-L55) | 按症状选手册，查已有实现、硬件版本、兼容性、反例和数值要求 |
| 这个局部改写值得跑整模型吗？ | [autoresearch](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/autoresearch/SKILL.md#L44-L109) | 可选的独立小实验，测真实形状的输出、梯度和局部成本 |
| 放回完整训练后能复现吗？ | [mfu-riser](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/SKILL.md#L56-L91) | 比较当前最佳版本、发起一次训练、读结果、决定下一步 |
| 哪条结论值得长期保留？ | [复盘指引](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/perf-playbook/references/acceptance-learning.md) 和 [经验整合规范](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/autoresearch/references/experience-consolidation.md) | Agent 写出审查意见，程序核对证据、改动和回归结果 |

**Skill 规定思考过程，脚本只执行其中可检查的部分。** 例如 [规划指引](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/planner.md#L1-L33)要求追到真实调用点、关注最慢进程（rank）的关键路径，还要提出能推翻假设的结果。[`validate_plan()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L185-L214) 能查出上一版 ID 过期、字段没填或证据文件不存在。它无法判断“为什么这段等待能省 3 ms”有没有道理。这部分仍要让 Agent 对照时间线和源码解释。

<a id="loop"></a>
## 3. 沿着源码跟一次实验

### 3.1 局部改动和整步训练各有一个控制器

| | `autoresearch` | `mfu-riser` |
| --- | --- | --- |
| 适合的问题 | 改一个算子、子图或脚本，局部结果如何？ | 与当前最优训练实现相比，完整更新是否更快？ |
| 一轮的入口 | `iterate`，Agent 先在允许的文件上改代码 | `trial`，Agent 准备候选工作目录和 `plan.json` |
| 失败怎么恢复 | 先提交实验代码，失败时再提交一次恢复。失败版本仍可追溯 | 让 `best` 继续指向旧结果。Agent 负责从该快照或配置恢复出下一份工作区 |
| 实验留在哪里 | `results.tsv`、`candidates.jsonl`、本地 Git 提交 | `controller.json`、`history.jsonl`、`trials/<id>/` 和源码快照 |

见 [局部实验实现](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/autoresearch/scripts/loop.py#L389-L467) 和 [完整训练实现](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L266-L377)。两个程序可以独立使用。Agent 决定是否先做局部验证，以及怎样把通过的小实验参数或补丁带进完整训练。不能把局部基准的 `keep` 当成整步胜出。

### 3.2 一份提案如何变成一条有据可查的结果？

1. **冻结比较条件。** [`initialize()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L69-L151) 将输入配置存为 `config.json`，记录配置摘要、验收文件哈希、开始时间和截止时间。基线的 `kind=baseline`、`parent=null`、`actions=[]`。之后候选的 `parent` 必须等于当下 `best` 的真实 ID。
2. **让计划可以被证伪。** Agent 写出观察 `observation`、原因 `mechanism`、动作 `actions`、预期 `expected_effect`、推翻条件 `falsifier` 和兼容性 `compatibility`。`evidence` 指向这次测到的证据，`knowledge` 指向借鉴的知识文件。[计划格式](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/contracts.md#L117-L158)
3. **固定实际执行的版本。** [`_prepare_trial()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L292-L321) 对 `source_paths` 中的文件求摘要，生成本轮令牌、`context.json` 和 `source.tar.gz`，标为待完成。后续用令牌排除上一轮的结果，用源码摘要识别不同代码。漏列的依赖不会自动受到保护。
4. **执行一次实验。** [`run_trial()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L323-L377) 按下面五个阶段调用实验方提供的命令。控制器设超时、保存日志，检查源码和验收器是否改变，读取测量文件并判分。即使中途失败也会尝试清理。
5. **给下一轮留依据。** [`complete_trial()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L266-L289) 保存详细结果及其哈希，追加历史摘要，只有 `baseline` 和 `keep` 更新最佳指针。Agent 要读 `trials/<id>/result.json`、验收产物和 profile。仅看 `history.jsonl` 会漏掉参数、数值和具体瓶颈。

| 阶段 | 训练项目需要实际完成什么 | 静态图里典型的失败 |
| --- | --- | --- |
| `precheck` | 核对初始化、环境、兼容性，做正确性预检 | 新规则越过原地写入，反向梯度改变 |
| `benchmark` | 关闭 profiler，在统一边界计完整训练步 | 某个 rank 没跑完，或只测了设备异步下发 |
| `profile` | 单独运行同一方案，预热后采集稳定步 | 沿用旧图的采样，或采到首轮编译 |
| `validate` | 从原始记录生成 `measurement.json` 和各项证据 | 只开了配置，实际运行路径没有变化 |
| `cleanup` | 释放本次作业创建的进程和资源 | 清理失败时保留 `pending`，下一次必须先 `recover` |

各阶段在候选工作目录运行，使用 [`RISER_CONTEXT`、`RISER_TRIAL_DIR` 等环境变量](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L216-L265)读取上下文。**官方不附带针对每个集群的训练启动器**，接入方要把自己的训练入口接到这些阶段。[运行条件与输出](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/SKILL.md#L98-L144)

对图模式，建议由适配器从 `RISER_CONTEXT` 读取冻结的任务和计划，向启动器传递 `RISER_TRIAL_TOKEN`，将原始输出隔离在 `RISER_TRIAL_DIR` 下。每个 worker 自己核对 `RISER_WORKSPACE` 中的文件及实际导入路径，避免把期望值 `RISER_SOURCE_DIGEST` 原样抄成实测值。单独采样的 worker 也要留下令牌和实测源码摘要，交给 [`collect_state.py --capture-metadata`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/collect_state.py#L108-L149)，否则控制器无法确认采样来自本次改动。

### 3.3 哪些检查由谁保证？

[`riser_contract.py`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L282-L384) 能复算指标，也能检查证据文件是否存在且摘要正确。模型级的判断需要训练项目提供可信的验证器。

- **控制器可直接核对**　运行 rank 是否齐全、步数和计时窗口是否正确、各进程上报的源码摘要和本轮令牌是否匹配、是否关闭计时阶段的 profiler、每步 token 与 FLOPs 是否和对照一致、MFU 算术是否正确。
- **项目验证器需要证明**　实际加载的权重或初始化是否一致，输入、损失、梯度和语义是否等价，时间边界是否真实，候选是否执行。声明通过并附哈希只能证明文件与声明相符。上游的 [逐卡核查脚本](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/audit_rank_steps.py#L90-L124)也列出了它没有验证的部分。 例如相近的损失和梯度范数不能证明每个梯度元素都相同。融合改写还需要对照[模块前向输出、输入梯度与参数梯度](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/acceptance.md#L57-L62)。
- **采样有覆盖范围**　[`collect_state.py`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/collect_state.py#L41-L105) 汇总形状、类型、次数和耗时，要求提供预热和至少两个有效采样步。计算核汇总会过滤通信类事件，跨流总时长也可能超过墙钟时间。分析通信要回到时间线，确认最慢卡上哪些区间真的阻塞后续工作。

### 3.4 什么时候继续、接受或者停下来？

[`decide()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L387-L405) 的主逻辑很短。设噪声为 2%，目标 MFU 为 33%。以下各行是独立的算例。

| 场景 | 当前最佳 → 本次 MFU | 返回 | Agent 接下来做什么 |
| --- | --- | --- | --- |
| 改善太小 | 30% → 30.5% | `discard` | 不改最佳版本，保留结果解释噪声或收益不足 |
| 改善足够 | 30% → 30.9% | `keep` | 由 30.9% 这版继续，重新找最慢路径 |
| 正式达标 | 32% → 33.1% | `keep` | 用相同源码、动作和范围独立 `confirm` |
| 复测稳定但跌破目标 | 33.1% → 32.9% | `confirmed` | 两次结果接近，但 `target_confirmed` 仍为假 |
| 复测意外更快 | 33.1% → 35% | `unstable` | 偏离已超过噪声带，排查环境和计时 |
| 复测稳定且都达标 | 33.1% → 33.2% | `confirmed` | 正式系列可标记达标，进入复盘 |

候选要求相对提升**严格超过**噪声。复测要求相对偏差的绝对值落在噪声内。只有正式验收的最佳版本和复测都达标，控制器才在 `confirmed` 时设置 [`target_confirmed`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L351-L360)。验证异常通常归为 `crash`。建议图适配器另存 `memory_limit`、`no_effect` 或 `numerical_mismatch` 等具体原因，以免下一轮把显存超限当作普通进程崩溃。

[`status()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L404-L448) 输出建议动作。低于设定的低利用率阈值时先做关键路径诊断，通常则读最新最佳方案的采样。快筛达标会提示 `start_acceptance_series`，正式系列达标提示 `confirm_best`。停止且复盘未完成时提示 `finalize_learning`，对应命令是 `finalize`。

**这里需要 Agent 持续驱动。** 它读取建议，创建下一份计划并再次调用控制器。即使 `confirmed`，复测未达标时仍可能再次收到 `confirm_best`。应记录不稳定的原因和复测次数，防止反复尝试直到偶然过线。程序按 `max_trials + 1` 条已登记尝试及截止时间停机，计划在登记前因格式错误被拒则不占试验次数。新系列有自己的预算，整个任务的总卡时还要由外层统一管理。

在 Linux 上，Agent 对[同一个 Python 入口](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L506-L541)反复调用不同命令。下面展示一次正式系列的调用顺序。文件需要由 Agent 和训练适配器按实际任务准备。

```bash
ctl=.agent/skills/mfu-riser/scripts/mfu_riser.py
python "$ctl" init --run-dir "$RUN" --config run.json
python "$ctl" trial --run-dir "$RUN" --plan baseline.json
python "$ctl" status --run-dir "$RUN"
# Agent 读基线证据、改代码或配置，并写下一份计划
python "$ctl" trial --run-dir "$RUN" --plan candidate.json
python "$ctl" status --run-dir "$RUN"
# 继续、复测或停止由 status 和剩余预算决定
# 停止后，Agent 按 review-task.json 完成 rsi/review.json
python "$ctl" finalize --run-dir "$RUN"
python "$ctl" report --run-dir "$RUN"
```

若尚未提交审查意见，首次 `finalize` 会生成待办并返回非零状态。Agent 补齐审查、处理冲突后要重新执行，核对 `complete`。

<a id="learn"></a>
## 4. 实验经验怎样进入下一轮，又怎样留给下一个任务？

### 短期记忆保留失败条件

假设提前预取参数能减少等待，但多出来的驻留张量导致显存超限。此时最佳配置不变。下一轮可以减少在途参数，也可以先通过别的改动释放显存。

局部控制器做得更具体。给失败的方案 A 记上 `--revisit-on memory`。随后方案 B 写明 `--changes memory` 且被保留，[`pending_retries()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/autoresearch/scripts/loop.py#L258-L276) 会把 A 放入 `retry_ready`。Agent 需要把 A 的想法重新应用到 B，再用 `--retry-of` 关联旧提交。[重试流程](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/autoresearch/SKILL.md#L95-L112)不会自行套用失败补丁。完整训练的 `mfu-riser` 使用最佳结果和历史记录，不能假设它也有同一个重试队列。

### 长期记忆改变 Skill、检查器和测试

[`rsi_learning.py`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L492-L560) 是两个控制器共用的经验整合入口。默认每次正常清理后把结果排队，停止时进入集中审查。开启 `continuous` 可以在已完成的实验之间审查。两者都需要 Agent 作出因果判断。

| 步骤 | 谁做 | 会留下什么 |
| --- | --- | --- |
| ① 盘点 | Python | [`events()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L165-L208) 从台账收齐基线、成功、失败和被淘汰的记录。默认迭代阶段写 `pending-experiments.json`，状态 `QUEUED` |
| ② 找归属 | Python | [`inventory()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L127-L143) 扫描当前 Skill、代码与测试，记录文件摘要。[`inspect()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L211-L229) 生成 `architecture.json`、`review-task.json` 和 `REVIEW_REQUIRED.md` |
| ③ 归纳 | Agent | 写 `rsi/review.json`，给每条实验填 `coverage`、证据摘要和理由。没产生新知识也要说明。遗漏失败会被 [覆盖检查](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L245-L257) 拦住 |
| ④ 去重 | 程序和 Agent | 每条规则至少提供两个可检索的英文关键词。[检索函数](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L146-L162) 从匹配至少一半关键词的文档中取前五份。Agent 对照原文判断相同、补充或不同。规范化后完全相同的主张可按指纹复用 |
| ⑤ 写回 | Python | [`_plan_lesson()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L303-L378) 处理 `new / update / reuse / defer / reject`。新规则写入归属 Skill 的 `references/experience/<id>.md`，在 `SKILL.md` 加入口。更新已有条目需提交具体修改 |
| ⑥ 验证和留版 | Python | 可执行改动须列回归测试和验证命令。[应用与保护逻辑](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L371-L450) 检查受保护路径，验证失败回滚此次写入。注册表记录版本、文件和证据摘要 |

这里的 `BLOCKED` 表示审查或验证没过，`COMPLETE` 表示整合已完成。**性能达标和经验完成是两个独立结果。** 达不到目标的任务仍可能产出有价值的负例。证据不足的观察可 `defer`，不必强造一条成功经验。新建或更新的资格为 `validated` 或 `negative`，资格的合理性仍靠审查。

[`learning_checkpoint()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L493-L504) 优先使用配置的 `learning_repository`，否则可能落到最后一次试验工作区。使用临时目录做候选时，建议明确指定持久化仓库，分开审查训练补丁和经验补丁。`REPORT.md` 报告训练成绩，`RSI_REPORT.md` 和 `rsi/report.json` 报告经验去向。[两个控制器的写回行为](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/autoresearch/references/experience-consolidation.md#L27-L44)有一点区别。`autoresearch` 可为通过审查的经验创建单独的本地提交，`mfu-riser` 写工作区并记录文件摘要。两者都不会自动推送。

### 两条在仓库里能追到的真实经验

**例一，如何避免“MFU 涨了，训练却更慢”。** [论文第 4 节](https://arxiv.org/html/2612.05885v1#S4)追溯了同一条规则的三次修改。最初要求按真实分段核算打包注意力。多模态训练又要求分开计算视觉与文本工作。后来一次上下文从 8K 改成 9K，名义 MFU 上升但吞吐下降，于是规则增加了同负载配对和有效吞吐报告要求。公开[注册表第一个条目](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/learning/registry.json#L4-L31)仍可看到第 3 版、14 个证据摘要和对应的[验收方法](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/acceptance.md#L17-L44)。下一次优化从一开始就按这个口径建基线。

**例二，看到大掩码先做什么。** [`causal-mask-materialization`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/learning/registry.json#L110-L127) 把一次注意力优化拆成了[可复用的诊断步骤](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/perf-playbook/references/feature-scenarios.md#L23-L30)和[数值要求](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/references/acceptance.md#L45-L52)。先以实际形状比较显式掩码和后端隐式因果模式，验证后端路径、输出和梯度。遇到多段打包、填充或滑动窗口，必须保留跨段隔离和可见范围。下一个模型复用的是检查和选择方法，收益重新测。

**公开范围也有限。** 论文图 8 报告 29 条经验、11 条有修订、2 条负面结果。本次逐条统计[公开注册表](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/learning/registry.json)得到 20 条，10 条版本大于 1，没有标为 `negative` 的条目。4 条记录引用的测试路径中有 5 个不同文件在该提交中找不到，包括 [`target-step-time-budget`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/learning/registry.json#L80-L108) 所列的 `tests/ut/tools/test_mfu_riser.py`。因此可以核对规则和代码，无法仅凭这份快照复现论文全部历史实验。

<a id="graph"></a>
## 5. 给 graph_trainer 扩展静态图优化能力

### 5.1 先找准改图的位置和计时的位置

本文用 `graph_trainer` 泛指图模式训练。沿本次核对的文本训练入口，可以追到下面这条路径。

| 位置 | 上游源码做什么 | 适合增加什么 |
| --- | --- | --- |
| [CompileConfig](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/models/build_options.py#L143-L163) 和 [Trainer 基类](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/trainer/base.py#L825-L848) | `enabled` 与 `use_joint_graph` 同时打开，构造 `GraphCompiler` | 保存实际生效的配置、模型和输入约束 |
| [TextTrainer.train_step](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/trainer/text_trainer.py#L302-L351) | 取微批次，经[前反向入口](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/trainer/base.py#L1201-L1218)执行联合图，随后还有梯度处理和优化器、学习率调度器更新 | **完整步在这里计时**，同时区分数据等待、编译、图执行和优化器耗时 |
| [GraphCompiler.compile](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/compiler.py#L437-L503) | 追踪前反向联合图，构造并执行 Pass 流水线，刷新输入约束 | 保存图结构、输入形状、编译次数和各阶段差异。每个候选用新进程重建 |
| [PassPipeline.build / run](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/passes/pipeline.py#L91-L161) | 顺序执行图清理、可选重计算、分片与通信、重叠调度、可选流水线切分和终端后端 | **在这里选改写位置**，按依赖插入 Pass |

联合图把前向和反向表示成可改写的 FX 图，Pass 是对图做一次特定分析或变换的程序。ACLGraph 则捕获已经排好序的执行区域供后续重放。关掉 ACLGraph，仍然能做联合图优化。

```text
追踪联合图
  → 清理无用节点、规范化
  → 可选激活重计算
  → FSDP 分片与通信分桶，或其他梯度归约
  → 原生通信重叠调度
  → 可选流水线切分
  → 可选后端编译或 ACLGraph 捕获
```

- **相邻纯计算、重复转换、冗余子图**　优先在仍看得见计算模式的阶段匹配。若改写影响重计算或分片边界，需检查保存的激活和重算次数。不能把按设计重算的值偷偷改成长时间驻留的缓存。
- **通信等待、梯度归约、参数预取**　先让原生调度运行，检查还有没有暴露的等待。新调度 Pass 放在原生重叠之后、流水线切分与终端后端之前。涉及分桶本身的策略则应接到分桶阶段。
- **主机下发和重放**　仅当时间线指向这类瓶颈时才试捕获。统计编译、捕获、重放和未捕获区域。[当前配置检查](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/pass_config.py#L715-L737) 禁止 ACLGraph 同时搭配流水线并行或 Inductor。

### 5.2 当前 graph_rsi 哪些能复用，哪些要迁移？

本仓库已具备一套可独立工作的[离线实验流程](graph-rsi-agent.md)。建议先保留它，用两步接入官方能力。

**第一步，先接通经验。** 保留 `graph_rsi` 现有判分，将每个测量子任务的 `result.json` 和每轮 `decision.json`、`feedback.json` 关联起来。为每个事件分配唯一 ID，按原始文件字节计算 SHA-256，生成 `rsi/experiments.json`。上游 [`events()`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py#L165-L208) 支持这个外部输入。若目录已有 `controller.json`、非空 `candidates.jsonl` 或 `results.tsv`，程序会优先读取原生台账。应使用无冲突的独立复盘目录，校验每条路径都在目录内，并核对预计任务数和中断记录。

这一步已用模拟器跑过。它解决了“如何让官方经验模块读懂本仓库的历史”。外部索引由导出方建立，上游只知道列出来的记录，导出器漏掉的失败不会被自动发现。模拟结果在真实知识库中应保留为演练，不能升级为硬件性能结论。

**第二步，让官方控制器负责整步判定。** 抽出单次训练适配器，复用原有 worker 和审计逻辑。别把 `agent-step` 整个塞进 `benchmark`。当前 [`AgentCampaign.search()`](../graph_rsi/backends/simulation/protocol.py) 会自行采基线、初筛、复测和晋级，一次调用可能启动多次训练，还会得到两套互相冲突的最佳版本。

| 现有实现 | 接入时的处理 |
| --- | --- |
| [Ascend 入口](../graph_rsi/backends/npu/ascend.py) 固定 HyperParallel `1cf4686`，检查工作区 | 为 `6c7d546` 增加独立版本适配，重新核对训练入口、配置、钩子和数据。保留旧版保护。若要改上游源码，用独立候选工作区和受控补丁清单 |
| [图改写钩子](../graph_rsi/backends/npu/worker.py) 在受限 FSDP 模式下、ACLGraph 前插入 Pass | 首版继续限定已验证的拓扑。若新增 PP、后端或更多阶段，按实际 Pass 顺序注册，检查锚点唯一、缺失即停 |
| [提案解析](../graph_rsi/backends/simulation/proposal.py) 接受 `baseline/best`、证据文本和受限改动 | 将 `best` 解析成官方真实试验 ID，另附证据和知识文件路径。把继承后的**完整配置**写到候选目录并纳入摘要，不能只存参数差异 |
| [采样与测量](../graph_rsi/backends/npu/worker.py) 已有同步计时、输入指纹、峰值和抽样参数 | 新增每个 worker 的真实导入路径、独立源码摘要、初始化证明、每步工作量和关键张量对照。现有[采样默认只选 rank 0](../graph_rsi/backends/npu/ascend.py)，需增加最慢卡和不同角色 |
| [旧版判分](../graph_rsi/legacy/campaign.py) 按中位步时，做两组“原图、候选、候选、原图”复测 | 保留对照测量与波动诊断。官方模式只让 `mfu-riser` 根据整个窗口的有效工作和耗时更新 `best`。中位步时不能直接转换成验收 MFU |
| [历史上下文](../graph_rsi/backends/simulation/context.py) 传递最近 12 条经验和当前最佳配置 | 继续提供近期上下文，同时加载经审查的长期规则。旧版入选结果只作线索，新机器和模型重测 |

特别注意目录。上游找的是 `.agent/skills/<owner>/SKILL.md`，本仓库的 [Codex Skill](../.agents/skills/graph-rsi/SKILL.md) 在 `.agents/skills/`，多了一个 `s`。直接把本仓库路径传给官方写回器，找不到这个归属 Skill。建议在持久的 HyperParallel 学习工作区增设 `.agent/skills/graph-rsi/`，由本仓库的 Codex 入口显式读取该手册和经验索引。另一种选择是为整合器增加路径映射并测试。两边只维护一份规则正文。

### 5.3 适配器具体要交付什么？

上游缺省只接收 `compute_fusion` 类型的候选。图调度、等价改写、激活内存等实验要在初始化前启用 [`performance_policy`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L124-L174)。以下是 `run.json` 要合并的字段片段，完整配置还需要工作负载、预算、冻结的验证器绝对路径和五个阶段的命令。

```json
{
  "rsi_mode": "acceptance",
  "performance_policy": {
    "validation_level": "acceptance",
    "tunable_workload_fields": [],
    "flops_accounting": {"method": "architecture_aware"}
  }
}
```

`workload.model_config_sha256` 填实际模型配置的 64 位小写十六进制摘要。下表把图变换映射到已有类别。新 Pass 不需要发明 `graph_pass` 类别。

| 图变换 | `operator_scope` | [强制的生效检查](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L282-L303)应引用什么证据 |
| --- | --- | --- |
| 延后等待、预取、通信分桶 | `communication` | `candidate_active`，相对父版本的发起或等待位置、通信数量及实际执行时间线 |
| 等价子图替换、消掉冗余转换 | `equivalent_implementation` | `candidate_active`，精确匹配位置、输入形状、执行差异和输出/梯度对照 |
| 重计算范围、激活驻留 | `activation_memory` | `candidate_active`，激活生命周期、重算区间和峰值变化 |
| 多个算子合成一个实现 | `compute_fusion` | `fusion_active` 和 `fallback_correct`，同时验证融合路径和不支持形状时的退回路径 |

还有 `parallel_layout` 和 `optimizer` 两类。本轮建议先固定并行拓扑与优化器，只改联合图。无论选哪个类别，都要核对 `model_semantics`。控制器列出的通用检查之外，适配器还要专门处理三件事。

**一，保留两份对照。** `best` 决定下一轮继承谁，原始图决定累计加速、精度漂移和显存增量。每轮都与上一轮比显存，连续三次各涨 2% 就可能累计涨 6.12%。从快筛切到正式系列时尤其要小心。[上游新基线会重放筛选赢家](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L292-L311)，第一次没有 `reference_trial`。要补测同窗口原图并保存其认证结果，否则只能证明赢家可复现。

**二，把显存上限放进冻结的 `validate`。** 沿用[本仓库已有默认值](../graph_rsi/experiment/contract.py)，同一 rank 分别比较 allocated 和 reserved，基准为该卡多次原图峰值的中位数。每项允许增加两者中更小的值，基准的 3% 或 1,024 MiB。例如基准 10,000 MiB 时只能增加 300 MiB。它们是本仓库建议的起点，可以按任务调整。

```python
# 适配器 validate 阶段示意，父进程检查退出码
from graph_rsi.experiment.judge import MemoryViolation, memory_check

try:
    memory_check(candidate_peaks, original_graph_peaks, frozen_limits)
except MemoryViolation as exc:
    save_failure("memory_limit", exc.metrics)  # 由适配器保存超限的 rank、指标和增量
    raise SystemExit(1)
# 其他检查也全部通过后，再输出 measurement.json
```

[`memory_check()`](../graph_rsi/experiment/judge.py) 需要字节为单位的逐卡数组。缺失、非法的峰值同样必须让验收失败。把验证入口、其依赖、阈值文件和原图对照摘要一同固定。上游[只哈希声明过的文件](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/mfu_riser.py#L69-L101)。候选不能替换被导入的验证器。

**三，独立核算真实工作量。** 按步取各 rank 完整更新耗时的最大值，按逻辑样本去除张量并行等产生的重复 token。上游 [`audit_rank_steps.py`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/audit_rank_steps.py#L41-L62) 会相加上报的 token，输入必须先按拓扑处理。对打包数据、滑窗、压缩注意力和 MoE，按实际有效位置、可见键和激活专家计算，附逐步分项审计。[上游复算](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py#L223-L245) 能查加和是否一致，分项公式本身仍要单独验证。没有可信工作量时，可先报告固定负载的步时与吞吐，不能伪造 MFU 通过控制器。

<a id="first"></a>
## 6. 从一份 prof 到一个新 Pass，第一轮怎么做？

### 6.1 先拆开两个经常混在一起的收益

建议从上游[八卡 DSV4.1 图训练样例](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/examples/dsv41_graph/train_deepseek_v41_graph_fsdp_tp_ep.yaml#L1-L74)做适配。它是四层配置，TP=2、EP=2、PP=1，`load_base_model=false`。需要验证每个 rank 的初始化和复制参数一致性，单靠同一个 seed 不够。打包行形状固定，EP 收到的长度仍可变化，不能假设全图所有形状恒定。样例共 30 步，可先检查第 9 至 30 步这 22 步是否稳定，若还有编译或捕获就重新确定窗口。

假设最慢卡在等参数 AllGather，也就是从其他卡收集分片参数。关键问题是**等待发生太早，还是通信发起太晚**？

[配置定义](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/pass_config.py#L152-L167)和[实际调度代码](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/passes/overlap/overlap_param_gather.py#L298-L326)给了一个很好的对照。`max_in_flight_gb=0` 会阻止提前发起，但仍允许把等待和相关视图操作向后移动。这个参数控制提前驻留的副本量，不能代替整卡峰值限制。

| 实验 | 相比对照改变什么 | 要在图和时间线上看到什么 | 结果如何改变下一步 |
| --- | --- | --- | --- |
| 原图 A/A | 样例两个 FSDP 重叠开关都关，独立重启重复测量 | 初始权重、输入、有效工作和步时波动，逐卡峰值 | 先确定噪声和显存基准，波动过大先排环境 |
| A，单测后移等待 | 开 `fsdp_allgather_prefetch`，预算设为 0 | `fsdp_prefetch.sunk` 增加，发起计数仍为 0，消费者前等待缩短 | 如果已经无明显等待，换下一个瓶颈 |
| B，增加提前发起 | 保持 A 的开关，改为 0.25 GiB | `forward/backward` 出现新增提前发起，未覆盖通信下降 | 超显存就从合格父版试 0.0625 GiB。若发起计数仍为 0，不归因于预取 |
| C，梯度方向 | 仅在反向 ReduceScatter 阻塞时，单独切换 `fsdp_overlap_grad_reduce` | [`launches_advanced` 和 `wait_view_nodes_sunk`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/passes/overlap/overlap_grad_comm.py#L357-L372) 有变化，慢卡尾部等待缩短 | 只在梯度归约仍是主要损失时继续深入 |

这是待测的实验设计。A 若未胜出，B 仍需基于真实 `best` 提案，把两项有效设置都写全。可以用 A 诊断 B 的边际机制，晋级只与当前最佳比较。如果不同候选在预热、数值或采样上不可比，先修复实验再讨论效果。

### 6.2 原生 Pass 已经做过时，Agent 怎样设计新 Pass？

**先从性能采样定位瓶颈，再到 FX 图查依赖，最后看时间线是否按预期改变。** 假设原生调度后仍看到一个过早等待。Agent 先把时间线的 rank、阶段、通信组、张量形状和调用序号对应到实际 FX 节点。只靠同名 kernel 很容易把不同层混在一起。无法唯一定位就先加观测。

```text
原图    发起通信 → 等待参数 → 独立计算 X → 第一次使用参数
候选    发起通信 → 独立计算 X → 等待参数 → 第一次使用参数
```

[已有 `_sink_sites()`](../graph_rsi/tools/graph/passes.py) 可以处理一段相邻且独立的纯计算。原生调度也会移动等待。因此，先查哪些站点被现有规则跳过。若一个新的形状或运行模式没有留下合法位置，实验在这个方向就应该结束。

举个**尚未实现的新 Pass 设计**。如果反复看到多个同阶段等待，且各自消费者之间存在不同长度的计算间隙，可考虑“按首次使用位置安排一组等待”。旧规则遇到另一次等待即停止，新规则先将一组发起、等待和消费者建成依赖关系，再尝试只移动可证明安全的等待，保持集合通信发起顺序与等待相对顺序。若无法证明流同步和内存生命周期条件，保留原图。

1. **写匹配器和拒绝理由。** 匹配支持的通信与等待对，检查别名、原地写入、随机数、副作用、重计算边界、跨流事件和缓冲区释放。遇到未知约束就跳过。记录每个站点被拒绝的原因。
2. **在隔离目录实现。** 用 [本仓库扩展注册表](../graph_rsi/legacy/generated_passes/__init__.py)接入，提案只选已登记的键。Agent 可以写新模块和测试。当前工具检测到源码变化会要求新基线，[保护逻辑](../graph_rsi/backends/simulation/protocol.py)应保留。迁移后将可变候选源码和冻结的执行、验收代码分开管理。
3. **用正反例验证。** 构造能重排、不能重排、已经最优的图。检查 `graph.lint()`、重编译、第二次运行不再改图、前向输出、反向梯度和未命中时的退回路径。CPU 用例通过后，分布式通信顺序和流依赖还要由多卡验证。
4. **证明相对父版本多做了什么。** 记录[图指纹、命中次数、编辑位置和剩余机会](../graph_rsi/tools/graph/passes.py)。对比原生调度后、候选处理后和实际执行三份证据。某些 rank 没有目标子图时，应事先声明适用范围并解释，不能拿局部命中代表全局。
5. **回到原问题。** 移动位置正确、等待缩短，但整步没变，说明这段收益被其他关键路径抵消。若等待没有缩短，优先查真正的依赖、流同步或运行时退回。若整步提升而显存超限，保留失败证据，缩小作用范围后重测。

有一个值得直接补的防误判检查。[旧版 `verify_edits()`](../graph_rsi/legacy/campaign.py) 看到任意 AG 或 RS 桶计数大于零就可能认定分桶生效。新版在特定通信融合条件下会传入 [`fsdp_unit_order`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/compiler.py#L1967-L1974)，[分桶 Pass](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/hyper_parallel/compile/passes/bucketing/bucketing_pass.py#L326-L349) 即使没有打开 `fsdp_bucketing` 也可能构造 RS 桶。应对照父图的桶成员、通信次数和等待区间。**存在桶**与**这次改动新增了有效分桶**是两个不同的判断。

同一次失败也可以变成不同层次的经验。假如 B 比 A 快，却在某张卡上超过显存上限，下一轮从已通过的 A 继续，查看峰值是否与参数副本同时驻留重合。若降低预算后仍能缩短整步且显存合格，复盘时可以建议在手册补一句“先测零预算，再单独放开提前驻留”，在验证器增加“任一卡超限即失败”，在测试中固定“一张卡超限、其余卡正常”的反例。是否值得写回，取决于实测和已有规则。某一机器上最好的预算值留在该次报告里。

### 6.3 给 Codex 的图优化 Skill 可以这样写

下面是建议增加的操作说明。规划和实现归 Agent，实际执行和晋级归 Python。模拟提案不携带可执行命令。

```text
每轮先读 status、当前 best 的结果、慢卡时间线、图审计和历史失败。
列出距离目标还差多少毫秒。只选一项证据充分、能改变整步的开销。
定位到前向、反向或重计算阶段的具体图节点，查已有 Pass 后再写新规则。
写明若假设成立会改变哪个计数器、哪个时间区间，什么结果会推翻它。
用隔离工作区准备完整候选，调用一次 trial，再读新结果。
无命中先查站点和路径，显存超限先看峰值发生的卡与生命周期。
精度失败先定位首次偏差。禁止换负载、放宽阈值或修改验收器。
只从已通过的 best 继续。复测和对照计入预算，停止时审查所有失败。
向经验库提交触发条件、机制、可复用方法、适用范围、反例和证据。
```

建议让 Agent 为上面的 A 实验生成这样的计划。下列是**假设数据和路径**，真实运行时从当前 `status` 和证据目录生成。`actions` 只记录意图，实际配置需提前写入候选工作区，控制器不会看到字符串就自己打开开关。

```json
{
  "kind": "candidate",
  "parent": "000-0123abcd",
  "workspace": "/work/candidate-a",
  "source_paths": ["hyper_parallel", "graph_extension", "candidate.yaml", "launch.py"],
  "operator_scope": "communication",
  "actions": ["fsdp_allgather_prefetch=true", "max_in_flight_gb=0"],
  "observation": "示例中最慢 rank 的参数等待后有约 3 ms 独立计算，首次消费在计算之后",
  "mechanism": "保持发起时机，让独立计算尽量覆盖等待",
  "expected_effect": "sunk 增加，提前发起计数为零。若没有其他阻塞，整步可节省至多约 3 ms",
  "falsifier": "等待位置未变，或位置改变但目标等待和完整步时都没有缩短",
  "compatibility": "只试当前 FSDP 联合图，检查前反向、动态 EP 输入和逐卡显存",
  "evidence": ["/work/best/profile/state.json", "/work/best/graph-audit.json"],
  "knowledge": ["/work/hp/.agent/skills/mfu-riser/references/planner.md"]
}
```

### 6.4 怎么知道 Agent 真的变强了？

固定模型、初始图、硬件、候选权限和卡时预算，分别使用旧 Skill 和加入新经验的 Skill。挑选没有被写进经验的负载，多次独立运行。除了最终 MFU、吞吐、逐卡峰值，还统计**首个通过复测的收益用了多少卡时、无命中次数、同因失败重复次数和人工干预次数**。把同一次训练重复跑得更快，与 Agent 更早找到有效优化分开报告。

这个评估思路来自[论文第 5.8 节](https://arxiv.org/html/2612.05885v1#S5.SS8)。作者固定四个模型和验证任务，只换仓库版本，参数布局判断正确数从 2/4 提到 4/4，共享权重保存判断从 0/4 提到 4/4。它支持“更好的规则和检查能改善判断”，图优化的收益还需要自己的对照实验。

<a id="test"></a>
## 7. 离线复现，亲自检查五个关键行为

新增的 [`check_contract.py`](../examples/hyperinfrarsi/check_contract.py) 直接导入固定版本的 [`riser_contract.py`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/skills/mfu-riser/scripts/riser_contract.py) 和 [`rsi_learning.py`](https://github.com/mindspore-ai/hyper-parallel/blob/6c7d5462017fa1d025bc54aec34869229924100e/.agent/scripts/rsi_learning.py)，同时调用本仓库的模拟器和显存检查。实验目录与写回目标都在临时目录中。用可信的干净 HyperParallel 检出版本，在本仓库根目录运行即可。以下以 Python 3.12 为例。

```bash
git clone --filter=blob:none --no-checkout https://github.com/mindspore-ai/hyper-parallel.git ../hp-rsi-audit
git -C ../hp-rsi-audit checkout --detach 6c7d5462017fa1d025bc54aec34869229924100e
python examples/hyperinfrarsi/check_contract.py ../hp-rsi-audit
```

| 离线检查 | 实际结果 |
| --- | --- |
| [步时预算与晋级](../examples/hyperinfrarsi/check_contract.py#L72-L83) | 100 ms、30% 到 33% 还差 9.09 ms。保留、丢弃、复测稳定、复测不稳定四种判定都符合预期 |
| [显存反例](../examples/hyperinfrarsi/check_contract.py#L84-L98) | 合成的 20 步测量从 28% 对照提升到 30%，附加的失败显存字段没有阻止 `keep`。另调用本仓库检查，rank 1 从 10,000 增至 10,400 MiB，被 3% 上限拦住 |
| [五种无效输入](../examples/hyperinfrarsi/check_contract.py#L99-L112) | 缺少 `candidate_active`、计时开启 profiler、缺运行 rank、FLOPs 与 MFU 不符、使用旧令牌，都被拒绝 |
| [现有工具接入经验队列](../examples/hyperinfrarsi/check_contract.py#L113-L149) | 实际调用模拟器初始化及两轮 `agent-step`。初始化 2 次，超显存一轮 3 次，小预算一轮 11 次。16 条原始测量记录全部进入 `QUEUED`，包括超限项 |
| [写回、去重与防篡改](../examples/hyperinfrarsi/check_contract.py#L150-L196) | 另一组独立合成台账进入 `REVIEW_REQUIRED`。漏一条失败变为 `BLOCKED`，补齐后 `COMPLETE`，临时 Skill 增加规则。重复主张被识别成 `reuse`，篡改证据后再次被拦截 |

五项均通过。又运行了 `python -m unittest discover -s tests`，本仓库 76 项测试通过，包含 CPU 图改写用例。

**如何解读这次验证。** 第四项只演示模拟器原始记录入队，第五项用预先写好的审查意见测试写回机制。它们没有证明模型会自动归纳出正确的经验。合成测量还演示了两份运行 rank 记录配一份有效采样报告仍能通过通用检查，采样代表性需要项目自行把关。本次未运行要求 Linux 的完整控制器、未完成新版训练适配器，也没有 NPU 性能、精度或显存实测。

建议按这个顺序落地。先把全量实验和失败原因导出到复盘模块，再用新版原图跑通 A/A 和冻结验证器，最后才开放新 Pass 搜索。这样发现“更快但超显存”时，就能保住原始基线，把失败条件带入下一次提案。
