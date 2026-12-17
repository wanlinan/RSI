# ForgeTrain 如何让智能体写出更快的训练引擎

[调研总览](../README.md) · [对照阅读 RedRSI-RL](redrsi-rl.md) · [源码快照](https://github.com/OpenBMB/ForgeTrain/tree/e3aa406ac565ae45832666ffcf90fcf75969f8bb) · [论文全文](https://arxiv.org/html/2609.13645v1)

如果把一个训练步从 346 毫秒缩短到 330 毫秒，怎样分辨它是把通信藏进了计算时间，还是漏掉了一次梯度同步？ForgeTrain 把这个问题拆成两个可以反复检查的任务。先让智能体写出能逐项对上参考答案的训练引擎，再让它拿着性能数据找出最值得改的地方。

**研发与范围**　[论文署名](https://arxiv.org/pdf/2609.13645#page=1)为面壁智能（ModelBest），代码由 OpenBMB 发布。本篇对应提交 `e3aa406`。开头的 330 毫秒是假设值。下文把论文中的实验、仓库里的实现和根据文件线索还原的流程分开标注。

**阅读路线**　[整体架构](#architecture) → [Skill 与角色权限](#skill) → [验收和跨轮反馈](#loop) → [引擎源码](#engine) → [梯度通信实例](#buckets) → [静态图实例](#graphs) → [实验数据](#evidence) → [如何判断 RSI](#takeaways)

<a id="architecture"></a>
## 一、整体架构里，谁负责研发，谁负责训练

先分清两种“运行”。**研发循环**每轮修改一次代码、跑实验、审查结果，可能持续很多轮。**训练循环**在一次实验里反复处理批次、计算梯度和更新权重。研发循环的产物是训练程序。训练程序里的一步只提供一份测量样本。

下图按[论文图 3 和第 3 节](https://arxiv.org/html/2609.13645v1#S3)整理。虚线代表把本轮结果交给下轮使用。图中每个方框表示一项职责，不能据此推算启动了几个进程。

```mermaid
flowchart TD
    A["参考训练脚本、模型、硬件和目标"] --> B["准备任务，运行可信实现"]
    B --> C["保存参考数值，确定里程碑，冻结验收脚本"]
    C --> D["开发 Agent 选择一个改法"]
    P["可查阅的历史优化知识"] --> D
    D --> E["运行候选训练引擎，采集质量和性能数据"]
    E --> F["Gate 执行检查"]
    E --> G["Review Agent 审查实现和测量过程"]
    F --> H{"当前里程碑的条件是否满足"}
    G --> H
    H -->|通过| I["保留改动，更新可用基线"]
    H -->|未通过| J["撤回改动，指出失败位置"]
    I -.->|还有目标| D
    J -.->|调整假设| D
    I -->|全部完成| K["导出面向这一任务的训练引擎"]
```

| 模块 | 收到什么 | 具体做什么 | 下一步拿到什么 |
| --- | --- | --- | --- |
| 任务准备 | 参考实现、样例输入和目标环境 | 跑一次可信训练，选择可核对的位置，为当前模型生成检查脚本 | 参考张量、通信约束、阶段目标 |
| Harness（实验控制程序） | 固定的环境、任务和验收脚本 | 驱动开发与测试循环，按里程碑决定下一步，维护可用基线 | 本轮任务、测量结果、是否允许推进 |
| Develop Agent | 基线、当前目标、性能数据和先前反馈 | 读源码、提出假设、改候选实现并触发实验 | 候选代码和可复核的实验数据 |
| Gate（验收程序） | 候选输出、参考值和阶段要求 | 比较数值、训练质量和吞吐，返回差异或收益 | 可重复执行的判定结果 |
| Review Agent | 候选改动和评估过程 | 检查是否少算、绕到参考实现代算、改变负载或伪造指标 | 审查意见，供本轮判定和下轮修复使用 |
| ForgeEngine | 已通过相应检查的实现 | 执行前向、反向、通信、更新与保存 | 供后续迭代和部署的训练引擎 |

### 代码公开到了哪一层

| 证据 | 能回答的问题 | 尚不能确认的部分 |
| --- | --- | --- |
| [仓库入口说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/.github/copilot-instructions.md#L6-L48)和[同步脚本](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/scripts/sync_skills.py#L24-L103) | 什么意图会触发 Skill，主文件放在哪，如何同步 | Skill 正文、完整的角色提示词、模型调用参数 |
| [项目发布说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README.md#L111-L128)和[研发循环描述](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README.md#L200-L208) | 循环入口名、阶段、两套输出引擎 | `harness/` 仍标为待发布，无法逐行检查编排和权限实现 |
| [0.5B 引擎](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/README_zh.md)和[8B 引擎](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_8b/README_zh.md) | 哪些优化真的写进了程序，数据怎样流动，怎样测试 | 所有失败版本、每轮完整对话与原始计时 |

因此，跑通仓库的训练示例可以验证导出引擎的行为。若要复现“让智能体从头研发出这套引擎”，还需要上表中缺少的研发循环材料。

<a id="skill"></a>
## 二、Skill 怎么组织，两个 Agent 怎么区分

### 2.1 启动任务时用到的 Skill

[项目引导文件](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/.github/copilot-instructions.md#L10-L28)要求在用户表达“新建任务”“启动训练”等意图时加载 `new-looptask`。这个 Skill 负责分轮收集信息、解释配置、探测环境和给出完整启动命令。配置按用途分成七个维度。

| 文件 | 需要明确的问题 |
| --- | --- |
| `ref.toml` | 用哪个参考实现判断计算是否正确？ |
| `data.toml` | 使用哪批数据，怎样保证比较双方输入一致？ |
| `remote.toml` | 在哪里运行，机器和设备是否可用？ |
| `agent.toml` | 怎样配置执行任务的智能体？ |
| `eval.toml` | 用哪些检查和测量方式验收？ |
| `model.toml` | 目标模型是什么？ |
| `optim.toml` | 本次采用哪些优化设置？ |

问题按配置名归纳。引导文件描述的七份配置属于工程入口，论文第 3.1 节用一个场景 TOML 和参考脚本概括输入，两者的抽象层次不同。具体字段和默认值需要完整模板才能确认。

[`sync_skills.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/scripts/sync_skills.py#L39-L116) 枚举 `.rules/skills/<名称>/` 下的文件，复制到 `.cursor/skills/` 和 `.claude/skills/`。对 `SKILL.md`，它在开头的 YAML 元数据之后插入生成标记。其他附件按原始字节复制。这样可以维护一份源文档，同时供两个客户端发现。

**同步脚本只负责分发内容。** 它没有读取训练日志、评价一次实验或学习新规则的逻辑。这个快照不包含 `.rules/skills/new-looptask/SKILL.md` 正文，也没有证据说明每个角色各自用一份 Skill。

<details>
<summary>展开查看按公开职责编写的 Skill 示意</summary>

以下仅用于说明怎样组织指令。文件名来自仓库，正文为教学示例，未公开的参数和启动命令均省略。

```markdown
---
name: new-looptask
description: 当用户要创建或启动一项训练引擎研发任务时使用
---

## 准备任务
核对参考训练脚本、模型、数据、执行环境和目标。
从模板准备本次配置，检查参考训练是否能正常完成。

## 交给实验程序
明确当前里程碑和验收入口，再启动研发循环。
报告当前阶段、可用基线、失败位置和下一次尝试的依据。
```

</details>

### 2.2 哪些东西彼此隔离

在每轮研发中，论文明确区分开发者、审查者和控制程序。**开发和审查是两个 Agent 角色，Harness 负责调度、保存状态和执行判定。** 同一基础模型可以承担多种角色。角色名称本身无法证明它们使用了不同的模型或独立进程。

| 边界 | 公开证据 |
| --- | --- |
| 角色和任务 | 开发者改候选实现，审查者核对实现与评测过程。启动说明另提到算子阶段可以分派子任务 |
| 写入权限 | [论文第 3.2 节](https://arxiv.org/html/2609.13645v1#S3.SS2)规定开发者只能编辑候选实现。验收条件、负载形状和参考材料由控制程序保管 |
| 会话和工具 | 未公开如何创建独立会话、裁剪历史对话、挂载目录或限制审查者写入 |
| 知识与流程 | Skill 描述做事方法，单轮提示词给出当前任务。哪些日志被自动拼入提示词，公开源码无法确认 |

例如，审查者可以看到代码差异和原始计时，独立检查新实现是否少算了一个小批次。要保证它不能直接替开发者修改实现，还需只读权限等运行时措施。把“不要改代码”写进角色指令只能表达要求。

<a id="loop"></a>
## 三、从第一份参考答案到下一轮优化任务

### 3.1 准备阶段怎样得到参考答案

按[论文第 3.1 节](https://arxiv.org/html/2609.13645v1#S3.SS1)，准备任务的智能体先运行可信实现，在训练经过的关键位置记录可自动比较的结果。以一个参数更新为例，只核对最终损失值会漏掉很多错误。把检查位置前移，开发者就知道应从哪里查起。

| 检查位置 | 对照内容 | 出现差异时先查什么 |
| --- | --- | --- |
| 前向计算 | 相同输入、种子下的中间激活 | 输入切分、算子实现和精度转换 |
| 反向计算 | 参数梯度以及规约前后的结果 | 梯度累加、分片边界和通信顺序 |
| 参数更新 | 主权重、优化器状态、损失缩放过程 | 学习率、溢出处理、更新顺序 |
| 异常与恢复 | 溢出后的缩放回退、保存并恢复后的第一步 | 哪些状态没有写入或没有按相同方式读回 |

右栏是按检查位置给出的排查建议。论文明确提出还要检查事件顺序，例如一次规约必须在相应的参数更新之前完成。单独比较两个张量的最终数值无法证明顺序正确。

### 3.2 里程碑和验收程序各管什么

**里程碑决定现在要完成哪件事，验收程序决定怎样证明它已经完成。** 例如 8B 模型要把大张量切到多张卡上计算，就要检查张量切分与跨卡合并。小模型只做数据并行时，检查重点会落在梯度合并。

[论文表 1 和第 3.3 节](https://arxiv.org/html/2609.13645v1#S3.SS3)按正确性要求划分阶段。准备完成后先要求严格复现。相同输入下，指定位置的最大绝对误差必须为零。到了追求性能的阶段，融合算子和调整规约顺序可能改变浮点舍入，系统改用更长训练的损失轨迹、梯度范数和同配方下游评估检查质量。切换条件由事先确定的阶段规则控制。

另一个容易混淆的地方是[仓库 README 的两个工程阶段](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README.md#L202-L208)。阶段一从 M1 到 M6 做端到端对齐和优化，阶段二分派各个算子的优化任务。README 举例的工程设置包含八卡多步训练、长训损失相对差小于 1%、标准 MFU 至少 36%、单算子尝试 30 轮及合入后长训复查。这些设置不能套到下文所有论文实验。

### 3.3 失败会留下什么

一次失败至少要分清“算错了”和“算对了但没变快”。前者需要定位第一个发生偏差的检查位置，后者需要重新分析耗时。通过的代码成为后续开发的起点，失败候选整体回退，失败信息仍可指导后续试验。[论文第 3.2 节](https://arxiv.org/html/2609.13645v1#S3.SS2)

在工程上还能看到三种记录的线索。[`.gitignore`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/.gitignore#L59-L70)把它们列为逐轮生成的本地材料，并提到 `prompt/develop_prompt/torch/stage1.md`。以下用途按文件名和源码引用整理。

| 本地材料 | 能从公开代码核实的用途 |
| --- | --- |
| `harness/workload/notes/perf_log.md` | [通信实现](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L8-L21)引用首轮分段测量，[后续实现](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L936-L957)再次引用复制开销的记录 |
| `harness/workload/notes/recommendation.md` | [性能采样模块](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/profiling.py#L1-L27)和[分桶测试](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_bucketed_grad_reducer.py#L1-L36)都写明遵循了建议文件里的任务要求 |
| `harness/workload/notes/review.md` | 仓库列出文件路径，论文描述了审查职责。原文、生成模板、下一轮读取顺序未公开 |

[论文第 3.4 节](https://arxiv.org/html/2609.13645v1#S3.SS4)还描述了供开发者查阅的长期优化知识，例如哪些改动要成组尝试，哪些中间代价值得承受。**允许继续研究一个暂时变慢的方向，与把变慢的版本设为正式基线是两件事。** 已公开资料没有交代这份知识库的存储格式、更新算法，或它与上面三份笔记之间的精确映射。

<a id="engine"></a>
## 四、导出引擎的各个模块怎样配合

下面沿着 0.5B 引擎的一次参数更新读源码。一次更新可能把一批数据拆成多个小批次。主循环要等该累加的梯度都准备好，才能更新一次权重。

```mermaid
flowchart TD
    A["命令行、模型配置、恢复状态"] --> B["确定训练步号和本卡小批次数"]
    B --> C["准备输入、标签和损失掩码"]
    C --> D["前向计算并保存反向所需数据"]
    D --> E["交叉熵和反向传播"]
    E --> F["累加梯度，符合条件时提前发起分桶通信"]
    F --> G{"还有小批次吗"}
    G -->|有| C
    G -->|没有| H["等待所需通信完成，计算全局梯度范数"]
    H --> I["裁剪、Adam 更新、同步权重"]
    I --> J["记录本步结果，按需保存检查点"]
```

### 4.1 从读配置到写检查点

| 模块和源码入口 | 用一句话说明实现 | 为什么影响实验可信度 |
| --- | --- | --- |
| [`engine_config.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/engine_config.py) · [`__main__._run_common`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/__main__.py#L449-L505) | 汇总开关，解析进程、设备、恢复位置和本地小批次数，构造数据迭代器后调用 `run_training_loop` | 模型相同也可能因全局批量、累积步数或输入来源不同而做了不同工作 |
| [`data.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/data.py) · [`hf_dataloader.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/hf_dataloader.py) | 数据路径按运行模式选择，支持预取。训练入口也有合成输入路径 | 合成输入能帮助定位计算开销，无法衡量完整的数据读取成本 |
| [`parameters.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/parameters.py) · [参数初始化与恢复](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L84-L134) | 准备参数及其布局，在初始化、加载和恢复路径间选择 | 参数顺序和缓冲区切分必须一致，才能把合并后的梯度交回正确的权重 |
| [`forward.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/forward.py) · [`backward.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/backward.py) | 前向保留反向所需的信息，反向按预定顺序逐层计算梯度，可将结果交给梯度接收函数 | 接收函数知道哪个参数刚完成计算，才能决定一桶梯度是否已经就绪 |
| [`kernels.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/kernels.py) · [`triton_kernels.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/triton_kernels.py) | 提供计算原语和融合实现。主循环可在融合的交叉熵路径与常规路径之间选择 | 融合会改变临时张量和舍入顺序，需比较损失及反向梯度 |
| [`nccl.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L1-L32) · [通信分支](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L763-L885) | 在多卡间合并梯度，计算范数并按选定路径准备优化器输入 | 必须保证每卡以相容顺序发起通信，并在消费者读取之前等到结果 |
| [`optimizer.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/optimizer.py) · [更新与计时](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L886-L959) | 用高精度主权重做 Adam 更新，维护一阶和二阶矩并同步训练权重 | 即使本步损失一样，错误的历史状态也可能在后续步骤放大 |
| [保存入口](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L367-L399) · [恢复测试](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_checkpoint_round_trip.py) | 按配置保存检查点，并测试保存与读回的往返过程 | 只验证连续运行，容易漏掉恢复后第一步才出现的偏差 |

### 4.2 怎样让多个算子版本在同一引擎里比较

以全连接层的第一次矩阵乘法为例。[注册文件](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/ops/gemm_fc1/register.toml)列出了 `OP_GEMM_FC1`、默认版本 `v1` 和可选版本 `baseline`、`v1`。[`op_dispatcher.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/op_dispatcher.py#L55-L156)初始化时扫描各算子的 `register.toml`，读出环境变量名和可选版本，解析并缓存本次运行的选择。

这样就能在相同的训练入口下只切换一个算子。若单独计时更快，接下来仍要看整步训练。新实现可能省下计算时间，却引入格式转换、额外显存占用或新的同步点。注册文件只能说明可选实现，不能证明某次测试实际选了哪一个。

### 4.3 从 0.5B 换到 8B，通信有什么变化

[8B 版 `init_process_groups`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_8b/src/training_engine_tensor/nccl.py#L36-L68)展示了一个具体差异。在八卡、张量并行度为 2、数据并行度为 4 的设置下，编号相邻的两张卡为一组，共同算同一个模型副本。不同副本中负责同一分片的卡另组成数据并行组。

| 分组 | 进程编号 | 需要核对的内容 |
| --- | --- | --- |
| 张量并行 TP | `0,1`　`2,3`　`4,5`　`6,7` | 同一次计算切开的部分能否正确组合 |
| 数据并行 DP | `0,2,4,6`　`1,3,5,7` | 各副本相同位置的梯度能否正确合并 |

例如进程 0 和进程 1 共同完成一个副本的计算，进程 0 要与 2、4、6 合并对应分片的梯度。只检查“通信次数没变”无法发现用错通信组的问题。

<a id="buckets"></a>
## 五、案例一，一条性能记录怎样变成通信代码和单测

这是一次能沿源码注释追踪的改动。下面按作者在文件里标注的轮次串联，保留 `M2-P0.5` 等原编号。原始笔记没有公开，无法据此复原 Agent 的逐字对话。

### 5.1 M2-P0.5 先量出能省掉的等待

[`profiling.py` 的设计说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/profiling.py#L1-L32)提到，在作者所用的十六卡配置中，单次测试的算力利用率可能波动约 0.5 到 1 个百分点。要找一个小改动，就需要先知道训练步里的时间去了哪里。

`StepProfiler` 在指定范围内记录设备事件。[主循环](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L945-L958)先完成步末的设备同步，随后调用 `flush` 读取事件时间，避免每打一个标记就强制等待。最后[第 0 个进程写出结果](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L1052-L1059)，[JSON 报告](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/profiling.py#L486-L536)包含逐步数据和分段统计，启用主机计时后还有主机侧汇总。[汇总函数](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/profiling.py#L592-L607)还允许审查者选取一段记录，排除预热步后重新计算均值、中位数、P90 和标准差。

[`nccl.py` 中引用的测量](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L504-L518)指出，旧路径要等所有层的反向计算结束，再对一个大缓冲区发起梯度通信。在约 346 ms 的一步里，有约 18 ms 通信没有与其他工作重叠。即使把这部分全部藏进计算时间，按原步时计算也只对应约 **5.2%** 的降幅。这个数字是根据该项开销估算的上限。

### 5.2 M2-P1.6 到 M2-P2 把建议落实到执行顺序

`recommendation.md` 被引用的建议是把梯度切成多个桶。每个桶包含若干参数，等这个桶的最后一份梯度就绪即可开始跨卡合并。下面是时序示意，方块长度不代表实测比例。

```text
旧路径
计算流    [第 3 层反向][第 2 层反向][第 1 层反向]                [更新]
通信流                                          [整批梯度通信]

分桶路径
计算流    [第 3 层反向][第 2 层反向][第 1 层反向]      [等齐][更新]
通信流                [桶 1 通信]  [桶 2 通信]  [桶 3 通信]
```

| 步骤 | 代码做了什么 | 解决的问题 |
| --- | --- | --- |
| [划分梯度桶](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L584-L653) | 按参数布局累加到目标大小，尽量不拆单个参数。补齐到可按并行度整除的长度 | 各卡能够按相同的布局分片，尾部补零不污染统计 |
| [开始新的一步](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L823-L848) | 恢复桶中仍待写入的参数数量，清理上一步完成状态 | 避免把前一步的状态带到下一步 |
| [登记梯度](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L936-L1001) | `write_grad` 接收参数名和梯度，桶就绪时处理暂存的梯度，多小批次时等待最后一次累加 | 防止把尚未累加完成的结果发出去 |
| [发起通信](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L1093-L1138) | 通信流等待梯度写完的事件，执行 `reduce_scatter_tensor`，将各卡同一位置的梯度合并并分片，记录完成事件 | 计算流可以继续做无依赖的反向计算 |
| [消费结果](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L1139-L1155) | `wait_all` 在使用结果的流中等到各桶就绪，再进入范数、裁剪和更新路径 | 保证优化器不会读到写了一半的数据 |

[CPU 单元测试](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_bucketed_grad_reducer.py#L1-L41)明确指向建议文件的 M2-P2 测试要求。它核对参数无遗漏、无重复、分桶对齐、错误写入被拒绝，以及桶满时只派发一次。单卡替代路径能验证状态变化，跨卡顺序和通信重叠收益仍要在真实多卡环境复查。

### 5.3 M2-P15 继续解决新实现带来的开销

第一版分桶解决了通信启动太晚的问题，随后还要检查每来一个参数就触发一次复制的代价。[`write_grad` 的轮次说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L936-L957)描述了后续做法，先保留张量引用，到桶满时集中处理。多个小批次时，第一批覆盖旧值，中间批次做加法，最后一次累加后才触发规约。

还有一个容易遗漏的约束。[独立累加流的实现](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L1002-L1033)要先等默认流写完梯度，并用 `record_stream` 告知分配器这些张量还在使用。否则即使通信顺序正确，内存也可能提前被复用。

这一轮又一轮的改动留下了三种可以复用的成果。测量指出瓶颈，建议给出修改位置和必须守住的条件，单测把这些条件变成以后每一版都可以重跑的检查。公开注释没有给出以上每个版本各自的净收益。

<a id="graphs"></a>
## 六、案例二，为什么会出现五种 CUDA Graph 文件

CUDA Graph 把一串预定的设备操作录制下来，后续用一次回放减少主机反复下发任务的开销。录制范围越大，越要处理会变的输入、通信依赖和缓冲区复用。以下是不同的实现路径，文件存在并不代表默认全部启用。

| 源文件 | 录制范围 | 源码揭示的取舍 |
| --- | --- | --- |
| [`forward_graph.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/forward_graph.py#L1-L25) | 只录前向 | 能减少前向短算子的提交开销，反向和通信仍单独执行 |
| [`step_graph.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/step_graph.py#L1-L30) | 前向、交叉熵、反向合成计算图 A | 通信与优化器保留在外面，先避开主机读标量和动态参数问题 |
| [`step_graph_optimizer.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/step_graph_optimizer.py#L1-L51) | 用第二张图 B 录制裁剪与 Adam 更新 | A 和 B 之间的通信单独执行，学习率等每步会变化的值由设备张量提供 |
| [`step_graph_full.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/step_graph_full.py#L1-L39) | 尝试整步录进同一张图 | 依赖固定地址和通信预热。后续模块记录了作者在特定软件组合中首次回放失败的情况 |
| [`step_graph_nccl_opt.py`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/step_graph_nccl_opt.py#L1-L32) | 图 A 之后另录通信与优化器组成的图 C | 把通信和前反向计算分开录制，依靠同一流的先后顺序保证梯度先就绪 |

### 三个常见误判

1. **图回放成功就说明学习率正确吗？** 录制时传入的 Python 数值可能被固定。图 B 将学习率和偏置修正等数值放到地址稳定的设备张量里，每步回放前再刷新。[优化器对照测试](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_fused_adam_sync_tensor_gate.py#L164-L233)给两条路径喂相同的梯度序列，改变学习率和裁剪系数，跑完 [100 步](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_fused_adam_sync_tensor_gate.py#L71-L78)后逐项比较主权重、一阶矩、二阶矩和低精度权重。
2. **两个小批次都跑过，梯度就一定累加了吗？** 第二次回放会复用上一次的输出地址。[训练循环](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L226-L261)的一条路径在两次回放之间把梯度累加到 FP32 字典，另一条路径通过[设备端写入函数](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L849-L935)直接累加到桶里，最后一个小批次后再发起通信。后者的派发时机与上一节的逐桶重叠路径不同。这两条路径还会检查是否启用了多词元预测。
3. **报告里反向耗时接近零，反向计算就被消除了吗？** [图回放分支](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L606-L648)把前向、交叉熵和反向一起执行，分段计时可能把整段记在前向名下。应先对齐采样边界，再比较整步耗时和等量输入下的数值。

对于静态图优化，三项检查可以直接迁移到实验设计。让学习率随步数变化，至少试一次多小批次累加，最后对齐采样边界。它们分别检查动态值、张量生存期和计时口径。

<a id="evidence"></a>
## 七、论文中的实验到底说明了什么

### 7.1 注意力反向算子为什么先变慢再变快

[论文附录 D，图 8](https://arxiv.org/html/2609.13645v1#A4)记录了团队在 H100 SXM 上优化 FP16 注意力反向计算的过程。这个算子负责把误差传回模型。下表用毫秒表示完成一次计算的时间，越小越好。

| 改了什么 | 时间 | 下一轮从中学到了什么 |
| --- | ---: | --- |
| 初始实现，多个线程累加到同一处 | 5.19 ms | 需要减少相互等待 |
| 让不同线程分工，准备两套缓冲区交替使用 | 6.3–6.9 ms | 分工更细却更慢，累加梯度仍在拖慢整体 |
| 调整梯度的存储布局和数据读取方式 | 2.22 ms | 共享内存的存储体冲突计数从约 7,300 万次降至 820 万次 |
| 一次搬更多数据 | 2.03 ms | 数据搬运开销下降 |
| 跳过不需要的遮罩计算 | 1.97 ms | 继续检查算子之间的等待 |
| 去掉一处多余的同步操作 | 1.90 ms | 前后两段计算重新有机会同时进行 |

如果只看第二行的成绩，会觉得并行化没有用。更有价值的发现是，**计算分工变了，数据仍按以前的方式存放**。硬件记录给出了下一轮值得检查的具体位置。表中一些步骤包含多项改动，不能据此分摊每项改动的独立贡献。

### 7.2 在整套引擎中复查，哪些优化被保留了

下表摘自[附录 A 表 8](https://arxiv.org/html/2609.13645v1#A1.T8)，是另一组实验。任务为 MiniCPM4-0.5B，16 张 H100 各处理一份数据。MFU 表示模型有效计算量占硬件理论峰值的比例，同一测试口径下越高越好。编号沿用原表，省略了部分尝试。

| 尝试 | 做法 | MFU | 读表时要注意 |
| --- | --- | ---: | --- |
| 1 | 阶段 C 的起点 | 30.45% | 已有能训练的版本 |
| 24 | 每攒约 200 MB 梯度就一起通信 | 41.22% | 此前还做了多项优化，涨幅不能全归给分组大小 |
| 25 | 在原来的内存位置直接写回旋转位置编码的反向结果 | 41.34% | 原表标明拒绝，未说明具体原因 |
| 26 | 只把前向计算录制为可重放的 CUDA Graph | 40.99% | 仅录制一部分并未超过第 24 次 |
| 27 | 扩大到训练步的主要计算阶段 | 41.37% | 录制范围会影响收益 |
| 29 | 把通信分组改成约 400 MB，成为单桶 | 41.66% | 后续集成优化算子时的比较起点 |
| 30 | 让相邻训练步重叠执行 | 41.66% | 没有进一步提高，原表标明拒绝 |

最后，[把选出的矩阵乘法和注意力算子装回引擎](https://arxiv.org/html/2609.13645v1#S4.SS2.SSS2)，MFU 从 **41.66% 提到 44.13%**，增加 2.47 个百分点。[训练质量对照](https://arxiv.org/html/2609.13645v1#S4.SS3)另有自己的设置，读者不应把 44.13% 当作所有测试共同的成绩。

第 29 次还解释了一个看似矛盾的现象。前面花力气实现多桶，最后这一配置却选了单桶。分桶机制让系统能按训练负载调整通信粒度，最佳粒度取决于当时其余计算和通信安排。论文没有把这一行的收益单独归因给某个因素。这里沿用论文表 8 的尝试编号，与之前代码中的 M2-P 编号没有已公开的一一对应关系。

论文的[图 4](https://arxiv.org/html/2609.13645v1#S4.SS3)把 16 张 H100 上的框架阶段与 Megatron-LM 的 40.3% 放在一起比较。30.45% 是该段优化轨迹的起点。44.13% 是后续加入优化算子的结果。三者的参照含义不同，也不能把单个注意力算子的耗时降幅当作整套训练的降幅。

<a id="takeaways"></a>
## 八、用三个问题判断它实现了哪一层 RSI

| 问题 | 可以确认的结论 | 想得到更强证据还需要什么 |
| --- | --- | --- |
| 智能体改了什么？ | 改了训练实现、算子变体、通信顺序和相关测试 | 每轮补丁、对应原始计时和审查结果，可以复核每个改动的贡献 |
| 下一轮怎样继承？ | 通过验收的基线可继续开发，性能记录和建议被后续代码及测试引用 | 公开实际单轮提示词、引用记录、知识库更新过程和状态恢复逻辑 |
| 改进者本身变强了吗？ | 引擎变快有直接数据。Skill 同步、知识查阅和角色分工均有线索 | 用相同模型、预算、验收器，在留出任务上对照固定工作方法与更新后的方法 |

**对 Graph RSI 最有价值的做法**是把一次错误变成一条以后能反复验证的约束。例如一次回放覆盖了梯度，就把“双小批次、变化学习率、跨步检查优化器状态”加入回归测试。即使下一轮换了开发者，仍能发现同类问题。若还要证明方法本身有进步，可以按[对照实验设计](experiment.md)比较达到同一质量目标的总卡时和失败次数。

[下一篇 · RedRSI-RL 如何让实验结果改变工作流](redrsi-rl.md) · [返回调研总览](../README.md)
