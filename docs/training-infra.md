# 让 Agent 优化训练框架，目标和 Skill 怎么写？

[返回总览](../README.md) · [开源 Skill 对照](#skills) · [MFU 目标怎么算](#metric) · [Codex 任务模板](#goal) · [看三轮离线实录](#example) · [当前实验工具](../graph_rsi/README.md)

给 Codex 一次八卡实验机会，它会选哪个方向？一个算子累计占了 30% 的计算时间，另一处只是每步白等 6 毫秒。假如前者完全被通信覆盖，后者却让所有卡都停下来等，**先消掉这 6 毫秒，更有机会缩短整步训练。**

这里有两件事值得分开优化。训练程序要在相同工作量下跑得更快。负责优化的 Agent 要在有限的推理和卡时预算内，尽早找到能通过复测的方案。本文以 HyperParallel 的 `graph_trainer` 为例，把论文里的做法转成具体的目标、分工和实验提案。

## 1. HyperInfraRSI 如何在 HyperParallel 上做实验？

想沿着源码看一次完整实验，可以读[目标、Skill、实验循环与经验回写](hyperinfrarsi.md)。其中还分析了[如何为 `graph_trainer` 增加静态图 Pass](hyperinfrarsi.md#graph)，并用离线实验验证了显存约束应该放在哪里。

**核心实现已公开。** 在 HyperParallel 官方仓库的 [`.agent/` 目录](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/AGENTS.md)里可以直接读到论文对应的 Skill、Python 控制器和经验库。以下链接固定到核对过的版本 `9e748be`。项目的[中文设计说明](https://github.com/mindspore-ai/hyper-parallel/issues/1519)介绍了各环节怎样协作。

| 想查什么 | 从哪份源码开始 |
| --- | --- |
| Agent 如何从性能采样生成下一轮提案 | [mfu-riser 操作说明](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/mfu-riser/SKILL.md#L56-L92)和[性能优化手册](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/perf-playbook/SKILL.md) |
| 怎样测试一处局部改动，保留或回退代码 | [autoresearch 操作说明](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/autoresearch/SKILL.md)和[Python 入口](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/autoresearch/scripts/autoresearch.py) |
| 完整训练如何执行和验收 | [训练 RSI 实验规则](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/perf-playbook/references/training-rsi.md)和 [mfu_riser.py 的 run_trial](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/mfu-riser/scripts/mfu_riser.py#L323) |
| 哪些经验已经留给下一轮 | [经验登记表 registry.json](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/learning/registry.json)记录适用条件、负责的 Skill 和对应文件 |

[运行说明](https://github.com/mindspore-ai/hyper-parallel/blob/9e748be74c4c2183b542bd7521ec5fa53252ad32/.agent/skills/mfu-riser/SKILL.md#L98-L144)明确区分了两项工作。Agent 负责读结果、提出下一项改动，Python 的 `trial` 每次执行一份提案。接入自己的集群时，需要把已有训练启动命令接到控制器。下文的真机数字来自论文，本次只核对了源码。

[HyperInfraRSI 论文图 1 与第 2 节](https://arxiv.org/html/2612.05885v1#S2)直接研究了 HyperParallel。它把一次改进分成三个决定。

| 谁来做 | 决定什么 | 交给下一步的证据 |
| --- | --- | --- |
| 规划 Agent 查经验手册 `perf-playbook` | 哪段时间可能省掉？什么结果会推翻这个猜测？ | 具体调用位置、适用条件、预测会缩短的区间 |
| 局部实验程序 `autoresearch` | 这项改动在真实输入形状上算得对、跑得快吗？ | 输出和梯度对照，以及局部耗时 |
| 训练实验程序 `mfu-riser` | 装回完整训练后，预期的实现真的执行了吗？ | 前反向执行证据、数值结果、关闭性能采集后测得的整步时间 |

### 一次成功之后，为什么要重新找瓶颈？

团队在 Qwen2.5-VL-3B 训练中发现，配置已经开启数据预取，取下一批数据却仍要等 **313 毫秒**。查入口代码才知道，这条训练路径绕开了预取器。

接回预取器后，诊断时的等待中位数降到 1 毫秒以内。关掉性能采集独立计时，**每个计算芯片每秒处理的有效监督词元从 875.91 增至 946.29，提高 8.04%**。下一份采样显示，生成位置索引又花了 140 毫秒。于是团队保留预取，把下一轮改成缓存位置索引模板。两次配对实验测到的额外吞吐提升分别为 9.23% 和 12.34%。[论文第 5.4 节](https://arxiv.org/html/2612.05885v1#S5.SS4)

这个例子里的“预取”是提前准备输入数据。本仓库的 `fsdp_allgather_prefetch` 是提前取回分片参数。遇到计算卡等待的现象，第一件事是把等待定位到数据、权重、梯度通信或主机下发中的某一处。

### 连续优化训练引擎，前一轮怎样成为下一轮的起点？

[论文图 10](https://arxiv.org/html/2612.05885v1#S5.SS3)给了一条可以逐步对照的记录。Qwen3.5-9B 文本模型固定 12K 上下文、全局批量 16、8 个计算芯片。各版本独立跑 30 步，关闭性能采集，比较第 9 至 30 步的平均时间。

| 每次保留前面的改动 | 一次完整参数更新 | 比上一版少用 |
| --- | ---: | ---: |
| 初版 | 54.620 秒 | — |
| 把模型中的 GDN 模块换成 Triton 实现 | 12.750 秒 | 41.870 秒 |
| 只重新计算部分中间结果 | 11.776 秒 | 0.974 秒 |
| 融合 RMSNorm 归一化计算 | 10.922 秒 | 0.854 秒 |
| 把 GDN 换成 Ascend C 实现 | 9.603 秒 | 1.319 秒 |

作者报告这组实验的模型算力利用率（MFU）从 **6.41% 提高到 36.44%**。其中大部分时间都省在第一次替换实现上。后面再改 GDN 时，局部前反向从 39.53 毫秒降至 16.45 毫秒，整步则从 10.922 秒降至 9.603 秒。**局部实验帮你选方向，整步验证告诉你值不值得留下。** 这些数据来自论文，不能据此推算本仓库八卡训练的改善幅度。

### RSI 具体改进了什么？

[论文第 4 节](https://arxiv.org/html/2612.05885v1#S4)把实验结论分成经验手册、可执行检查和回归测试。相似记录先查重，已有条目可以补充适用条件和反例，修改后跑测试、留版本。29 条经验中有 11 条被修订过，另有 2 条记录负面结果。

核对公开版本时，`registry.json` 的 `lessons` 下有 20 个条目，与论文报告的 29 条数量不同。因此可以直接研究经验如何保存，不能据此认定论文所用的全部经验都已发布。

作者还冻结了两版工具，用相同的四个模型各考两道题，检查参数布局和共享权重保存。正确判断从 **2/8 提高到 8/8**。这项[对照实验](https://arxiv.org/html/2612.05885v1#S5.SS8)测到的是工具判断能力的变化。上面的 MFU 数据测到的是训练程序的变化。两者分别提供证据。

<a id="skills"></a>

## 2. 还有哪些实际的 Skill 可以直接读？

除了 HyperParallel 自带的工作流，下面这些项目也公开了原始指令。它们有的负责完整实验，有的只解决一个环节。

| 项目与源码 | 最值得借鉴的细节 | 放到 HyperParallel 怎么用 |
| --- | --- | --- |
| PyTorch TorchTitan GraphTrainer 的 [fusion_finder](https://github.com/pytorch/torchtitan/blob/6ae0ee75ea305a6f66e1e48c11ecf47796e36c78/torchtitan/experiments/graph_trainer/.claude/skills/fusion_finder/SKILL.md) 和 [autokernel](https://github.com/pytorch/torchtitan/blob/6ae0ee75ea305a6f66e1e48c11ecf47796e36c78/torchtitan/experiments/graph_trainer/.claude/skills/autokernel/SKILL.md) | 将设备上的计算对应到 FX 图节点，提取反复出现的小算子组合。先确认提取前后结果一致，再交给开发者和独立复核者 | 为一个新 Pass 提供子图、真实形状、内存布局、出现次数和负例。模拟通信只能帮助看图，多卡收益另测 |
| Amazon [ATTUNE](https://github.com/amazon-science/attune/blob/main/skill/SKILL.md#L114-L137) | 综合最新采样、优化手册、历史成败和当前版本真正支持的选项。按预期增益和把握程度选一次试验 | 先写出“改哪里、为什么、预计省多少”。强依赖的两项可以一起试，报告组合收益。[作者在 Mixtral 上保留了原配方](https://arxiv.org/html/2610.17528v1)，因为增益没有超过正常波动 |
| [InfraRSI 的 Codex Skill](https://github.com/TokenRhythm/InfraRSI/blob/main/agent_skill/infrarsi-optimize/SKILL.md) | Python 锁定任务、计时、核验和记账。主 Agent 适配项目，独立子任务只看当前要回答的一个问题 | 让 Codex 判断某段改写是否安全，或者解释一次失败。数值统计、重复配置检查和计时留给 Python |
| NVIDIA Megatron Bridge 的 [总流程](https://github.com/NVIDIA/skills/blob/main/skills/nemo-mbridge-perf-moe-optimization-workflow/SKILL.md) 与 [图回放专项](https://github.com/NVIDIA/skills/blob/main/skills/nemo-mbridge-perf-cuda-graphs/SKILL.md) | 先固定测量条件，有主机下发空隙才试捕获，先小范围试，再核对真正回放和显存 | 把捕获范围作为一个候选。检查 ACLGraph 是否稳定回放，有没有反复录制。CUDA 参数不直接移植 |
| 昇腾 [msAgent 诊断技能](https://github.com/Ascend/msagent/blob/master/skills/README.md) 与 [FLA 昇腾优化说明](https://github.com/fla-org/flash-linear-attention/blob/main/.agents/skills/fla-ascend-performance/SKILL.md) | 先核对采样完整性，再区分慢卡、通信、下发和算子执行。确认实际命中了预期的实现 | 从算子汇总定位到具体执行记录。缺其他卡的轨迹时，保留“慢卡待查”的结论，避免把第 0 卡的现象推给全局 |

<a id="metric"></a>

## 3. 怎样设计一个不会误导 Agent 的目标？

**固定训练工作量，尽量缩短一次完整参数更新的时间，同时核对全局有效词元吞吐量。** 约束包括初始权重、输入与有效词元、批量、序列打包、精度、优化器、更新次数和硬件。更换工作量或资源要重新测基线。

为什么不能只给一个 MFU 目标？[HyperInfraRSI 图 2](https://arxiv.org/html/2612.05885v1#S2.F2)和[附录表 5](https://arxiv.org/html/2612.05885v1#A1.T5)里，Qwen3-30B-A3B 从 16K、批量 16 改到 32K、批量 32，MFU 从 28.02% 升到 36.10%，每个芯片每秒处理的有效词元却从 2,632 降到 2,239。长序列让每个词元需要的注意力计算增加了。这是两种工作负载，不能用这组数字证明代码提速。

在工作量和设备固定、计算口径可信时，MFU 很适合反推目标。以下为假设算例，计算方法来自[论文第 3.2 节](https://arxiv.org/html/2612.05885v1#S3.SS2)。

```text
当前平均步时 100 ms，当前 MFU 30%，希望达到 33%
目标平均步时 = 100 × 30% ÷ 33% ≈ 90.91 ms
还需要节省   = 100 − 90.91 ≈ 9.09 ms
```

如果所有未被覆盖的通信只有 4 毫秒，即使完全消除也还差 5.09 毫秒。下一轮要继续查算子、主机下发或数据准备。重叠的时间段只能算一次。需要扩大改动范围时，应先确认其他瓶颈确实存在。

<details>
<summary>怎样计算训练 MFU，哪些数字当前工具已经有了？</summary>

同一种设备、相同计算精度下，可按[论文第 2.3 节](https://arxiv.org/html/2612.05885v1#S2.SS3)计算。

`训练 MFU = 全局有效模型计算量 ÷ (设备数 × 单设备峰值算力 × 稳态总秒数) × 100%`

分子和计时取同一个稳态窗口。峰值和设备数要使用相同单位，如每个芯片的峰值搭配芯片数。

- 全局工作量要去除张量并行的重复统计。按实际序列分段计算注意力工作量，混合专家模型按激活的专家计算。为省显存而多跑的重计算不能额外计功。可对照 [TorchTitan 的 FLOPs 计算](https://github.com/pytorch/torchtitan/blob/main/torchtitan/models/common/flops.py)和[指标实现](https://github.com/pytorch/torchtitan/blob/main/torchtitan/observability/metrics.py)。
- [当前判分程序](../graph_rsi/experiment/judge.py)每步取最慢卡耗时，稳态步时取中位数。全局 `tokens_per_s` 以去除张量并行重复后的有效词元总数除以稳态总时间。它已经是全局值，不能再乘卡数。
- 本仓库尚未计算绝对 MFU。缺少经过核对的模型计算量或设备峰值时，直接报步时和有效吞吐。上面的公式使用平均步时，不能把程序的中位数直接代入。算子级利用率也不能代替训练 MFU。

</details>

<a id="goal"></a>

## 4. 给 Codex 的目标和 Skill 分别写什么？

**目标写这次要交付的结果，Skill 写每次都该遵守的实验方法，Python 负责判定。** 下面的 5% 和 6 个候选是任务示例。5% 表示希望达到的结果，搜索途中仍可保留幅度较小、通过验收的改动。

### 任务模板

```text
用 $graph-rsi 优化 HyperParallel graph_trainer 的静态图训练。
在本次已分配的八卡环境和既定训练配方上，最多评估 6 个候选。
目标是让两组复测中较小的整步降幅达到 5%，且稳态有效词元吞吐量提高。
若提前达标，独立复测最佳方案。未达标时报告已确认的最好结果和剩余差距。

保持模型、输入、有效词元、精度、优化器、并行布局和更新次数一致。
每张卡的已分配、预留显存峰值分别检查，增量都不能超过 3% 和 1024 MiB。
不得放宽验收条件。允许组合已有 Pass，也允许依据采样设计等价的新 Pass。
新 Pass 先在 CPU 上验证输出、梯度和不能改写的反例，再重建基线。
遇到无法确认的目标实现、缺卡、缺指标或证据冲突时，先排查再决定。
只给了 prof 就做诊断。没有真机条件时只做离线验证，标明哪些数值来自模拟。
```

其中 5% 目标和吞吐量复核由实验负责人或 Codex 另行检查。Python 现有验收器按步时判分。默认每次运行 30 步，前 8 步只排除在稳态测速之外，仍检查数值、显存和累计耗时。先测两次原图估计波动，初筛后做两组“原图、候选、候选、原图”的交错复测。两组步时降幅都要严格超过 2% 和观测到的基线波动，含预热的累计步时也要缩短。见[默认条件](../graph_rsi/experiment/contract.py)、[逐卡检查](../graph_rsi/experiment/judge.py)和[复测逻辑](../graph_rsi/legacy/campaign.py)。

### 建议写进 Skill 的决策方法

建议保留一份主 Skill，负责决定先查哪里、什么时候跑实验、何时停止。图改写和性能诊断按需读专项说明，实验数据从当前目录读取。可以把下面这段附在任务里，与[现有 Skill](../.agents/skills/graph-rsi/SKILL.md)一起使用。

```text
1. 先确认这份 prof 对应哪版代码。读剩余预算、目标差距、当前最佳和最近失败。
2. 列出最多三个不同解释。每个写清慢在哪张卡、哪段时间、对应哪段代码。
   缺证据就写未知，提出成本最低的区分方法。不要凭算子百分比估算整步收益。
3. 优先试能明显缩小差距、证据充分、验证成本低的改动。说明预计省多少时间、
   可能增加多少显存、什么结果会推翻它。两个改动必须配套时按组合验证。
4. 复用现有规则或按新 Pass 流程开发。只提交一份当前 context_id 对应的提案。
   让 Python 运行、计时、检验，核对每卡是否命中，区分初筛、复测和刷新最佳。
5. 对照预测和实测，说明下轮为什么改变方向。若没有新证据或可推翻的新假设，
   就停止。交付最佳版本、相同条件下的对照结果、失败原因和复现方法。
```

**如何在三个想法里选一个？** 假设还差 9 毫秒。图回放最多省 1 毫秒，算子重写可能省 8 毫秒但尚未确认热点归属，等待后移有 4 毫秒独立计算可以利用，且现成规则能测。可以先验证等待后移，同时让另一个只读任务确认算子归属。若在 100 毫秒的基线上初筛只省 1 毫秒，按默认规则不会进入复测，距目标仍差 9 毫秒。不要把预计收益当成实测值。

**按瓶颈选工具。** 可以先用一个 Codex 主会话。先读 [`context.json`](../graph_rsi/backends/simulation/context.py) 和最相关的代码。需要确认归因时再打开原始时间线。若需要第二个 Agent，给它一段子图、形状、读写关系和待核对的改动，让它独立找出会算错的输入。测量时同一组卡只跑一个候选，其他角色可以同时准备下一个反例或测试。

| 现场信号 | 首先要区分什么 | 给 Agent 的最小任务 |
| --- | --- | --- |
| 通信时间长 | 传输本身慢，还是某张卡到得晚？ | 对照各卡进入同一次通信的时间。到达不齐就查晚到卡的上游，过早等待才检查 `wait_tensor` 能否后移 |
| 许多小算子反复执行 | 多次读写中间结果，还是主机来不及下发？ | 前者把重复 FX 子图交给融合分析，后者检查主机空隙和图回放范围 |
| 方案更快但显存超限 | 哪张卡、哪个阶段、哪些张量同时存活？ | 先缩小预取或改写范围，再测速度是否保留。不要只看多卡平均显存 |
| 配置开了，速度没变 | 没有命中目标实现，还是局部收益被别的操作盖住？ | 先查[逐卡改图记录](../graph_rsi/legacy/campaign.py)和回放，再决定是否重采时间线 |

**慢卡还是通信慢？** 假设一次归约在第 0 卡上持续了 12 毫秒。若第 7 卡晚到 9 毫秒，各卡几乎同时结束，先查第 7 卡在归约前的工作。如果各卡同时到达，才优先调查传输量和能否与计算重叠。只有第 0 卡的汇总表时，让模型提出区分两种解释所需的最小采样，暂缓写通信 Pass。

当前[采样摘要](../graph_rsi/tools/profiler/profile.py)来自单卡，算子占比以计算核累计时间为分母，通信占比以阶段时间为分母。不能把两者相加，或把第 0 卡当成最慢卡。[外部 prof 不会随最佳版本自动更新](../graph_rsi/backends/simulation/protocol.py)。需要跨卡归因时，要补充各卡的时间线。

<a id="example"></a>

## 5. 一轮结果怎样改变下一份提案？

下面实际跑了本仓库的 `agent-init` 和三次 `agent-step`。**这是离线模拟。** [模拟器](../graph_rsi/backends/simulation/demo.py)预设了不同动作的收益和显存代价。这里检验的是提案、拒绝与复测能否串起来。

| 本次尝试 | 初筛步时 | 单卡最大显存增量 | 下一步的决定 |
| --- | ---: | ---: | --- |
| 初始化，测两次原图 | 101.000 ms | — | 模拟记录显示有 5 处可尝试后移等待的位置 |
| ① 后移通信等待 | 98.879 ms | 81.92 MiB | 预期至少省 3 ms，实际省了 2.121 ms。虽低于预测，两组仍过线，保留 |
| ② 继承①，开启 0.25 GiB 参数预取 | 93.829 ms | 1,536 MiB | 超限，跳过复测。当前最佳仍是① |
| ③ 继承①，改用 0.0625 GiB 参数预取 | 93.829 ms | 163.84 MiB | 两组复测均通过，相对原图步时缩短 7.10% |

**三次提案加上初始化，共执行了 27 次模拟任务。** 初始化测两次原图。①和③各跑 11 次，包括两次基线、一次初筛和八次交错复测。②超限，只跑了两次基线和一次初筛。评估 Agent 的成本时，只数提案会漏掉大部分试验开销。

第三次提案的关键在于 **`parent` 仍指向①，`reflection` 则使用了②留下的失败信息**。下面是当时提交的内容，运行时把 `context_id` 替换成最新值。

```json
{
  "context_id": "复制当前 context.json 的 context_id",
  "parent": "best",
  "evidence": "0.25 GiB 预取初筛为 93.829 毫秒，但逐卡峰值增加 1536 MiB，超过上限。当前 best 只保留等待后移。",
  "hypothesis": "以已通过的等待后移为起点，改用 0.0625 GiB 预取。预计降低峰值，争取整步低于 95 毫秒。若仍超限则拒绝。",
  "reflection": "被拒的是较大的预取预算。保留通信重叠这个方向，检查更小预算是否还能维持收益。",
  "changes": {
    "fsdp_allgather_prefetch": true,
    "max_in_flight_gb": 0.0625
  }
}
```

预取预算控制同时在途的数据量，和整张卡的峰值增量是两个量。模拟器里两种预算碰巧有相同步时，不能据此断定真机也会这样。[提案格式](../.agents/skills/graph-rsi/references/proposal.md)和[新 Pass 实验步骤](../.agents/skills/graph-rsi/references/pass-design.md)可直接查阅。

<details>
<summary>复现这三次选择，包括前两份提案</summary>

在 RSI 仓库根目录新建一场离线实验。下面的命令没有指定 HyperParallel 路径，只使用普通模拟器。输出目录已存在时请换一个空目录。

```bash
python -m graph_rsi agent-init --out runs/infra-example --max-rounds 3
```

依次使用下面两份 JSON 和正文中第③份 JSON。每次先打开 `runs/infra-example/context.json`，将其中的 `context_id` 值填入本轮提案，把文件保存为 `runs/infra-example/proposal.json`，再运行一次下方命令。每次执行都会生成新的上下文。

```bash
python -m graph_rsi agent-step --out runs/infra-example --proposal runs/infra-example/proposal.json
```

**先单独试等待后移（①）。**

```json
{
  "context_id": "复制当前 context.json 的 context_id",
  "parent": "baseline",
  "evidence": "模拟采样中，未覆盖的通信占阶段时间的 38%，sites 报告 5 处可尝试后移等待的位置。",
  "hypothesis": "将等待移到独立计算之后，目标是整步至少缩短 3 毫秒。先核实命中，再看两组复测。若未命中或复测不过，保留原图。",
  "changes": {
    "rules": [
      {
        "kind": "sink",
        "op": "_c10d_functional.wait_tensor.default",
        "span": 25
      }
    ]
  }
}
```

**保留上次改写，加入参数预取（②）。**

```json
{
  "context_id": "复制当前 context.json 的 context_id",
  "parent": "best",
  "evidence": "等待后移通过了两组复测，步时降到 98.879 毫秒。通信线索仍来自原模拟样本，尚未区分前向和反向。",
  "hypothesis": "保留等待后移，再开启 0.25 GiB 的参数预取，试探利用前向计算覆盖取权重的等待。预期整步再省 2 到 4 毫秒，重点检查每卡的峰值。",
  "reflection": "上次只省了 2.121 毫秒，低于预期 3 毫秒。这个结果支持保留改动，不能据此把所有通信时间算作可节省时间。",
  "changes": {
    "fsdp_allgather_prefetch": true,
    "max_in_flight_gb": 0.25
  }
}
```

最后按正文中的第③份提案运行。在 `context.json` 的 `history` 里核对三次的 `promoted` 依次为 `true、false、true`。第二次应有 `failure=memory` 和空的 `windows`。初始化占用 `round-0001`，最后的 `best_round` 为 `round-0004`。

</details>

## 6. 怎样判断新 Skill 更有效？

建议固定 Codex 模型与训练模型的版本、任务集、硬件、推理预算和卡时，对比原 Skill 与新 Skill。准备几组未参与编写的任务，覆盖通信等待、访存、下发和显存受限场景。每组交换先后顺序重复执行，单列没有达到目标的任务。

| 关心的问题 | 建议记录 |
| --- | --- |
| 同样预算，找到的训练程序更快吗？ | 复测通过的最佳整步降幅、全局有效吞吐、逐卡显存变化 |
| 更早找到有价值的方案吗？ | 首次达到预定目标所用的时间、累计卡时和模型调用成本。失败、采样和复测也计入 |
| 模型少做了哪些无效工作？ | 重复提案、改图未命中、数值失败、复测失败各有多少。记录哪些失败排除了原先无法区分的假设 |
| 换个模型还能用吗？ | 对未见过的模型或输入形状，比较旧版和新版 Skill 的达标率和误判数 |

一次获胜可以留下一个配置。**要让下一次搜索本身变好，还要保留适用条件、反例、实验编号和复核方法。** 例如“存在可移动的等待且中间有独立计算时才尝试后移”可以写进手册，“跨过依赖或原地修改就停止”适合写成[回归测试](../tests/test_passes.py#L157-L174)。遇到反例时修订原条目，重新跑测试，再给新任务使用。

### 当前系统优先补哪三处？

1. **给候选排优先级补证据。** 先把慢卡的时间区间对到 FX 节点，再估算每个候选最多能省几毫秒。证据不足时，保留“未知”。这是设计新 Pass 前最有用的一步。
2. **为接近的两个赢家加直接对照。** [目前的晋级逻辑](../graph_rsi/backends/simulation/context.py)按各自相对原图的复测成绩排名。两个方案很接近时，建议让它们同场交错复测，降低机器波动的影响。不能把不同轮相对原图的降幅相加。
3. **把预算和经验跨轮记清楚。** 当前 `--max-rounds` 限制候选数，[`--budget-s` 按轮计时](../graph_rsi/legacy/campaign.py)，[旧经验只带入最近的观察摘要](../graph_rsi/backends/simulation/context.py)。建议增加跨轮总卡时和模型用量统计，复核后再把高价值经验写进通用手册。
