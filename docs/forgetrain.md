# ForgeTrain 怎样让 Agent 一轮轮给训练提速？

[返回总览](../README.md) · [对照阅读 RedRSI-RL](redrsi-rl.md) · [看提示词示例](#prompts) · [直接看 HyperParallel 的例子](#hyperparallel)

多张卡一起训练，每一步要花 **346 毫秒**。其中有 **18 毫秒**，梯度已经算完了，卡还在等数据传完。假如你是负责改代码的智能体（Agent），下一轮改什么？

面壁智能（ModelBest）的 [ForgeTrain](https://arxiv.org/pdf/2609.13645v1#page=1) 要让 Agent 为特定模型和硬件写出一套又准又快的训练程序。它实现递归自我改进（RSI）的关键在于，**下一轮只继承通过验收的代码，同时也继承失败实验留下的线索。** 比如这次改慢了，代码可以退回去，刚发现的瓶颈仍值得追查。

<a id="architecture"></a>

## 1. 谁在循环，谁有权说“通过”？

先看中图 (b)。开发 Agent 改代码，验收程序（Gate）实测，审查 Agent 再核对实现。**绿线**把通过验收的代码交给下一轮，**红色虚线**让代码回退，开发 Agent 带着失败原因重新选方向。

![ForgeTrain 图 3。左图把参考程序和场景交给实验程序，中图展示开发、验收和审查循环，右图展示先对齐再超越的两个目标。](figures/forgetrain-loop.png)

*Qingfeng He 等，[ForgeTrain 论文第 5 页图 3](https://arxiv.org/pdf/2609.13645v1#page=5)。*

左图 (a) 说明谁来准备这场实验。实验程序（Harness）先跑一遍可信的训练程序，保存中间数值、训练负载和计时条件，再把任务拆成可验证的小目标。

根据[论文第 3.2 节](https://arxiv.org/html/2609.13645v1#S3.SS2)，一轮研发有**两个 Agent 角色和一套实验程序**。以开头那 18 毫秒为例，三者要回答的问题各不相同。

| 谁 | 它要回答什么 | 它会做什么 |
| --- | --- | --- |
| 开发 Agent | 为什么卡在等？ | 查性能记录，尝试让梯度边算边传，只改候选实现 |
| 审查 Agent | 快了，会不会是少算了？ | 检查改动、训练量和计时范围，排查跳过计算、调用参考程序冒充新实现等问题 |
| Harness 和它控制的验收程序 Gate | 在同一任务上真的达标了吗？ | 保管参考值和判定规则，跑实验，返回差异、速度和拒绝原因 |

**谁能修改什么，取决于权限。** 开发者不能改参考答案、负载和验收条件。角色可以由同一种模型承担。论文并未据此说明每个角色都用独立模型、独立进程或单独的 Skill。

**右图 (c) 为什么要分两个阶段？** 复现参考程序时，要求关键结果逐位一致。系统逐项核对激活值、梯度和优化器状态，找到第一处不一致。开始追求速度后，融合计算可能改变浮点运算顺序，这时用训练质量和吞吐量一起判断。具体检查见[论文第 3.3 节](https://arxiv.org/html/2609.13645v1#S3.SS3)。

[论文第 4.4 节](https://arxiv.org/pdf/2609.13645v1#page=11)做了一个反常识的对照。用两张 H100 跑 MiniCPM4 0.5B 时，撤掉明确的质量判据，Agent 反而担心改变计算顺序会引入误差，放弃了几项关键优化。33 轮后，模型算力利用率（MFU）仍在 37% 左右，完整流程达到 46.1%。**说明白哪些差异可以接受，能让 Agent 敢试更多方案。**

## 2. 循环写在哪里？Skill 又做了什么？

在仓库里搜 `loop` 会碰到两个容易混淆的入口。

- [`train_loop.py` 的 `run_training_loop`](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/train_loop.py#L400-L420) 在训练模型。重复一次，模型参数更新一次。它也是用来测性能的对象。
- [启动说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/.github/copilot-instructions.md#L10-L48)里的 `harness/agent-loop.sh` 在组织研发。它带着当前阶段的提示词反复调用编程 Agent，直到当前阶段给出 `STAGE_STATUS: finished`。先让整套引擎对齐并提速，再把热点算子分给子任务，最后装回整套引擎复测。

启动时的 `new-looptask` Skill 像一份开实验前的操作手册。它指导 Agent 问清用什么模型和数据、在哪台机器上跑、拿什么作对照、如何验收等，再把答案写入七类 TOML 配置，探测环境并启动任务。[同步脚本](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/scripts/sync_skills.py#L24-L48)把同一份手册分发给 Cursor 和 Claude Code。

那实验结果会改写这份手册吗？**论文能确认的是实验反馈会改变下一轮开发 Agent 看到的信息。** [仓库的忽略清单](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/.gitignore#L59-L70)列出本地性能记录 `perf_log.md`、改进建议 `recommendation.md` 和审查记录 `review.md`。[公开版本的 README](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README.md#L200-L208)仍将完整 Harness 标为待发布，启动 Skill 原文也未随该版本提供。因此看不到循环如何逐行拼接提示词，也没有证据说明每轮会重写 `SKILL.md`。

<a id="prompts"></a>

### 提示词怎么写？用同一次实验看开发和审查的区别

ForgeTrain 公开了一份[可以直接交给编程 Agent 的提示词](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/README_zh.md#L80-L107)。它把“帮我把训练跑起来”拆得很具体。先指定要读的引擎说明，再检查环境和导入，最后用 GSM8K 数据跑 5 步，报告损失值、每步耗时和算力利用率。这个例子教 Agent **怎么跑一次已有的训练程序**。

要让 Agent 接着改代码，还得告诉它**这轮发现了什么、允许改什么、改完拿什么证明有效**。[仓库注释](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/.gitignore#L59-L70)提到了开发提示文件 `prompt/develop_prompt/torch/stage1.md`，但没有附上正文。下面三段是依据[论文中的分工](https://arxiv.org/html/2609.13645v1#S3.SS2)和[梯度通信实现](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L504-L518)写的教学示例，均非官方原文或运行日志。

**第一段交给开发 Agent。** 给出测量结果和限制，让它自己提出可验证的改法。

```text
你负责优化多卡训练中的梯度通信。本轮从上次通过验收的版本开始。
每步约 346 毫秒，其中约 18 毫秒在等各卡交换梯度。

请查清通信为什么要等到反向计算结束后才开始。
能否在某一组梯度算完时就先传，让传输与后续计算同时进行？
只修改候选实现。保持训练量、参考程序、计时范围和验收规则不变。

交付代码差异和测试。说明哪段等待有望缩短、哪些结果必须保持一致，
以及怎样从新的性能记录判断这个猜想是否成立。
```

**第二段交给审查 Agent。** 它拿到的是候选改动和测量证据，尤其要防止异步通信把耗时藏到计时区间外。

```text
请对照原版和候选版，检查代码差异、通信时间线和原始计时记录。
每个参数的梯度是否都传了，是否恰好传了一次？
优化器使用梯度前，所有相关通信是否已经完成？
新版有没有把等待挪到计时结束之后，或者减少训练量？

逐项给出证据。发现问题时指出具体位置和复查方法。
缺少证据的项目标为待核实，不要根据开发者的结论直接判定通过。
```

**第三段是下一轮开发 Agent 收到的新信息。** 假设审查发现计时提前结束，程序退回上一版，下一轮就可以这样写。

```text
上轮未通过。候选版在记下结束时间之后才等待最后一组通信完成。
因此两版的计时范围不同，暂时无法判断分组方案是否有效。

从上次通过的版本重新试验。保留分组传输这个假设，
确保候选在同一计时区间内完成全部工作，再比较整步耗时。
```

这里的计时问题是假设的反例。下一节会沿源码还原有记录可查的改动。两种情况下，开发职责和验收要求都可以沿用，**每轮需要换掉的是起点、证据和待验证的问题**。至于最终是否达标，仍由 Harness 根据实测结果判定。想看控制器具体如何填入这些信息，可以对照 [RedRSI-RL 公开的提示词模板](redrsi-rl.md#prompts)。

<a id="buckets"></a>

## 3. 那 18 毫秒，怎样变成下一轮的任务？

下面根据源码注释中的轮次还原过程。引号和示意记录用来说明开发思路，原始对话没有公开。

**第一步，测出等在哪里。** [M2-P0.5 的记录线索](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L8-L21)和[设计说明](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L504-L518)提到，原实现收齐所有层的梯度，才启动一次跨卡归约。每步约 346 毫秒中，约 18 毫秒通信没有被计算覆盖。可以问一个更具体的问题了。

> “前面几层已经算完了，能不能让它们先传，趁这个时间接着算后面的层？”

**第二步，把建议写成代码。** M2-P1.6 的建议指向 M2-P2 的分组方案。可选的 `BucketedGradReducer` 把梯度分组，一组凑齐就交给通信流，计算流继续做下一组。等优化器真要用结果时，再确认通信都结束了。

```text
原来      算 A → 算 B → 算 C → 一起传 A、B、C → 更新参数

分组后    算 A → 算 B → 算 C → 等最后一组传完 → 更新参数
                  传 A    传 B    传 C
```

**第三步，上一轮的解法又暴露出新问题。** 数据可以提前传了，但每个参数都单独发起复制，调用次数很多。[M2-P15 的代码注释](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L936-L957)记录了后来的改法。先暂存梯度引用，等一组齐了再集中复制。下一轮针对的是复制开销，继续加大通信并发未必有用。

如果把这次反馈整理成开发 Agent 下一轮需要读的三句话，它会像这样。

> 上轮改了什么？凑齐一组梯度就开始传。
>
> 还慢在哪里？搬运每个参数都要单独发起一次复制。
>
> 接下来试什么？保留分组，改成按组集中复制，核对每组只通信一次，再比较整步耗时。

[配套测试](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_bucketed_grad_reducer.py#L1-L36)会检查每个参数恰好属于一组、每组通信只触发一次。**有效的改动留在代码里，不能破坏的条件留在测试里，尚未解决的瓶颈进入下一轮。** 18 毫秒是当时测到的等待时间，不能直接当成最终节省的时间。

### 如果第一轮反而更慢，还要继续吗？

[论文附录 D](https://arxiv.org/html/2609.13645v1#A4)记录了一次注意力反向算子的优化过程，完整曲线见[图 8](https://arxiv.org/pdf/2609.13645v1#page=17)。下面是 H100 上单次算子的耗时，越小越好。

![注意力反向计算的耗时先升后降。上方折线显示 5.19、6.87、6.28、2.22 直至 1.90 毫秒，下方给出后几步的细节和对照。](figures/forgetrain-attention.png)

*Qingfeng He 等，论文第 17 页图 8。先看最上面的红点，转折发生在重排梯度数据时。*

| 这次试了什么 | 测到什么 | 下一步为什么改变 |
| --- | ---: | --- |
| 直接累加梯度 | 5.19 毫秒 | 尝试让不同线程分工搬数据和计算 |
| 让搬运和计算并行 | 约 6.3–6.9 毫秒 | 更慢了。检查发现多个线程访问共享内存时仍在互相等待 |
| 改变梯度的存放和读取方式 | 2.22 毫秒 | 共享内存访问冲突从约 7,300 万次降到 820 万次，继续查多余的搬运和等待 |
| 减少搬运、无用计算和同步 | 1.90 毫秒 | 把候选装回引擎，确认整步训练也能受益 |

**回退一个慢版本，仍然可以保留它揭示的问题。** [论文第 3.4 节](https://arxiv.org/html/2609.13645v1#S3.SS4)提到的优化经验就包括哪些改动需要配合尝试。单个算子快多少和训练快多少要分开看。作者把多项矩阵乘法和注意力改动装回 MiniCPM4 0.5B 引擎后，在 16 张 H100 上测得[模型算力利用率从 41.66% 升到 44.13%](https://arxiv.org/html/2609.13645v1#S4.SS2.SSS2)，提高 2.47 个百分点。

<a id="hyperparallel"></a>

## 4. 用到 HyperParallel 图模式，下一轮具体改什么？

假设 `graph_trainer` 的性能采样（prof）显示通信等待很长。可以借鉴上面的提问方式，**先去静态图上找一处过早的等待，再验证移动它有没有收益。** 下面是本仓库已有的 [`sink` 改写规则](../graph_rsi/tools/graph/passes.py)的简化例子。

```mermaid
flowchart TD
    S["发起异步通信"] -->|改写前| B["立即等待结果"]
    S -->|改写后| F["先做独立计算"]
    B --> C["做独立计算"]
    F --> G["用之前再等待"]
    C --> D["使用通信结果"]
    G --> D
    style B fill:#ffedd5,stroke:#c2410c,color:#7c2d12
    style F fill:#dcfce7,stroke:#16815d,color:#064e3b
```

1. **Codex 找证据。** 检查图里的 `wait_tensor` 和第一个使用结果的节点。中间有独立计算，才可能把等待往后挪。遇到依赖通信结果的操作、原地写入或另一次通信就停。看[能移动与必须停下的两组测试](../tests/test_passes.py#L157-L174)。
2. **按 Skill 提一项改动。** [`graph-rsi`](../.agents/skills/graph-rsi/SKILL.md)要求读最新的 `context.json`，把证据、假设和改法写入 `proposal.json`。[实验程序](../graph_rsi/backends/npu/worker.py)在静态图交给 ACLGraph 捕获前插入改写。若现有规则不够，可以[开发新 Pass](../.agents/skills/graph-rsi/references/pass-design.md)，验证正反例后重测基线。
3. **Python 验收，Codex 再决策。** 先查是否真正改到图、数值是否一致、每卡的已分配和预留显存峰值增量是否都满足[默认上限](../graph_rsi/experiment/contract.py)（不超过 3%，且不超过 1,024 MiB）。初筛过关后做[两组交错复测](../graph_rsi/legacy/campaign.py)，两组步时降幅都要超过默认 2% 和基线波动，含预热的累计时间也要缩短。

下一轮读到的原因决定下一步。**没命中**，回去查图和匹配条件。**命中了却没提速**，检查可重叠的计算是否太少。**变快但显存超限**，保留原最佳版本，尝试缩短张量存活时间。[另一篇里的 HyperParallel 三轮实验](redrsi-rl.md#hyperparallel)展示了最后一种反馈怎样改变下一份提案。

这里展示的是已有改写和实验方法。当前 Graph RSI 由 Codex 提案、Python 验收，尚未配备独立的审查 Agent。上述示例没有给出昇腾真机提速结论。

---

两张原图均截自 Qingfeng He 等的 [ForgeTrain 论文 arXiv v1](https://arxiv.org/abs/2609.13645v1)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 署名使用。仅裁去页面正文与图注。第 4 节的示意图由本仓库绘制。
