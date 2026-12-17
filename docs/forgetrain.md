# ForgeTrain 怎样一轮轮改进训练程序？

[返回总览](../README.md) · [对照阅读 RedRSI-RL](redrsi-rl.md)

ForgeTrain 的目标是在保证训练质量的前提下加快训练。**下一轮从上次通过验收的代码出发。** 智能体（Agent）再看实验记录，决定接下来改哪里。

<a id="architecture"></a>

## RSI 的循环在哪里？

先跑一遍可信的训练程序，记下正确结果和耗时，作为比较的依据。之后，每改一版程序、做一次验证，就完成一轮。

```mermaid
flowchart LR
    A["① 找问题"] --> B["② 改代码，跑训练"]
    B --> C["③ 检查结果和速度"]
    C --> D["④ 决定保留什么"]
    D -->|用代码和记录指导下一轮| A
    style D fill:#DCFCE7,stroke:#16815D,color:#064E3B
    linkStyle 3 stroke:#16815D,stroke-width:2.5px
```

1. **找问题。** 开发 Agent 看上次的记录。算错了，就找最早出错的位置。算对了，就看时间主要花在哪里。
2. **改代码，跑训练。** 选一个可能的原因，改出新版本，用相同的训练任务试一遍。
3. **检查结果和速度。** 验收程序核对训练结果，负责审查的 Agent 检查有没有漏算。质量过关后，再比较速度。
4. **决定保留什么。** 通过验收就保留新版，没通过就退回上一版。两种情况下都把实验记录带回第 1 步，达到目标后结束循环。

<a id="buckets"></a>

## 一条经验怎样传到下一轮？

**发现问题。** 多张计算卡一起训练时，原先要等所有层都算完，卡与卡之间才开始交换结果。耗时记录显示，每一步末尾都要等数据传完。

**改变顺序。** 后续版本把数据分组，算完一组就开始传，同时继续算下一组。配套测试会检查有没有漏掉数据或重复发送。

**继续改进。** 再测一次，发现每算出一小份数据就复制一次，频繁复制也要花时间。于是下一版改成凑齐一组再集中处理。

**有效的改法留在代码里，容易出错的地方留在测试里，新发现的问题成为下一轮的任务。**

[论文](https://arxiv.org/html/2609.13645v1#S3)描述了完整循环。[公开仓库](https://github.com/OpenBMB/ForgeTrain/tree/e3aa406ac565ae45832666ffcf90fcf75969f8bb)可查到[通信改动](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/src/training_engine_tensor/nccl.py#L504-L518)和[对应测试](https://github.com/OpenBMB/ForgeTrain/blob/e3aa406ac565ae45832666ffcf90fcf75969f8bb/exports/train_engine_0.5B/tests/test_bucketed_grad_reducer.py#L1-L36)，该版本尚未公开驱动整个循环的程序。
