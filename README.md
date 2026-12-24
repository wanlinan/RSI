# 三个 Agent 优化 HyperParallel DSV4.1

目标是缩短 DSV4.1 在 HyperParallel GraphCompiler 下的**整网稳态训练步时**，同时保持训练数值和显存开销可接受。Lead 先给出优先级最高的五项特性，开发按顺序逐项实现。每项先实测，再检视。通过的补丁累积为下一项的基线。

## 三个角色

改下面三个文件就能调整角色行为。每次调用都会重新读取对应文件，交接通过 JSON 完成。

| 角色 | 负责什么 | 权限 |
| --- | --- | --- |
| [Lead](.agents/skills/rsi-lead/SKILL.md) | 阅读当前源码、实际配方和可选的性能证据，按预计整网收益排序五项特性。逐条裁决检视意见，失败时重新设计 | 只读 |
| [开发](.agents/skills/rsi-developer/SKILL.md) | 实现一项、做局部检查、根据实测或必改项迭代。用数据解释限制 | 仅开发阶段可写候选工作树 |
| [Reviewer](.agents/skills/rsi-reviewer/SKILL.md) | 实测通过后独立核对补丁、实际命中、训练正确性、通信依赖和收益依据 | 只读 |

Python 负责顺序、隔离、计量和保存结果。每次调用使用独立的 `codex exec` 会话，关闭子 Agent。没有常驻服务。角色的输出字段在 [agents.py](graph_rsi/agents.py) 的 `ACTIONS` 里。如果要增删字段，同步调整这里和 [flow.py](graph_rsi/flow.py) 的交接逻辑。

## 一项特性怎么走完

```mermaid
flowchart TD
    P[Lead 按潜在收益排序五项特性] --> N[取下一项，从已接受版本建立工作树]
    N --> D[开发实现并自测]
    D --> V{八卡验证通过？}
    V -->|未通过或开发未就绪| T{达到次数上限？}
    V -->|通过| R[Reviewer 检视代码和测量证据]
    R --> L{Lead 逐条裁决后仍有必改项？}
    L -->|有，只回传必改项| T
    T -->|否，带反馈继续| D
    T -->|是| F[开发说明限制，Lead 设计替代特性]
    F --> B{还有替代方案预算？}
    B -->|有，隔离失败补丁| W[从已接受版本重建工作树]
    W --> D
    B -->|无，记录待办| M{还有下一项？}
    L -->|无| A[接收这份实测补丁并更新基线]
    A --> M
    M -->|有| N
    M -->|无| E[汇总结果]
```

- 开发只能提交 `hyper_parallel/compile/` 下的 Python 实现和 `tests/` 下的 Python 测试，排除 `compile/examples/`。空改动、越界改动、未就绪或与上次送测相同的补丁不会送测。
- 每个检视问题都有 ID。Lead 必须逐条给出是否必改和原因，漏项、重复或伪造 ID 会停止运行。返修后重新测量、重新检视，未关闭问题沿用原 ID 交给 Lead，Reviewer 漏提也不会自动消失。
- 默认每个方案验证失败或开发未就绪累计 3 次，或检视退回累计 3 次，即触发重设计。两个计数分开，最后一次尝试拿到收益仍可返修。用 `--attempts` 同时调整两个上限。一个方案最多开发 `2 × attempts − 1` 次。
- 默认每项自动执行 1 个替代方案，用 `--redesigns` 调整。用完后仍让 Lead 给出下一方案，写入待办，保留原基线并继续下一项。对照训练失败、证据缺失、对照数值不稳定或角色输出无效时中止，避免把基础环境问题归因于方案。

[五项特性样例](examples/plan-35c6c0e.json) 整理自 Lead 对 HyperParallel `35c6c0e` 和 training-demo YAML 的一次真实规划。该配方为四层、96 个路由专家、序列长度 4096。**排序是假设，尚未在该配方上实测。** 每次运行都会重新生成计划。

| 优先级 | 计划 | 先检查什么 |
| --- | --- | --- |
| 1 | 分块计算 CSA2 滑窗注意力 | 是否仍为局部窗口生成全长分数矩阵，跨文档掩码和共享 KV 梯度是否等价 |
| 2 | 在词表分片上直接计算交叉熵 | 能否去掉完整 logits 的 AllGather，保持 TP 梯度倍率 |
| 3 | 在专家梯度分片后再转置 | 当前 GMM 梯度在 ReduceScatter 前是否确实发生了完整复制 |
| 4 | 短时间保留部分 FSDP 参数 | 显存余量能否换掉反向的重复 AllGather |
| 5 | 跨块复用 Indexer KL 的 FP32 键表 | 提前转换节省的时间能否抵消随机读流量增长 |

## 怎么运行

从本仓库根目录执行。准备 Python 3.10+、Git、支持 `--no-subagents`、`--ephemeral` 和 `--output-schema` 的 Codex CLI 并登录。确认 Codex 的只读和工作区写入沙箱可用。传入本地 HyperParallel Git 仓库的路径。框架克隆其 HEAD，未提交的改动不会进入实验，也不会在原仓库提交或推送。输出目录须位于 HyperParallel 仓库之外，且尚未创建。

### 先看五项计划

```bash
python -m graph_rsi --hp /work/hyper-parallel --out runs/plan --plan-only
```

只调用 Lead，无需训练环境。默认读取该版本的 `hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml`。可以用 `--config /data/job.yaml` 指定真实配方，用 `--evidence /data/profile-summary.md` 加入同版本的时间线、热点、FX 或历史实验文本。输出为 `runs/plan/plan.json`。

### 执行完整优化

在已分配八张昇腾 NPU 的 Linux 环境中准备 CANN、HCCL、PyTorch、torch-npu 及对应版本 HyperParallel 依赖。以该版本的 training-demo YAML 为模板，准备本地模型资源、Engram 资产、tokenizer 和训练数据。**将模型资源、数据和缓存路径改为绝对路径**，各次训练会在不同工作树运行。启用 `compile.enabled`、`compile.use_joint_graph`，使用文本打包、PP=1、30 步，关闭 profiler 和 dry-run。示例设备号换成实际分配的设备。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m graph_rsi --hp /work/hyper-parallel --config /data/job.yaml \
  --out runs/dsv41 --attempts 3 --redesigns 1 --min-gain 0.003
```

入口只启动一次，内部调用 torchrun。每个送测候选最多执行四次八卡训练。源码、配方、证据和日志可能进入模型上下文，调用会消耗账户额度。生成的 Python 在检视前就会以训练账户权限运行，请使用隔离的可信训练环境，避免输入密钥或无权发送的资料。

### 如何判定有效

1. [measure.py](graph_rsi/measure.py) 在 A1 → B1 → B2 → A2 顺序下执行同一份配方快照。A 是当前已接受版本，B 是候选。各卡同步后对完整训练步计时，前 8 步预热，对第 9 至 30 步逐步取最慢卡耗时，再取中位数。
2. [metrics.py](graph_rsi/metrics.py) 对比全部 30 步、全部 8 张卡的输入签名、loss、梯度范数和更新后的参数抽样。容差为 `1e-5 + 1e-4 × |A1|`。每卡已分配和预留显存峰值相对配对对照的增量都不能超过 3% 或 1024 MiB 中较小者。
3. 两个配对降幅 `(A1−B1)/A1` 和 `(A2−B2)/A2` 都必须严格大于 `--min-gain`（默认 0.3%），也都必须超过对照波动 `|A1−A2| / min(A1,A2)`。每项只计算相对当前基线的增益，不将各项百分比直接相加。
4. 逐卡首步 FX 签名和 0 号卡 FX 源码供人工或 Reviewer 核对命中。参数抽样无法证明全部梯度等价，仍需针对改动补充测试和代码检视。[experiment.py](graph_rsi/experiment.py) 在接收前重新核对补丁和基线。

## 结果在哪

| 输出目录内的路径 | 内容 |
| --- | --- |
| `plan.json`、`recipe.yaml` | 初始五项优先级及配方快照 |
| `feature-1-v0/try-1/` | 首项首次开发的补丁、角色输入输出、训练日志、逐卡数据、`result.json` 和必改项 `required.json` |
| `feature-1-v0/diagnose.json`、`redesign.json` | 预算耗尽时的限制报告和替代方案，自动重做进入 `feature-1-v1/` |
| `best/`、`accepted.patch` | 独立克隆中的最新已接受版本，以及相对初始 HEAD 的累计补丁。首次通过后才生成补丁 |
| `summary.json` | 每完成一项更新一次，含接收记录、数值、版本和待办 |

退出码 `0` 表示计划生成成功或完整五项均已通过，`1` 表示有待办，`2` 表示异常中止。中止时已落盘的结果保留，新运行使用新目录。

本地回归测试使用临时 Git 仓库、模拟角色和模拟八卡数据，无需 NPU 或模型额度。

```bash
python -m unittest discover -s tests -v
```
