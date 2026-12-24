# Linux 八卡 Graph RSI

在同一台 Linux 训练机或容器里运行 Python 控制器、Codex CLI 和八卡训练。目标是缩短 HyperParallel 的 DSV4.1 GraphCompiler 稳态训练步时。开发 Agent 根据基线 prof 选方案并实现，Reviewer 在实测通过后检视，Lead 只裁决检视意见。

## 流程

```mermaid
flowchart TD
    N[下一项优化目标] --> P[当前已接收基线单独采集八卡 prof]
    P --> D[开发只读分析 prof、FX、源码和公共实验历史]
    D --> I[开发在候选工作树实现和自测]
    I --> V{独立八卡 ABBA 验收通过？}
    V -->|未通过| D
    V -->|通过| R[Reviewer 独立检视实测补丁]
    R --> F{有新意见或未关闭的必改项？}
    F -->|没有| A[接收实测补丁并更新基线]
    F -->|有| L[Lead 逐条裁决]
    L -->|仍有必改项| I
    L -->|全部关闭| A
    A -->|还有目标| N
```

控制逻辑见 [flow.py](graph_rsi/flow.py)。按顺序处理多个目标。每项先从当前已接收基线独立采样。规划时读取逐卡热点、通信与计算区间、首步 FX 及历史实验。每轮验证失败，开发在原会话调整方案，重复的候选不再占卡。检视返修优先修复 Lead 确认的问题，修后重新完整测量。Lead 不规划、不写代码，也不直接接手无收益的候选。

- 默认不限制尝试次数，会持续消耗模型额度和训练资源。可显式传 `--attempts 3`，验证失败与检视退回各自累计，任一达到上限时开发在原会话只读总结限制，保留待办并进入下一项。
- 当基线 prof 缺失、对照训练失败或数值不稳定、角色会话或输出无效时中止并保存已有材料。未通过的补丁不会进入基线。
- 开发只能修改 `hyper_parallel/compile/` 中示例以外的 Python 源码和 `tests/` 下的 Python 测试。接收只在输出目录的独立 Git 克隆中提交，输入仓库保持不变。

## Linux 运行

在已分配八张昇腾 NPU 的环境中准备 Git、Python 3.10+、CANN、HCCL、PyTorch、torch-npu、HyperParallel 对应依赖与支持 `exec resume`、`--json`、`--output-schema` 的 Codex CLI。先在该环境完成登录，确保 CLI 的只读和工作区写入沙箱可用。训练账户需要访问本地数据、Git 工作树和 Codex 服务。仅在可信的隔离环境执行候选，模型会在人工检视前运行所生成的代码。

以 HyperParallel 的 `hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml` 为模板，将 Engram、模型、tokenizer、训练数据和缓存改为可访问的绝对路径。保持文本打包、30 步、PP=1、`compile.enabled` 和 `compile.use_joint_graph`，配方关闭 profiler 与 dry-run。基线采样由框架另行开启。

从本仓库根目录运行。替换设备号与路径，`--out` 使用尚不存在的目录。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m graph_rsi --hp /data/hyper-parallel --config /data/dsv41.yaml \
  --out /data/runs/dsv41-001 --history-dir /data/graph-history
```

默认由开发选一项优化。要限定方向，追加 `--task "fsdp_selective_reshard"`，可重复传入。也可改用 `--tasks /data/tasks.json`，文件中使用 `{"features":[{"title":"fsdp_selective_reshard"},{"title":"ep_chunk_overlap"}]}`。每项须有非空标题，其他字段作为该项的约束传给角色。可用 `--evidence /data/notes.md` 补充开发参考资料。以上入口都执行真实基线采样。

## 三个角色与私有目录

| 角色技能 | 操作 | 权限 |
|---|---|---|
| [开发](.agents/skills/rsi-developer/SKILL.md) | plan 规划、develop 编码和返修、diagnose 总结 | 只有 develop 可写工作树 |
| [Reviewer](.agents/skills/rsi-reviewer/SKILL.md) | review 检视、复检 | 只读 |
| [Lead](.agents/skills/rsi-lead/SKILL.md) | adjudicate 裁决、复裁 | 只读 |

[agents.py](graph_rsi/agents.py) 为每个角色设置独立的 `CODEX_HOME`、会话数据库和日志目录。每项特性第一次使用某角色时创建会话，后续用该角色的确切 ID 续接。开发规划与编码共享一个会话，权限随阶段切换。下一项即使同名也重建会话。未触发的角色不消耗模型调用。缺失、重复或错误的 ID 会使运行停止。

```text
<out>/
  private/
    developer/
      codex/                      会话上下文、数据库和 CLI 日志
      feature-1/
        session.json              本角色本特性的会话 ID
        try-1/
          plan.*                  规划阶段
          develop.*               开发阶段
    reviewer/                     独立的 codex/、feature-N/try-M/review.*
    lead/                         独立的 codex/、feature-N/try-M/adjudicate.*
  public/
    history.jsonl                 共享的逐轮实验记录
    feature-1/
      baseline/                   summary.json、rank-0.fx.py、原始 prof、采样日志
      try-1/                      change.patch、A1/B1/B2/A2、result.json、experiment.json
  work/feature-1/                 候选代码工作树
  best/                           当前已接收基线
  recipe.yaml                     配方快照
  tasks.json                      目标与顺序
  accepted.patch                  相对初始版本的累计补丁，首次接收后生成
  summary.json                    已接收项、待办及实验历史位置
```

每次角色调用保留输入 JSON、完整提示词、输出约束、输出 JSON、事件 JSONL 和错误日志。私有目录按 Linux `0700` 创建，输入输出文件为 `0600`。角色通过流程规定的结构化材料交接。三个进程若使用同一 Linux 账号，目录划分提供上下文隔离，无法阻止同一用户读取文件。角色运行期间临时链接原登录和配置，结束清理链接。请勿打包或发布 `private/`，避免在代码、配方和日志中包含凭据。

使用 `--history-dir` 时，公共历史写到指定目录的 `history.jsonl`，实验明细写入 `runs/<本次输出目录名>/feature-N/`。不同运行使用不同输出目录名即可共享记录。追加历史时使用 Linux 文件锁。公共历史包含基线、配方与补丁摘要、实验路径、测量结果、接收状态及必改项 ID。角色对话、提示词、检视原文和诊断原文留在各自私有目录。

## 验收与测试

1. [profiling.py](graph_rsi/profiling.py) 通过 [measure.py](graph_rsi/measure.py) 单独运行 10 步，分析第 9、10 步共 16 个卡步样本。计时试验关闭 profiler，采样时长不参与收益计算。
2. A1 → B1 → B2 → A2 分别执行原版、候选、候选、原版，每次 30 步。各步取最慢卡耗时，再对第 9–30 步取中位数。
3. [metrics.py](graph_rsi/metrics.py) 要求两个配对降幅都严格超过 `--min-gain`（默认 0.3%）与对照波动。逐卡逐步核对输入签名、loss、梯度范数与参数抽样，数值容差为 `1e-5 + 1e-4 × |A1|`。已分配和预留显存峰值增量均不得超过 3% 和 1024 MiB 中的较小值。仍需专项测试验证未抽样梯度与分片正确性。

在 Linux 上执行 `python -m unittest discover -s tests -v` 可运行无需 NPU 或模型调用的回归测试。主程序退出码 0 表示全部接收，1 表示有待办，2 表示中止。
