# 用一个 Codex 会话完成 DSV4.1 真机优化

[实测摘要](../examples/hyperinfrarsi/dsv41/lead-evidence.json) · [本次 Codex 编写的 Pass](../examples/hyperinfrarsi/dsv41/agent_spread.py) · [操作 Skill](../.agents/skills/graph-rsi/references/npu-lead.md) · [CPU 入门](graph-rsi-lead.md)

用户提供机器、八个已分配的设备、训练配置和预算。启动 `lead --npu` 后，Codex 主动调用工具，直到实验结束、达标或遇到不能安全继续的情况。它可以读图、修改自己的假设、提交新的 FX 源码。每轮的训练、数值对照和显存验收都由 Python 统一执行。

本页描述达标即结束的模式。需要继续叠加新 Pass 时，见[持续模式](graph-rsi-continuous.md)。两种模式共用设备配置和训练资源。

## 实际跑过的一次闭环

这次用的是 HyperParallel 的四层 DSV4.1 Flash 训练示例。8 张 Ascend 910、16 个路由专家、隐藏维 5120、序列长 2304、TP2、EP2、FSDP4、BF16、全重计算和 Muon。使用真实 C4 文本和模型 tokenizer，随机初始化，缩小了 Engram，关闭 ACLGraph。目标为稳态加速至少 1.03 倍，最多 6 个候选，预算 3600 秒。

**起点是已知的失败方向和一条历史线索。** 启动命令指定了[提前转 FP32 的旧 Pass](../examples/hyperinfrarsi/dsv41/gather.py)。Skill 提醒 Agent 检查掩码造成的热点集中。没有传入上次成功的 Pass 源码。Python 也没有给出副本数量或自动枚举候选。实验期间无需人给出下一条优化指令。

| 阶段 | 本轮发生的事 |
| --- | --- |
| 基线与采样 | 30 步基线为 1695.54 毫秒/步。另起 10 步的采样任务，记录 rank 0 第 9、10 步。图中有 12999 个节点。 |
| 找瓶颈 | Agent 筛选 GatherV3 的输入形状，查询 index_select 的生产者、使用者和 DSA 训练源码。104 次 GatherV3 中，仅两种表宽的 72 次就占约 202.80 毫秒。 |
| 原样迁移 | 原方案在每卡改动 135 个节点，步时 1693.21 毫秒，只缩短 0.14%。工具返回 `discard` 和 `insufficient_gain`。 |
| 修改假设 | Agent 回看失败结果和源码，推断提前转 FP32 可能增加读流量。下一轮保留原有 BF16 查表和转换顺序，仅改变对第 0 行的读取位置。 |
| 编写并试跑 | Agent 提交了完整的 `rewrite(gm)`。每卡命中 18 处，共 270 处节点改动。初筛为 1552.06 毫秒/步，工具返回 `keep`。 |
| 独立复测 | Codex 主动选择该候选，提交 `confirm`。Python 冻结已审计的源码，串行启动两组各 4 次训练。每次均从新进程组开始。 |

### 最终效果

每组都按原图、候选、候选、原图的顺序执行，简称 ABBA。每次训练 30 步。下表比较两次原图和两次候选，步时取中位数，吞吐用有效 token 总数除以对应的稳态总用时。总耗时按 30 个训练步累计，包含首步编译与预热，不含拉起进程和离线解析 prof。

| 独立复测 | 稳态步时，毫秒 | 步时下降 | 吞吐，token/s | 吞吐提升 | 30 步总耗时下降 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 第 1 组 | 1687.73 → 1559.22 | 7.61% | 10871 → 11729 | 7.89% | 2.22% |
| 第 2 组 | 1692.77 → 1556.65 | 8.04% | 10844 → 11764 | 8.48% | 4.22% |

- **代价和数值**　64 份逐卡复测记录均通过检查。每卡峰值已分配显存最多增加 0.847 MiB，预留显存峰值无增长。loss 最大绝对误差约 1.71 × 10⁻⁶，梯度范数和抽样参数的最大绝对误差均为 0。平均编译耗时从 19.37 秒升至 20.88 秒。
- **回看热点**　两次采样各有 104 次 GatherV3，核耗时合计从 203.33 毫秒降到 10.43 毫秒。其中目标形状的 72 次从 202.80 毫秒降到 9.89 毫秒。核耗时可能重叠，且新增了扩表和索引计算，不能把这个差值直接当作每步节省的时间。
- **自动纠错**　一次 `inspect` 用错了采样编号，工具返回错误。Agent 改用正确的采样编号继续查询，没有重新启动训练。一次真实 Codex 会话共发起 48 次 MCP 调用，包括 13 次八卡训练，共 350 步。`trial/new` 的源码与仓库中的 `agent_spread.py` 逐字节一致。
- **经验流转**　Agent 用 `finish` 记录了提前转换收益不足的反例和分散热点的已验证方法。另开同配置的空任务，首次 `inspect` 读回了完全相同的两条经验，此时新任务还没有任何训练记录。可在[摘要](../examples/hyperinfrarsi/dsv41/lead-evidence.json)中查看 `tools`、`decisions`、`lessons` 和 `same_scope_readback`。

### 新 Pass 是怎样工作的

在被掩码的稀疏注意力里，训练代码会把无效索引截到 0。索引数有 131072 个，而原表只有 1152 行。如果很多请求都访问第 0 行，查表可能变慢。Agent 在表尾临时追加 4096 个相同的第 0 行副本。遇到 0 时，改读第 `1152 + 位置 % 4096` 行。合法非零索引保持原样，只替换对应查表节点的两个输入。其他路径仍读取原始索引。扩表也必须保证原来越界的值不会落到新表的合法范围。

[上一次分步试验](graph-rsi-dsv41.md)采用 128 个副本。这次选择 4096 个，并重新设计了副本生成和索引计算。我们只验证了它相对原图的收益，没有做 128 与 4096 的同场比较。真实索引中 0 的比例未直接测量。其他序列长度、表形状、动态尺寸或芯片型号需重新实验。

[CPU 反例测试](../tests/test_spread_zero.py)覆盖 128 和 512 两种表宽、合法值、带符号的零、整数极值、越界与二次改写。设备侧还对齐每卡每步的输入摘要、token 数、loss、梯度范数和抽样参数。这里只能说明裁剪模型的短程结果。完整 40 层权重训练、全参数逐元素等价和长期收敛均未验证。

## 如何启动

1. 本地准备已登录的 Codex CLI、Python 和已配置好的 SSH 别名。远端已有运行中的 Linux 容器、Ascend 软件栈、HyperParallel 和分配给本任务的八张空闲设备。该实现直接调用 SSH 与 Docker，不负责集群排队或抢占。只在允许这样提交作业的环境使用。
2. 按[设备配置说明](graph-rsi-dsv41.md#如何复现)准备 HyperParallel `07350f73d2a5c4b53262013b3c50b3f6af48f0d9` 和训练资源。`NPU_RECIPE` 是容器内的可信绝对路径，里面有 `config.yaml` 和 `env.sh`。前者用绝对路径指向模型配置、tokenizer、Engram、数据及缓存。后者加载 CANN、设置 `HP_ROOT`、Python 和依赖。采样文件较大，请预留空间。原始 prof 不需要下载。
3. 从 RSI 仓库根目录执行。下例用 Bash 环境变量表示目标机器、容器、设备和配置。`NPU_DEVICES` 为逗号分隔的 8 个物理设备号。配置在启动时绑定，Agent 无法通过工具指定任意 SSH 命令或切换设备。

```bash
python -m graph_rsi lead --npu "$NPU_HOST" --container "$NPU_CONTAINER" \
  --devices "$NPU_DEVICES" --recipe "$NPU_RECIPE" --trust-python \
  --out runs/npu-first --memory runs/device-memory \
  --seed-pass examples/hyperinfrarsi/dsv41/gather.py \
  --max-trials 6 --target-speedup 1.03 --budget-s 3600
```

要从头设计，省略 `--seed-pass`。下次使用新的 `--out`、相同的 `--memory`。本次实验之后，已将 Skill 里针对 Gather 的历史提示移出通用流程。新任务先依据当前 prof 选择瓶颈，再参考相同配置的经验。要观察完全冷启动的选择，可以同时使用空经验目录。源码、采样波动和 Agent 选择会影响结果，不保证再次产生相同实现。

**权限与数据范围**　`--trust-python` 允许在容器内以训练进程权限执行生成代码。源文件在本地和设备端都要通过 [AST 检查](../graph_rsi/tools/graph/review.py)。这些检查只能减少误用，不能隔离任意代码。使用可信且可隔离的作业环境。模型服务会收到算子和图摘要、选定的训练源码片段、候选代码、结果和经验。请确认这些信息允许提供给模型。每个远端实验使用新目录。训练数据、完整日志和逐卡样本留在设备侧，不要发布整个运行目录。

## 谁在做决定

```mermaid
flowchart TD
    user[人设定目标和设备范围] --> agent[Codex 加载 Skill 和历史经验]
    agent --> sample[baseline 实跑训练与 profile 独立采样]
    sample --> inspect[inspect 查询形状、图依赖和训练语义]
    inspect --> design[Agent 提出假设并编写 Pass]
    design --> run[trial 运行八卡预检]
    run -->|失败或收益不足| reason[Agent 检查原因和反例]
    reason --> inspect
    run -->|有收益| verify[confirm 冻结源码并交错重启八次]
    verify -->|未达标且有预算| reason
    verify -->|达标| after[profile 复查热点变化]
    after --> finish[finish 关联实验编号并写入经验]
    reason -->|预算耗尽或没有可行方向| finish
    finish -->|下一次同配置任务| agent
```

- [启动器](../graph_rsi/agents/lead.py) 将版本化 Skill 和专用流程交给 `codex exec`。[MCP 服务](../graph_rsi/experiment/session.py) 暴露 `inspect`、`baseline`、`profile`、`trial`、`confirm`、`wait`、`finish`。模型生成的新实现由 `trial` 直接接收，独立于旧规则库。
- [设备端](../graph_rsi/backends/npu/remote.py) 只收固定操作，核对训练配置、依赖版本和源码摘要。[实验执行器](../graph_rsi/backends/npu/job.py) 逐次检查设备，预检执行图校验、幂等检查、完整训练和数值对照。只有通过预检的候选才能复测。
- [验收程序](../graph_rsi/backends/npu/verify.py) 要求每组步时改善超过 2% 与两组对照波动中的最大值，还要缩短包含编译和预热的 30 步总时间。每卡 allocated 和 reserved 峰值增长均须同时不超过 3% 和 1024 MiB。按每步最慢卡计时，去掉前 8 步，取后 22 步的中位数。目标按较差一组的原图步时除以候选步时判断。每个候选只确认一次。确认失败可以在预算内另写候选，不能复用旧候选的对照成绩。
- [设备经验库](../graph_rsi/memory/experience.py) 核对来源和分类。预检失败或淘汰、复测被拒记作负面经验。只有独立复测通过才能记作已验证方法。经验含触发条件、机制、结论和不适用范围，按配置作用域与结论去重。设备任务按主机、容器、卡号、HP 版本、关键依赖和输入摘要分开，返回同一范围最近 12 条。CPU 经验另存。

## 怎么检查结果和恢复任务

- `mission.json` 绑定目标、配置、截止时间和设备。`campaign.json` 记录正在执行的操作及完整结果。每个 `t*.json` 是本地证据，`t*.py` 是对应候选。`session-*/events.jsonl`、`tools.jsonl` 可检查谁发起了动作。`summary.json` 和 `session-*/report.md` 是结案摘要和 Agent 报告。
- `pending` 表示设备作业仍在运行，Agent 调用 `wait` 查询。远端工作进程与 SSH 会话分离。CLI 意外提前退出且还有预算时，启动器最多自动接续两次，复用同一任务。进程整体中断时可用 `python -m graph_rsi lead --trust-python --out runs/npu-first --resume`，保留原截止时间与候选数。不得丢失回执后盲目重发。设备被占用、来源不匹配或无法确定任务状态时停止提交。
- 退出码 0 表示完成归档并达标，1 表示已归档但未达到目标，2 表示启动或执行错误。`learning_complete` 只表示完成结案，是否达到速度目标看 `target_confirmed`。

本次实跑使用同一会话和冻结的设备工具。发布前补充了显式容器参数、按卡互斥、预算内自动接续、截止时间控制及复测失败后按候选分目录等能力。新版已在设备上通过独立任务的绑定和经验回读，并用新目录结构重验了 64 份原始复测记录。会话中断和复测失败后的重试分支在离线测试中验证，本次真机未触发这两种故障。
