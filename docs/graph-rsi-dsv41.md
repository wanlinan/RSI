# DSV4.1 八卡实测，为什么把第 0 行多存 128 份会更快

> 这是第一次分步实验。后续已接入 [Codex 全程主持的八卡闭环](graph-rsi-npu-lead.md)，新实验重新采样、编写了不同的 Pass，并单独计分。

在 HyperParallel 的四层 DSV4.1 图训练示例上，**两组独立复测的吞吐分别提高 8.70% 和 8.51%**。同一张卡相对本组对照的峰值显存最大增量为 **0.78 MiB**，预留显存没有增加。

[优化代码](../examples/hyperinfrarsi/dsv41/spread_zero.py) · [两组八次测量的脱敏结果](../examples/hyperinfrarsi/dsv41/results.json) · [验收程序](../examples/hyperinfrarsi/dsv41/verify.py) · [设备 Skill](../.agents/skills/graph-rsi/references/device.md) · [离线 Codex 会话](graph-rsi-lead.md)

## 实际跑了什么

本次由交互式 Codex 查看设备采样、读训练源码、编写并试验候选，按结果决定下一步。离线 `lead` 用独立 Codex CLI 验证了自主调用工具的流程。八卡阶段单独授权、独立启动，使用设备的真实算子与训练图。两阶段的 Pass、速度和经验库分开记录。

| 条件 | 实测范围 |
| --- | --- |
| 训练路径 | HyperParallel `07350f73d2a5c4b53262013b3c50b3f6af48f0d9` 的 `train_demo_graph_muon.yaml`，`TextTrainer` + 前反向联合 FX 图。Pass 插在 FSDP 等原生变换之后、可选 ACLGraph 捕获之前。本次 ACLGraph 关闭，沿用模板的 `dynamic: true`，只改形状已确定的节点。 |
| 模型 | DSV4.1 Flash 配置和 tokenizer，随机初始化，取 4 层、16 个路由专家、隐藏维 5120，关闭视觉，缩小 Engram。原配置为 40 层，Engram 头维从 256 缩到 32。没有加载预训练权重。 |
| 训练 | 8 张 Ascend 910，TP2、EP2、FSDP4、序列并行、BF16、全重计算、Muon。固定种子 42，序列长 2304，微批量 1，全局批量 8。C4 测试集的 2000 条本地 JSONL，循环采样。 |
| 环境 | Python 3.12.10、PyTorch 2.14.0.dev20260811、torch-npu 2.14.0+git2d91fb5、CANN 9.3.0、torchdata 0.11.0、transformers 5.13.0。 |

为什么限制范围？按现场配置，光两张原始 Engram 表的 BF16 权重就约占 366 GiB，若同时保留等大小的梯度就已超出这组八卡总显存，还有其他层和优化器状态。本次验证的是这套裁剪模型的训练性能和短程一致性，完整权重训练、长期收敛及其他并行配置仍未验证。

## 一步步排除错误方向

先独立启动一次基线训练。另起一次采样，只在 rank 0 记录第 9、10 步。`GatherV3` 有 104 次，约占计算核累计时间的 7.80%。其中 72 次都在用 131072 个索引读取只有 1152 行的 BF16 表，宽度为 128 或 512。这 72 次占该算子耗时的 99% 以上。

| 单次初筛 | 毫秒/步 | 相对初始步时缩短 | 结果如何影响下一轮 |
| --- | ---: | ---: | --- |
| 原图 | 1700.39 | — | 固定训练量和数值对照 |
| FSDP 预取，0.125 GiB | 1691.90 | 0.50% | 改动生效，但不足 2%，回到计算热点 |
| [复用 Sinkhorn 中重复的除法](../examples/hyperinfrarsi/dsv41/sinkhorn.py) | 1697.35 | 0.18% | 每卡发生 608 处节点变化，删掉大量除法依然没解决整步瓶颈 |
| [把转 FP32 提到 Gather 前面](../examples/hyperinfrarsi/dsv41/gather.py) | 1697.04 | 0.20% | 在均匀索引的微测里有效，真实训练几乎没变，转查索引分布 |
| [把第 0 行访问分散到副本](../examples/hyperinfrarsi/dsv41/spread_zero.py) | 1554.94 | 8.55% | 八卡都命中，数值与显存通过，冻结源码进入独立复测 |

关键线索在 HyperParallel 的 `hyper_parallel/components/ops/impl/dsa_indexer_kl.py` 第 200 行。`selected.clamp_min(0).long()` 会把负的占位索引都指向第 0 行。读出的结果后面可能被掩码丢掉，但查表的时间已经花了。于是我们提出一个可验证的假设，同一行过于集中的访问可能拖慢了查表。

在同一设备单卡上做宽度 512 的小实验。均匀随机索引时，原实现约 0.481 毫秒，提前转 FP32 后仅 0.229 毫秒。人为让约四分之三的索引为 0，原实现变为 4.495 毫秒，提前转 FP32 仍要 4.155 毫秒。把第 0 行分成 128 份相同的副本后约 0.668 毫秒。这个比例是用于验证假设的合成条件，没有测量训练时实际的零索引比例。微测只用于选方向。

### 新 Pass 改了哪几行数据

```text
原来查表       [0, 0, 42, 0]  →  [第 0 行, 第 0 行, 第 42 行, 第 0 行]
扩表后查表     [1152, 1153, 42, 1155]  →  完全相同的四行数值
```

在原表末尾临时接上 128 份第 0 行。索引值为 0 的位置 i 改查 `1152 + i % 128`，有效非零索引保持原样。即使这个 0 代表真正的第 0 行，取出的值也相同。原先越界的索引仍保持越界，防止扩表意外把错误输入变成合法输入。副本只用于当前的查表操作。

只改联合图中满足维度、类型、布局、使用关系和前向阶段要求的 `index_select → view → _to_copy`，避开反向和重计算。每卡命中 18 个位置，每个位置增加 10 个节点并修改一个取数节点，共 198 处变化。新增算子同样有成本，所以最终按整步训练验收。参见[正常输入、越界和拒绝条件测试](../tests/test_spread_zero.py)。

**改完再看一次 prof。** 使用相同采样配置、相同的 rank 0 和第 9、10 步。两次 `GatherV3` 都调用了 104 次。两步累计耗时从 206.49 毫秒降到 10.41 毫秒，降低约 95%，占计算核累计时间的比例从 7.80% 降至 0.42%。其中 72 次大索引查表的表高已从 1152 变为 1280，累计耗时从 205.94 降至 9.86 毫秒。这个结果支持了查表优化的方向。单卡算子时间存在重叠和额外开销，实际训练收益看下面的独立复测。

## 正式验收

A 是对照，B 是冻结的同一个 Pass。每个字母都是一次新进程组，独立训练 30 步。先做一次包含两次改写和幂等性检查的预检，正式 A 和 B 使用相同的图摘要与接口检查，只有 B 实际应用一次改写。两侧都不启用 profiler。8 次运行的原图指纹按 rank 一致，B 的改后指纹也逐卡稳定。

| 交错顺序 | A → B 稳态毫秒/步 | 步时缩短 | A → B 有效 tokens/s | 吞吐提升 | 含编译和预热的训练总时间缩短 |
| --- | ---: | ---: | ---: | ---: | ---: |
| A1 B1 B2 A2 | 1694.33 → 1556.18 | 8.15% | 10817 → 11758 | 8.70% | 4.18% |
| A3 B3 B4 A4 | 1693.46 → 1558.16 | 7.99% | 10833 → 11755 | 8.51% | 3.94% |

- 每步取八卡最慢耗时，跳过前 8 步后取余下 22 步中位数，再合并同组的两个重启。吞吐按有效 token 总数除以稳态总时长，按 TP 去重。训练总时长累计全部 30 步，不含启动 torchrun 等进程外时间。
- 通过门槛取 2% 和两组原图波动的最大值。两组波动分别约 0.29%、0.08%。两组都要求稳态改善超过门槛且训练总时长下降。
- 每次都逐卡比较 allocated 和 reserved 峰值，上限同时满足增长不超过 3% 和 1024 MiB。原图约 10519 MiB 已分配，预留 14040 MiB。最大单卡增量以本组两次对照的同卡中位数计算。
- 逐步验证输入摘要和 token 数，数值容差为 `1e-5 + 1e-4 × |参考值|`。相对 A1，最大 loss 绝对误差约 `1.29e-6`，梯度范数与抽样参数最大误差均为 0。每卡取首、中、末三份可抽样参数各最多 4 个值，没有逐元素比对全模型参数和梯度。

## 如何复现

在已分配且空闲的八卡 Linux 作业内，加载对应的 Ascend 环境。使用能访问上述 HP 提交的工作区。离线 CPU 实验及原有通用八卡适配器使用其他版本，不能混用。复制该提交下 `hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml` 到自己的实验区，保持训练配置不变。根据模板开头的说明准备以下资源。

1. 复制 release 的 config 和 tokenizer 到本地模型目录，将副本中 `text_config.engram_head_dim` 改为 32。保留原始 release，运行 `python -m hyper_parallel.models.deepseek_v41.tools.prepare_deepseek_v41_assets --model-dir "$RELEASE" --output "$ASSETS" --bucket-base 64 --parameter-divisor 8 --table-pad-multiple 2`。
2. 将 YAML 的 `model.config_path`、`model.engram_assets_path`、`dataset.model_assets.tokenizer.pretrained_model_name_or_path`、`dataset.data_path`、`dataset.data_config.cache_dir` 设为绝对路径。使用有 `text` 字段的 JSONL，保持数据和软件环境固定。配置摘要包含路径，不同机器的摘要可能不同。
3. 从 RSI 仓库根目录运行。`HP_ROOT`、`CONFIG`、`OUT` 分别指向 HP 工作区、修改后的 YAML 和训练源码树外的新目录。按实际分配设置 `ASCEND_RT_VISIBLE_DEVICES`。每次调用前检查设备是否仍归自己使用。`--trust-python` 会以当前权限运行审阅过的 Pass，使用可信、隔离的作业。

```bash
runner=(python -m examples.hyperinfrarsi.dsv41.experiment --hp "$HP_ROOT" --config "$CONFIG" --out "$OUT")
"${runner[@]}" --stage baseline
"${runner[@]}" --stage profile
python -m graph_rsi inspect --prof "$OUT/profile/sampling/profile/rank_0" --out "$OUT/inspection"

pass=examples/hyperinfrarsi/dsv41/spread_zero.py
"${runner[@]}" --stage preflight --pass-py "$pass" --trust-python
"${runner[@]}" --stage A1 --pass-py "$pass" --trust-python
```

检查每个阶段结果再决定是否继续。将最后一行的 `A1` 依次替换为 `B1 B2 A2 A3 B3 B4 A4`。保持同一份源码。每次只启动一个阶段，已有目录不会覆盖。初筛其他 Python 候选可换 `--pass-py`，按摘要分目录。FSDP 预取使用独立的编译选项对照。正式复测不混入该选项。

```bash
python -m examples.hyperinfrarsi.dsv41.verify --root "$OUT" --pass-py "$pass" > "$OUT/verification.json"
"${runner[@]}" --stage profile-pass --pass-py "$pass" --trust-python
```

验收程序只读取记录与源码摘要，不运行 Pass。退出码 0 表示两组通过，1 表示收益或显存未过线，2 表示证据或数值异常。最后一步单独采样用于解释瓶颈。本次正式运行先用相同 worker 和 torchrun 参数逐次启动，随后将命令封装为分步工具。用真实记录回放了阶段检查，并用该入口完成优化后采样。原始采样和训练数据保留在实验环境。

**给下一轮的经验**　先分解查表耗时对应的形状，检查是否存在哨兵索引聚集，再用不同分布做对照。仅当受影响的查表在整体耗时中占比可观时，才值得支付扩表和重映射开销。没有重复热点、索引较短、布局变化或不同硬件时应重新验证。128 是这次实测的副本数量，尚未验证全局最优。
