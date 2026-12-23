# DSV4.1 八卡持续优化实验报告 · 第 1 至 20 轮

2026 年 12 月 22 日至 23 日，任务 `dsv41-pair-20261222-8to15-20r-02` 完成 20 轮有效初筛。**没有新候选通过全部验收，保留继承版 `t01-0c5dd18e`，稳态步时 1526.247 ms。**

| 对照 | 稳态 ms/步 | 相对原图 | 相对继承版 | 结果 |
| --- | ---: | ---: | ---: | --- |
| 原图 `t00-c8ad0406` | 1693.774 | — | — | 本批实测 |
| 继承版 `t01-0c5dd18e` | 1526.247 | +9.891% | 基准 | 本批重测后保留 |
| 第 5 轮 `t08-dbde0feb` | 1516.742 | +10.452% | +0.623% | 初筛最快，第二组复验落选 |

原图到继承版的 **9.891%** 来自此前已验收的两个 Pass。本批新增晋级收益为 **0%**。16 轮初筛收益不足，3 轮预留显存超限，1 轮通过初筛后复验落选。没有候选因精度落选。

[逐轮数据 CSV](rounds.csv) · [两组 ABBA 数据](verification.csv) · [通信计算重叠明细](overlap.md) · [20 份送测源码](passes/) · [代码版本对照表](versions.csv)

## 任务和验收口径

- **训练配置**　DSV4.1 Flash 四层缩小配置，8 张 Ascend NPU，TP 2、EP 2、FSDP 4，沿用未绑核基线。四层指模型层数。继承的两层 Pass 依次为 [spread_zero](../../../examples/hyperinfrarsi/dsv41/agent_spread.py) 和 [mask_select](../../../examples/hyperinfrarsi/dsv41/agent_mask_select_t05.py)。每轮在同一继承版上新增一个候选 Pass。
- **计时**　每次无 Prof 运行 30 步，去掉前 8 步。对第 9 至 30 步逐步取八卡中的最大耗时，再取这 22 个值的中位数。收益按 `(父版步时 − 候选步时) / 父版步时` 计算，正数表示更快。编译耗时和单独采集的 Prof 用于诊断。
- **初筛与复验**　本批要求初筛收益严格超过 0.3%，即每步需节省超过 4.579 ms。正式复验执行两组独立 ABBA，两组收益均须超过 0.3% 与两组父版波动中的最大值。另查图变换命中、精度和显存。参见 [NPU 复验实现](../../../graph_rsi/backends/npu/verify.py) 和 [逐卡检查](../../../graph_rsi/experiment/judge.py)。
- **轮次**　原图、继承版重测、父版采样和复验单独记账。`t03-b5e99e42` 未产生图改动，因此重叠明细中的 21 个候选只有 20 个进入下表。`t09-49fcdc31` 是第 5 轮的复验。第 11 至 20 轮均登记为探索性实验，沿用相同门槛。

## 逐轮结果

点击回执编号可查看该轮新增的 Pass。CSV 中 `screen` 只表示初筛结论，`promoted` 表示最终是否晋级。`_pct` 字段以百分数记录，空白表示未测或未登记。

| 轮次 | 回执及源码 | 类别 | 优化方向 | 初筛 ms/步 | 相对继承版 | 最终结论 |
| ---: | --- | --- | --- | ---: | ---: | --- |
| 1 | [t04-f6353720](passes/01-t04-f6353720.py.txt) | AllGather | `advance_gather_19` | 1530.037 | -0.248% | 稳态收益不足 |
| 2 | [t05-192cefa3](passes/02-t05-192cefa3.py.txt) | AllGather | `advance_gather_56` | 1524.826 | +0.093% | 稳态收益不足 |
| 3 | [t06-19b5ef40](passes/03-t06-19b5ef40.py.txt) | AllGather | `advance_gather_89` | 1529.342 | -0.203% | 稳态收益不足 |
| 4 | [t07-97f97fff](passes/04-t07-97f97fff.py.txt) | AllGather | `advance_gather_58` | 1539.080 | -0.841% | 稳态收益不足 |
| 5 | [t08-dbde0feb](passes/05-t08-dbde0feb.py.txt) | 梯度归约 | `grad_ready_256_1` | 1516.742 | +0.623% | 第二组 ABBA 收益不足 |
| 6 | [t10-60f8a29c](passes/06-t10-60f8a29c.py.txt) | 其他换序 | `delay_backward_reduces` | 1533.540 | -0.478% | 稳态收益不足 |
| 7 | [t11-68d32819](passes/07-t11-68d32819.py.txt) | AllGather | `advance_four_oa_audited` | 1536.946 | -0.701% | 稳态收益不足 |
| 8 | [t12-948933fb](passes/08-t12-948933fb.py.txt) | 其他换序 | `delay_six_mask_waits` | 1543.767 | -1.148% | 稳态收益不足 |
| 9 | [t13-409882e8](passes/09-t13-409882e8.py.txt) | AllGather | `advance_four_qa_gathers` | 1533.107 | -0.449% | 稳态收益不足 |
| 10 | [t14-6013aa5c](passes/10-t14-6013aa5c.py.txt) | AllGather | `prefetch_expert_down_weights` | 1540.952 | -0.963% | 稳态收益不足 |
| 11 | [t15-4420c08f](passes/11-t15-4420c08f.py.txt) | 其他换序 | `probe_loss_scalar_overlap` | 1541.457 | -0.997% | 稳态收益不足 |
| 12 | [t16-0fbf7a06](passes/12-t16-0fbf7a06.py.txt) | 其他换序 | `probe_forward_scatter_rope_wait` | 1544.637 | -1.205% | 稳态收益不足 |
| 13 | [t17-852ebf3f](passes/13-t17-852ebf3f.py.txt) | AllGather | `probe_backward_gather_window` | 1535.583 | -0.612% | 预留显存超限 |
| 14 | [t18-3156b722](passes/14-t18-3156b722.py.txt) | AllGather | `probe_small_norm_gather` | 1541.249 | -0.983% | 稳态收益不足 |
| 15 | [t19-e36b3ea8](passes/15-t19-e36b3ea8.py.txt) | AllGather | `probe_expert_backward_gather_index` | 1553.081 | -1.758% | 预留显存超限 |
| 16 | [t20-62514b92](passes/16-t20-62514b92.py.txt) | AllGather | `probe_norm_weight_gathers` | 1567.612 | -2.710% | 稳态收益不足 |
| 17 | [t21-986569f1](passes/17-t21-986569f1.py.txt) | AllGather | `probe_qnorm_gathers` | 1544.257 | -1.180% | 稳态收益不足 |
| 18 | [t22-30617167](passes/18-t22-30617167.py.txt) | AllGather | `advance_shared_expert_down_atomic` | 1544.518 | -1.197% | 稳态收益不足 |
| 19 | [t23-9e9b927f](passes/19-t23-9e9b927f.py.txt) | 梯度归约 | `grad_ready_64_depth_one` | 1526.714 | -0.031% | 稳态收益不足 |
| 20 | [t24-1857052e](passes/20-t24-1857052e.py.txt) | 梯度归约 | `grad_ready_16_depth_one` | 1555.779 | -1.935% | 预留显存超限 |

**显存限制**　逐卡检查已分配和预留显存峰值，增幅不能超过 3%，额外用量也不能超过 1,024 MiB。第 13、15 轮在逻辑卡 2 上预留显存各增加 814 MiB（6.155%），第 20 轮在逻辑卡 4 上增加 488 MiB（3.782%）。三次均触发百分比限制。

**精度记录**　20 轮初筛的最大 loss 误差为 1.70504e-06，grad_norm 与抽样值的最大误差均为 0。第 5 轮复验的最大 loss 误差为 1.70737e-06。

## 第 5 轮为什么没有晋级

`grad_ready_256_1` 在 86 个位置提前准备并归约 FSDP 梯度。复验 `t09-49fcdc31` 的每组按父版、候选、候选、父版运行。两组的共同门槛为 0.300%。

| 组 | 父版 ms/步 | 候选 ms/步 | 父版波动 | 稳态收益 | 结论 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 1531.918 | 1521.101 | 0.221% | +0.706% | 通过 |
| 2 | 1525.387 | 1522.931 | 0.172% | +0.161% | 未通过 |

第二组每步仅节省 760.554 ms，距离门槛还差约 -755.98 ms。初筛 `keep` 表示进入复验，最终保留的版本仍是 `t01-0c5dd18e`。

## 第 18 至 20 轮的同期对照

从第 18 轮开始，在候选 B 前后各重跑一次父版 A。同期收益以 A1、A2 的均值为基准，父版波动为两者之差的绝对值除以较快的一次。该对照用来诊断环境漂移。正式初筛一直使用历史父版，前 17 轮没有补做同期对照。

| 轮次 | A1 ms | B ms | A2 ms | 相对历史 | 相对同期 | 父版波动 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 1565.995 | 1544.518 | 1544.336 | -1.197% | +0.685% | 1.402% |
| 19 | 1537.816 | 1526.714 | 1561.514 | -0.031% | +1.481% | 1.541% |
| 20 | 1545.847 | 1555.779 | 1550.937 | -1.935% | -0.477% | 0.329% |

三次对照的父版波动都超过 0.3%，结果均有不确定性。第 19 轮比两侧的同期父版都快，按均值计算快了 1.481%，但比历史父版慢 0.466 ms，因此未进入 ABBA。现有数据无法确认第 19 轮有稳定收益。

## Prof 能解释什么

13 轮尝试 AllGather 换序，4 轮移动其他通信或等待，3 轮调整 FSDP 梯度归约。采样与正式计时分开执行，以下局部时间只用于定位，不能直接相加推算无 Prof 整步收益。

### AllGather 的目标规模

对父版两步八卡采样，逐卡按 FX 逻辑顺序、4 卡通信组、数据类型和载荷匹配。每步两次执行各 202 条，目标集合取本轮实际变化的聚集节点。均值是每卡每步这些目标的事件时长之和再平均，最大值取 16 个卡步中的最大值，单位为毫秒。多层时列出同类参数名。等待和传输均属于通信时间，不能重复累加。

| 轮次 | 参数 | 站点 | 总时长均值 | 总时长最大值 | 等待均值 | 传输均值 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | model.embed_tokens.weight | 1 | 27.014 | 45.703 | 19.347 | 6.942 |
| 2 | input_layernorm.weight | 1 | 1.681 | 4.475 | 1.463 | 0.001 |
| 3 | input_layernorm.weight | 1 | 0.595 | 2.751 | 0.539 | 0.001 |
| 4 | attn_hc.fn | 1 | 0.355 | 0.719 | 0.340 | 0.003 |
| 7 | self_attn.o_a_proj.weight | 4 | 12.126 | 20.741 | 10.502 | 1.432 |
| 9 | self_attn.q_a_proj.weight | 4 | 3.879 | 7.890 | 2.584 | 0.548 |
| 10 | experts.down_proj | 4 | 10.602 | 11.647 | 2.020 | 7.914 |
| 13 | engram.wkv.weight | 1 | 0.577 | 0.756 | 0.100 | 0.424 |
| 14 | attn_hc.fn | 1 | 0.355 | 0.719 | 0.340 | 0.003 |
| 15 | experts.down_proj | 4 | 9.366 | 9.506 | 0.664 | 8.033 |
| 16 | self_attn.kv_norm.weight | 4 | 2.620 | 5.407 | 1.905 | 0.005 |
| 17 | self_attn.q_a_norm.weight | 4 | 3.135 | 5.515 | 2.197 | 0.005 |
| 18 | shared_experts.down_proj.weight | 4 | 1.362 | 3.455 | 0.549 | 0.526 |

9 轮的总时长均值低于 4.58 ms，6 轮连最大值也低于 4.58 ms。这是衡量局部机会大小的依据。通信时长并非可省时间，一部分已经被计算掩盖，一部分取决于对端。下游等待变化可能放大或抵消局部变化，统计不能证明某个方案必然失败。

### 为什么提前归约不一定缩短反向

第 5、19、20 轮都调用 `grad_ready`，深度为 1，单处预算依次为 256、64、16 MiB，实际覆盖 86、82、70 处。预算按各处输入和分片大小筛选，整网同时在途的显存仍要实测。

以 `lm_head` 反向 AllGather 完成、embedding ReduceScatter 开始和 `lm_head` ReduceScatter 完成作为三个固定边界。每卡每步将两段反向相加，再取八卡两个采样步的平均值。

| 版本 | 前段 ms | 归约尾段 ms | 整段 ms | 整段相对父版 ms |
| --- | ---: | ---: | ---: | ---: |
| 父版 | 638.349 | 103.692 | 742.041 | +0.000 |
| 第 5 轮 | 665.399 | 63.569 | 728.968 | -13.074 |
| 第 19 轮 | 668.761 | 88.494 | 757.255 | +15.214 |
| 第 20 轮 | 645.597 | 119.236 | 764.833 | +22.792 |

第 19 轮的归约尾段缩短 15.20 ms，前段却增加 30.41 ms，整段增加 15.21 ms。前段同时包含计算、通信、等待和空隙。仅凭这两步采样无法把增量全部归因于资源竞争。

三轮都提前了同一批 47 处小梯度。以下为每卡每步各组归约事件相对父版的平均变化，单位为毫秒。中等组指单处预算占用大于 1 且不超过 64 MiB 的 35 处，第 20 轮只提前其中 23 处。第 20 轮为保持同组比较，中等组同时统计了 12 处未提前成员。

| 轮次 | 小梯度等待差 | 小梯度暴露差 | 中等组重叠差 | 中等组暴露差 |
| --- | --- | --- | --- | --- |
| 5 | +1.95 | -0.59 | +10.59 | -6.73 |
| 19 | +7.82 | +5.41 | +10.95 | -6.72 |
| 20 | +4.94 | +2.25 | +3.15 | +6.75 |

**后续可验证的假设**　先只提前 35 处中等梯度，再加入 4 处专家下投影，检查小梯度等待和大传输竞争各自的影响。两种子集都没有在本批送测。EP 分块也只做了离线检查。

## 实验版本与追溯

八卡训练端始终固定在 [dd3e2ac](https://github.com/wanlinan/RSI/commit/813ea5d09df45c766191412afc4597d6b4962abe)，HyperParallel 版本为 `07350f73d2a5c4b53262013b3c50b3f6af48f0d9`。本地 Controller 和 Agent 在运行期间有过更新，以下列出主要变化。链接文字使用当时记录的提交号，链接指向 GitHub 上文件树一致的提交。

| 轮次 | 运行期间的主要代码变化 |
| --- | --- |
| 1–4 | [dd3e2ac](https://github.com/wanlinan/RSI/commit/813ea5d09df45c766191412afc4597d6b4962abe)，采用 0.3% 稳态收益门槛 |
| 5–6 | [584198f](https://github.com/wanlinan/RSI/commit/810e8332a167bd24fc4d78c2c248fa57d1119bff)、[c2a07f5](https://github.com/wanlinan/RSI/commit/ddb073a0f9dc0999114eb88683d01d4c633839ca)，加入整组命中和逐梯度审查证据 |
| 7–9 | [128e476](https://github.com/wanlinan/RSI/commit/519e5d901de0b2d28e488128dcb28e67397f4321)、[3bfda21](https://github.com/wanlinan/RSI/commit/e5fd75be51c3f35aae92e760c596e81caafae402)，主 Agent 转入持续会话，保留独立 Reviewer |
| 10 | [9331176](https://github.com/wanlinan/RSI/commit/02a515bc15a04e9cf357bcb8031efda7b7f71dc9)，要求结合整步最慢路径判断收益 |
| 11–12 | [3fc6454](https://github.com/wanlinan/RSI/commit/f980cecba0158679e1629782d009c31803cfe71f)，加入可选的小规模筛选能力，本批继续沿用四层任务 |
| 13–14 | [040d7f4](https://github.com/wanlinan/RSI/commit/dd29b4f3765f0bdb59f554426ebb5e688b062244)，向主 Agent 开放只读 HyperParallel 源码查询 |
| 15–17 | [f0eebe9](https://github.com/wanlinan/RSI/commit/e230eeafce1b145630d0b0d17a231edd22741c60)，提供全网通信分布和按并行策略审查的依据 |
| 18 | [159306b](https://github.com/wanlinan/RSI/commit/9856edfa02eb07cb014e0d6577ae0d3e6b7ee0d5)，增加同期父版对照 |
| 19–20 | [e1d4304](https://github.com/wanlinan/RSI/commit/dc0636910d8435183d38d3cc2289344498ea856a)，沿用持续会话，保留对照中断和不完整计时标记 |

[版本对照表](versions.csv) 包含 18 个原始提交号、GitHub 提交号和 Git 文件树哈希。通过 GitHub 接口重建提交时，逐版核对了文件树、父子关系与合并关系。分支的代码截止第 20 轮，未混入后续试验。仓库中保留了送测源码和汇总数据，未上传原始 Prof、训练数据、机器配置或运行凭据。

### 校验送测源码

继承链的 SHA-256 为 `2c058fa10341e7adb886efe32dd8beaa740faea868e6e7147eafec3a30df8ad0`。在仓库根目录用 Python 执行下面的代码，可将两个继承 Pass 和每轮新增的 Pass 重新打包，核对 20 份训练回执的链哈希。校验使用 Git 中的原始字节，避免本地换行符转换影响结果。

```python
import csv
import hashlib
import subprocess
from graph_rsi.tools.graph.chain import pack

def read(path):
    return subprocess.check_output(["git", "show", f"HEAD:{path}"]).decode("utf-8")

folder = "docs/experiments/dsv41-8npu-20rounds"
parent = [read(f"examples/hyperinfrarsi/dsv41/agent_{name}.py")
          for name in ("spread", "mask_select_t05")]
rows = list(csv.DictReader(read(f"{folder}/rounds.csv").splitlines()))
assert len(rows) == 20
for row in rows:
    chain = pack(parent + [read(f"{folder}/{row['pass_file']}")])
    assert hashlib.sha256(chain).hexdigest() == row["chain_sha256"], row["receipt"]
print("20/20")
```
