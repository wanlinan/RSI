# 让 Agent 自己读源码、选方案和验证

**[在 Linux 训练容器里直接启动](#启动与续跑)**　用 `api-multi --backend codex --executor local --autonomous-pass` 在同一容器里运行控制器和 DSV4.1 八卡训练。Agent 自己判断哪段等待可能拖慢整个训练步，查当前训练版本的源码，决定是否调用 HyperParallel 上游 Pass 或独立实现。两种来源分别记录。禁止选用 RSI 仓库内置的变换和示例。

## 一轮实验怎样推动下一轮

```mermaid
flowchart TD
    A[原图或已复验的父版] --> B[无采样计时，再单独采集八卡 Prof]
    B --> C[主 Agent 对齐卡和步，找等待和关键路径]
    C --> D[主 Agent 提出可证伪假设并选取图节点]
    D --> E[主 Agent 查询 FX 图和本次训练用的 HyperParallel 源码]
    E --> F{模型提交的源码来自哪里}
    F -->|上游| G[核实公开类、配置和源码证据]
    F -->|独立实现| H[检查图改写及其来源]
    G --> I[独立审查，调度类变换另做图回放]
    H --> I
    I -->|有反例| D
    I -->|允许上卡| J[真机数值、命中、计时和逐卡显存检查]
    J --> K[采集有效候选的 Prof，与提交时父版比较]
    K --> L[主 Agent 检验预测和瓶颈转移，达标候选交替复验]
    L --> M[主 Agent 写下证据、失败原因和适用条件]
    M -->|复验通过| A
    M -->|继续修改或换假设，保持父版| D
    M -->|预算耗尽| N[归档结果和经验]
```

八卡 `api-multi` 只设 [Lead](../graph_rsi/agents/skills/npu/lead.md) 和 [Reviewer](../graph_rsi/agents/skills/npu/reviewer.md) 两个角色。Lead 从父版诊断一路负责到写 Pass 和复盘。Reviewer 只能批准送测或否决，收到提案、引用、关键观测与当前实验约束，不能继承 Lead 的会话历史。启用精度调查时也由 Lead 完成。

### 主 Agent 怎样直接查 Prof

一次八卡任务使用一个[持续的 Codex 主会话](../graph_rsi/agents/persistent.py)。拿到初始采样后，主 Agent 用 `observe` 读取当前证据、回执和可提交字段。它可以自己选择看哪些卡、先查源码还是先跑分析，按需用 `evidence` 读取较大字段，用 `experience` 检索同一环境下的成功和失败记录。上图给出一种调查顺序。

主 Agent 用 `record` 保存必要的父版诊断、候选对比和复盘，用一次 `review_pass` 同时送出目标、理由、预测和完整源码。旧格式的 `plan` 和 `propose` 两条记录从这一次提交生成，便于沿用原来的来源核验。Reviewer 在独立会话中核对证据和实现。驳回意见、复验结果和新的采样通过 `observe` 回到原主会话。证据不足时，主 Agent 可在送审前用 `pause` 暂停，任务保留待续状态。

只有控制器能执行实验、验收和写入经验库。审查通过仅允许进入后续检查。原有的图回放、数值、逐卡显存、无采样计时、交替复验及晋级条件继续生效。

| 需要回答的问题 | 工具和范围 |
|---|---|
| 哪些卡和步骤有等待，前序计算有什么差异 | `prof_view` 按视图查当前报告，`prof_query` 对摘要行筛选、分组与排序。 |
| 这些现象对应图上的哪一处 | `prof_graph` 查节点和依赖，`prof_windows` 查通信窗口，`prof_profile` 查算子和核的分页数据。 |
| 两次采样有什么变化 | `prof_compare` 查相邻父版。候选诊断和复盘可用 `prof_candidate` 和 `prof_pressure` 查绑定候选及逐卡压力。 |
| 原始记录是否支持判断 | 容器内 `--executor local` 可用 `prof_csv_files` 查看指定 rank 的 CSV 文件与列名，再用 `prof_csv_query` 查询。仅开放本次已记录的父版和已绑定的候选采样，SSH 或归档起步阶段仍可查报告。 |
| 如何临时写统计、对齐或时间线分析 | 容器内用 `prof_files` 列出每个 rank 的文件和大小，用 `prof_python` 执行自写脚本。 |
| 提案依据的源码是什么 | 自主模式用 `hp_source` 查询训练版本的 HyperParallel 或 FX，每批至多 6 项。用 `read` 读取依据，提交时引用实际文件和行号。核验使用同一父版最近 3 批含有效源码行的查询。 |

例如先查 `sample=parent`、`rank=0`，确认存在 `kernel_details.csv`，再指定该文件，传入以下 `script` 字符串。对其他卡使用相同的条件。每次 CSV 查询最多返回 20 行和 16 KiB。并发核的累计耗时不能直接作为可节省的整步时间。

```json
{"group_by":"Type","agg":"sum","field":"Duration(us)","sort":"-value","limit":10}
```

### 用 Python 分析原始 Prof

在 Linux 容器内使用 `--executor local`。主 Agent 从 `prof_files` 选择 1 至 32 个已绑定的输入。下面的 `inputs` 选择父版两张卡上的同名文件，`source` 是主 Agent 编写的 Python 源码。输出会回到同一会话，可以继续修改脚本、扩大到八卡或对比候选。

```json
[{"sample":"parent","rank":0,"file":"kernel_details.csv"},{"sample":"parent","rank":1,"file":"kernel_details.csv"}]
```

```python
for rank in (0, 1):
    durations = [float(r["Duration(us)"]) for r in rows(rank) if "allgather" in r["Type"].lower()]
    if durations:
        print(rank, len(durations), statistics.median(durations), max(durations))
```

`rows(i)`、`events(i)` 和 `stream(i)` 的参数是输入列表从 0 开始的下标。用 `events(i)` 流式读取 `trace_view.json`，用 `json.load(stream(i))` 读取较小的 `communication.json` 或 `communication_matrix.json`。核对导出列名和共同训练步后再解释时间差。

[分析进程](../graph_rsi/agents/prof_worker.py)预加载常用标准库，只接收选定文件的只读描述符。禁止打开其他路径、联网或拉起进程。需要 `libseccomp.so.2`，隔离失败时拒绝运行。每次限 512 MiB 地址空间、45 秒 CPU、60 秒总耗时和 32 KiB 输出。分析结果仅作诊断。SSH 模式可以查询报告，OpenAI API 后端沿用分轮查询。

自主模式不向角色发送 RSI 内置变换菜单、旧方案排序或起步源码。候选分析会回到下一轮，允许根据反证修改本任务已提交的候选。失败层不能直接叠加到已接受的版本。跨任务测量摘要只取匹配训练环境和父版、且能核对原始回执的记录。要从原图开始并隔离所有旧代码，使用全新经验库，省略 `--inherit-run`。要延续本次自主实验，后续任务可复用这份独立库。

## 如何确定代码来源

- `authored` 表示模型提交了独立的 FX 图改写。控制器检查从入口能否到达改图逻辑，再由真实图验证是否命中。
- `hyperparallel` 表示直接调用训练版本的上游实现。当前接口限定为定义模块里的公开 GraphPass 子类、无参构造、标准 run 接口及仅含标量常量的 PassConfig。模型必须读到相关的类、方法并引用已读源码。设备检查类来源、配置、图接口、通信组一致性和幂等性。接口不兼容的上游实现不会自动放行。
- 两条路径都检查实际源文件和版本、模型提案、独立审查、提交层及完整链的摘要。控制器拒绝 RSI 内置接口，对照仓内示例检查整层语法树，包括简单的变量改名。这个检查无法证明两段任意程序在语义上不相同。审查和执行记录仍须保留。
- 模型提交的 Python 仅可在可信隔离环境运行。静态检查、回放和数值对照都有边界，不能当作沙箱或完整的等价性证明。

## 启动与续跑

### 第一步，确认训练环境

以下命令在**同一个 Linux 训练容器**里用 Bash 执行。控制器启动一次，八个训练进程由框架拉起。不要用 `torchrun` 启动控制器。

| 先确认 | 具体要求 |
|---|---|
| 资源 | 已分配八张空闲 Ascend NPU，能在容器内运行 `npu-smi info`。按实际分配填写八个不同的物理设备号（当前支持 0 至 15），保留顺序。框架检查占用并加锁，设备分配仍由作业平台负责。 |
| 工具 | 容器里有 Bash、Git 和 [Codex CLI](https://learn.chatgpt.com/docs/codex/cli)，具备访问在线模型的网络条件。控制器的 `python3` 和训练配方的 `python` 都需要 3.10 或更新版本，建议使用同一套 Python 环境。 |
| 训练版本 | 准备一份独立的 [HyperParallel 检出](https://github.com/mindspore-ai/hyper-parallel/tree/07350f73d2a5c4b53262013b3c50b3f6af48f0d9)，提交固定为 `07350f73d2a5c4b53262013b3c50b3f6af48f0d9`，保持 Python 源码未修改。 |
| 训练配方 | 在 HyperParallel 工作区外准备可信且可写的目录，保留足够空间给多轮训练和 Prof。目录里的 `config.yaml` 使用 [DSV4.1 四层八卡配方和资源路径](graph-rsi-dsv41.md#如何复现)。同目录的 `env.sh` 负责加载 CANN、导出 `HP_ROOT` 并使训练用的 `python`、PyYAML、PyTorch、torch-npu、transformers 和 torchdata 可用。 |

配方目录用容器内的绝对路径，只含英文字母、数字、斜杠、点、下划线和短横线，不含 `..` 路径段。框架在每次实验的独立工作目录中通过非交互式 Bash 加载 `env.sh`。脚本内建议使用绝对路径，显式加载训练依赖，不能依赖 `.bashrc` 或交互式输入。切勿把登录凭据写进配方、Git 或日志。

### 第二步，拉代码并登录 Codex

在容器内用自己的独立账户执行。已有仓库可直接进入仓库根目录。已经登录的账户跳过 `codex login --device-auth`。

```bash
git clone https://github.com/wanlinan/RSI.git
cd RSI
python3 --version
codex --version
codex login --device-auth
codex login status
python3 -m graph_rsi api-multi --help
```

按终端提示在自己的浏览器里完成授权。账号或工作区需允许[设备码登录](https://learn.chatgpt.com/docs/auth)，也可使用官方文档中的其他登录方式。`--backend codex` 使用该账户的 CLI 登录状态，无需另设 API Key。登录状态只能说明已配置凭据，模型访问还取决于网络、账号权限和可用额度。

**首次部署可以先验证模型连通性。** 下面的单次请求会使用少量模型额度，不占用 NPU。预期输出 `{'status': 'OK'}`。它只验证 CLI 登录和模型访问，持续会话和 Prof 工具需要在任务中另行核实。

```bash
python3 - <<'PY'
from graph_rsi.agents.codex_backend import Codex

schema = dict(type="object", properties={"status": {"type": "string", "enum": ["OK"]}},
              required=["status"], additionalProperties=False)
print(Codex("lead", None).decide(
    "Return status OK", [], "{}", dict(description="OK", inputSchema=schema),
    dict(input_tokens=0, output_tokens=0, responses=0)))
PY
```

以下检查只验证训练环境的关键依赖，不启动训练。替换示例路径和设备号，保留这两个 Shell 变量供下一步使用。

```bash
DSV41_RECIPE=/path/to/dsv41/recipe
NPU_DEVICES=0,1,2,3,4,5,6,7
(
  set -e
  test -w "$DSV41_RECIPE"
  test -r "$DSV41_RECIPE/config.yaml"
  source "$DSV41_RECIPE/env.sh"
  git -C "$HP_ROOT" rev-parse HEAD
  git -C "$HP_ROOT" status --porcelain -- 'hyper_parallel/*.py'
  python -c 'from importlib.metadata import version; print({p: version(p) for p in ("PyYAML","torch","torch-npu","transformers","torchdata")})'
  npu-smi info
)
```

确认打印的提交与上表相同，源码状态检查没有输出，且所选设备均空闲。配方中的模型、数据、分词器和 Engram 资源还会在启动时检查。

### 第三步，启动双角色优化

以下命令会消耗模型额度和八卡训练资源。角色会收到图和 Prof 摘要、选定的训练源码片段、候选源码及实测反馈。确认这些内容允许发送给模型。`--trust-python` 会以当前用户的权限运行审查后的代码。请使用可信隔离的作业环境。

```bash
RUN="runs/dsv41-$(date +%Y%m%d-%H%M%S)"
echo "$RUN"
python3 -m graph_rsi api-multi --backend codex --executor local \
  --devices "$NPU_DEVICES" --recipe "$DSV41_RECIPE" \
  --write-pass --trust-python --autonomous-pass --profile-memory \
  --memory runs/device-memory --out "$RUN" \
  --max-rounds 6 --measured-trials 3 --budget-s 7200 --wait-devices-s 90
```

- `--backend codex` 使用已登录的 Codex CLI。主 Agent 在一个会话里跨轮工作，Reviewer 每次独立审查。两者禁用子 Agent，并使用 `--ignore-user-config`。模型按 `GRAPH_RSI_LEAD_MODEL` 或 `GRAPH_RSI_REVIEWER_MODEL`、`--model`、CLI 内置默认值的顺序选择。
- `--executor local` 在当前容器内直接运行，不需要 SSH、Docker 命令、`--npu` 或 `--container`。若训练在另一台机器上，保留[远端启动方式](graph-rsi-api-multi.md#接入已有的-npu-实验控制器)。
- `--autonomous-pass` 自动开启候选采样，`--profile-memory` 增加独立采样时的显存跟踪。无采样训练决定验收结果。
- 本例最多提交 6 个候选，目标是拿到 3 次有效计时，总预算 2 小时。设备忙时按 90 秒的等待窗口检查，时间不足、设备阻塞或连续失败都可能提前停止。控制器需要持续运行，断开交互终端前可由作业管理器或 `tmux` 托管进程。

### 第四步，续跑或开启下一次实验

**原任务中断**时，先确认原控制器已经退出。在相同容器和仓库目录下，将 `RUN` 设为上一步打印的原输出目录，再执行以下命令。

```bash
python3 -m graph_rsi api-multi --backend codex --executor local \
  --write-pass --trust-python --out "$RUN" --resume
```

续跑沿用原截止时间、设备、配方、经验库和自主模式。控制器先核对已有回执，若有 `pending` 会查询原任务。保留原用户的 `CODEX_HOME` 和任务内的 `events.jsonl`。存在本任务的会话 ID 时，按该 ID 恢复 Codex 对话。没有可识别的会话 ID 时，主 Agent 从已有实验回执起步。不要删除状态文件或重发同一候选。已关闭的任务不会追加新轮次。

**新任务继承经验**时，重新执行第三步，让 `--out` 指向全新目录，保持 `--memory` 不变。控制器会先测原图，再对匹配的历史最优组合做重测。历史未达标的候选只提供线索。要从原图独立开始，换一个空的 NPU 经验目录。

### Skill 和历史经验存在哪里

[主 Agent](../graph_rsi/agents/skills/npu/lead.md)和 [Reviewer](../graph_rsi/agents/skills/npu/reviewer.md) 的指令文件只在启动时读取，`session.json` 记录其摘要。多轮执行不会改写 Skill。`--memory` 指定可跨任务复用的经验库，默认是 `--out` 同级的 `device-memory` 目录。下面以第三步目录为例。

可选的 `--investigate-accuracy` 另有[精度定位方法库](../graph_rsi/agents/accuracy/library.py)。主 Agent 申请保存后，只有后续修复验证通过、定位脚本重放一致，才会新增独立的 `SKILL.md`、`scripts/score.py` 和 `receipt.json`。默认路径是 `$RUN/api-*/accuracy-skills/`。如需跨任务复用，在每次运行时用 `--accuracy-skills` 指定同一个独立目录。常规 Prof 分析脚本只归档，不自动发布为 Skill。

| 需要保留的目录或文件 | 用途 |
|---|---|
| `$RUN` | 包含任务设置、实验回执、每轮诊断、角色记录和汇总。保留同一父目录下的已归档任务，便于跨任务核对同父版的测量摘要。 |
| `runs/device-memory/graph-rsi-npu-v1/<scope>.json` | 对应环境下的实验经验，包括触发条件、机制、结论、适用边界和关联回执。主 Agent 可按关键词或 `validated`、`negative` 分页查询。 |
| `runs/device-memory/graph-rsi-npu-v1/<scope>.best.json` | 已验收的最优 Pass 组合。新任务按环境匹配、核验并重测。 |
| `$RUN/api-*/sessions/lead/` | `events.jsonl` 记录 CLI 事件，`analysis/` 按序号保存 Python 原文、输入标识和输出。独立审查记录位于同级 `reviewer/`。 |
| `$DSV41_RECIPE/lead-<任务标识>` | 存放执行代码快照、设备任务、训练日志和原始 Prof。续跑需保留该目录、配方和训练资源。 |

**从旧 SSH 控制器迁移**时，在容器中准备好受信任的旧经验库及所需的归档记录。新建任务时将下面两个参数一起追加到第三步的命令，分别填写原任务 `mission.json` 中的 `device.host` 和 `device.container`。

```text
--scope-host "$OLD_HOST" --scope-container "$OLD_CONTAINER"
```

这两个标签只用于匹配实验身份，不发起 SSH 连接。默认标签是当前主机名和 `local`。容器重建后主机名可能变化，可在新任务中显式使用同一对标签。设备顺序、HyperParallel 版本、依赖以及配方和资源摘要仍须匹配。旧组合还要通过自主模式的来源检查。迁移后请新开任务，原 SSH 任务沿用原执行方式续跑。

## 如何读结果

1. 看 `mission.json` 中的 `autonomous`、`continuous.inherited` 和设备版本。继承为空表示原图起跑。看 `api-*/sessions/*/session.json` 的模型配置和实际响应次数。`codex-default` 表示模型由 CLI 选择，文件中没有记录具体型号。审查回执保存在 `api-*/sessions/reviewer`。
2. 看 `authorship-*.json` 里记录的两个角色文件、引用行号和来源。在 `api-*/sessions/lead/*.json` 中，`queries` 记录本次 Codex 工具查询，`view.research_history` 保留写 Pass 时查阅的源码和图，`result.source` 是未经改写的提交文本。`t*.py` 保留实际提交的完整链。审查拒绝记录在 `api-*/rejections.json`。
3. 看 `candidate-evidence-*.json` 中同卡同步的 `cross_rank` 和 `timed`。掩盖率用共同卡步的重叠时间之和除以通信时间之和。还要看未掩盖的绝对时间、慢卡和各步方向。采样有扰动，单次变化只提供线索。
4. 看 `overlap-report.md` 和 `summary.json`。控制器按训练收益、逐卡显存和数值复验保留最优版本。判断是否同时改善通算掩盖，另查同父版的成对采样。缺少采样时不能声称掩盖率提高。可用 `python3 -m graph_rsi.experiment.overlap_report "$RUN"` 重新核对并生成报告。

**怎样判断一次优化是否成功？**

- **计时和显存**。每次计时跑 30 步，取后 22 步逐步最慢卡耗时的中位数，吞吐按整个稳态区间计算。分配和预留显存分别逐卡检查，增幅必须同时满足 3% 和 1024 MiB 两个上限。
- **候选晋级**。通过初筛后做两组 A、B、B、A 交替测试，A 为父版，B 为候选。两组稳态收益都须严格超过最低增益（默认 0.5%）和两组对照波动三者中的最大值，全程耗时也都要缩短。另检查数值、相对原图的累计收益和显存。
- **任务达标**。本次至少有一次晋级，且经复验的累计加速比达到目标（默认 1.02 倍），才会得到 `target_confirmed=true`。示例中的 3 次有效计时是停止条件。即使已测满 3 次，也可能没有候选晋级。剩余时间少于 150 秒不再提案，少于 1200 秒不再启动新的交替复验。

## 常见问题

| 现象 | 先查哪里 |
|---|---|
| 找不到 `codex` 或模型调用失败 | 在启动控制器的同一账户下检查 `codex --version`、`codex login status`、网络和模型权限。训练环境脚本只在设备进程中加载。若 CLI 报工作区连接或刷新授权失败，检查 Shell 和 Codex 配置目录中 `.env` 的代理设置。要独立运行，容器必须能直接访问服务或使用长期可用的代理。不要把账号凭据写入仓库。 |
| 设备忙或被锁定 | 核实设备分配和 `npu-smi info`，检查是否已有实验在运行。不要强行删除锁。 |
| 没有继承最优版本 | 查看 `mission.json` 的 `device.scope`、`memory` 与 `continuous.inherited`，对照两个任务的环境、资源和历史复验记录。 |
| 任务提前停止 | 看 `campaign.json`、`api-*/summary.json` 和已归档任务的 `summary.json`。重点区分提交上限、有效计时目标、超时和设备阻塞。 |

如需只测试本地执行与续跑逻辑，可在仓库根目录运行以下离线测试。

```bash
python3 -m unittest discover -s tests -p test_local_launch.py
python3 -m unittest discover -s tests -p test_npu_local.py
```
