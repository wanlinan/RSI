# HyperParallel Graph RSI

Graph RSI 用三个独立 Agent 优化裁剪版 DeepSeek V4.1（DSV4.1）在单机八张昇腾 NPU 上的训练。目标是缩短由最慢卡决定的整网无 Prof 稳态步时，同时保持训练数值等价并控制显存增长。

| 角色 | 职责和上下文 |
| --- | --- |
| [性能优化 Agent](graph_rsi/agents/skills/npu/optimizer.md) | 独立分析 Prof、FX 和 HyperParallel 源码，查阅当前最优实现及正负经验，自主选题、开发、送测和修订。Codex 版在同一会话中持续研究。 |
| [Reviewer](graph_rsi/agents/skills/npu/reviewer.md) | 每次从空历史开始，围绕本次提交自行查阅源码和性能证据，给出代码检视意见。没有审批权。检视失败也不会取消实验或触发重交。 |
| [Lead](graph_rsi/agents/skills/npu/lead.md) | 每轮对照固定的整网目标、近期实测、优化假设和检视意见判断方向。在陷入重复尝试或局部指标偏离整网收益时纠偏，只输出方向建议。 |

三个角色分别拥有自己的会话、模型调用、日志和指令。只传递上述工作成果，工具记录和私有对话留在各自会话内。只有 [Python 控制器](graph_rsi/controller.py) 可以操作设备、消耗实验预算和更新最优版本。

## 仓库目录

查框架实现从这里开始。查某次运行的候选、日志和 Prof，见[实验输出目录](#从一次实验找到一轮改动)。[逐文件索引](#逐文件索引)列出每个模块的入口。

```text
RSI/
├── README.md
├── .gitignore                       本地运行文件的忽略规则
├── graph_rsi/
│   ├── __main__.py、main.py         命令行入口和任务初始化
│   ├── controller.py                调度三角色、送测和归档
│   ├── comm_pass.py                 通信调度改写
│   ├── agents/                      模型调用、角色隔离和候选冻结
│   │   └── skills/npu/              optimizer.md、reviewer.md、lead.md
│   ├── experiment/                  状态机、验收、轮次索引和报告
│   ├── backends/npu/                八卡训练、采样和双组 ABBA
│   ├── memory/                      设备经验和最优方案继承
│   └── tools/
│       ├── graph/                   FX 改写、源码覆盖和图校验
│       └── profiler/                算子、跨卡等待与关键路径分析
└── tests/                           框架测试
```

**读代码的顺序**　先看[命令入口](graph_rsi/main.py)如何选择执行模式，再看[控制器](graph_rsi/controller.py)如何安排每轮实验。要跟踪本地 Codex 自主开发，读 [direct.py](graph_rsi/agents/direct.py) 和 [worktree.py](graph_rsi/agents/worktree.py)。要跟踪通过 MCP 工具提交候选的常驻会话，读 [persistent.py](graph_rsi/agents/persistent.py)。两条路径都可以继续沿[状态与回执](graph_rsi/experiment/session.py)、[每卡训练](graph_rsi/backends/npu/worker.py)和[双组 ABBA 验收](graph_rsi/backends/npu/verify.py)追踪实验结果。

## 一轮优化怎么跑

```mermaid
flowchart TD
    A[测原图并复测可继承的最优实现] --> B[获取父版 Prof 和 FX]
    B --> D[Lead 根据目标和近期结果给方向建议]
    D --> E[性能优化 Agent 自主分析与开发]
    E --> F{自动检查源码和适用的整组命中}
    F -->|未通过| E
    F -->|通过| G[直接启动验证]
    G --> R[Reviewer 只给代码意见]
    G --> H{初筛和双组 ABBA}
    H -->|通过| I[更新最优版本]
    H -->|未通过| J[保留父版并回传实测与失败源码]
    R --> K[控制器归档检视意见、实测结论和报告引用]
    I --> K
    J --> K
    K -->|父版已变| B
    K -->|继续改进| D
    K -->|达到预算或停止条件| L[归档结果]
```

### 优化报告

Optimizer 在一次提交中只交付一份多行报告。角色记录的 `result.report` 保存原文，框架不做字数截断。Lead 在 `proposal.report` 读取上次提案，Reviewer 在 `report` 读取同一份说明并独立核对冻结代码。开发模式下，Optimizer 在 `brief` 中接收目标、建议和检视意见，可按候选编号查阅 `/records/rounds.json` 中的 `hypothesis.report`。公开索引中每个轮次的 `report` 是本轮 `report.md` 的相对路径。

经验库将 `report_ref` 绑定到对应初筛编号及报告内容摘要。读取历史时只从匹配的任务范围、父版和回执恢复报告。原始任务记录缺失或内容不匹配时不会补造报告。旧版任务和经验保持原格式，可继续读取。

### Linux 三角色终端

在本地训练容器使用 `--backend codex --executor local --autonomous-pass` 时，三个角色均可通过 `linux_shell` 运行 Bash 和 Python，自行读取源码、FX 图和 Prof。每条命令从各自的 `/scratch` 开始。脚本和结果跨轮保留，进程和环境变量不跨命令保留。角色之间只交接提案、检视意见和实验结果，互相看不到对话文件。优化者保留独立会话，Lead 只继承自己的近期意见，Reviewer 每次从空历史开始。

| 角色内路径 | 性能优化者 | Reviewer、Lead |
| --- | --- | --- |
| `/hp/hyper_parallel`、`/pass/pass.py` | 读写 | 只读 |
| `/prof/profile`、`/prof/profiles`、`/prof/candidate-profiles` | 只读 | 只读 |
| `/records`、`/memory`、`/rsi` | 只读 | 只读 |
| `/results.json`、`/references` | 只读 | 不挂载 |
| `/scratch` | 个人读写 | 各自读写 |

容器需支持 mount、PID、IPC 和网络命名空间，安装 util-linux、ACL、Bash、Python 与用户管理工具。管理员首次运行 `python3 -m graph_rsi.agents.role_space provision` 创建 `rsi-optimizer`、`rsi-reviewer`、`rsi-lead` 三个无登录账号和 `rsi-read` 组。控制器在 Linux 端建立私有挂载，切换 UID、清空附加组并禁止提权后执行命令。没有可用身份或挂载权限时停止该调用。终端不挂载 SSH 凭据、其他角色的目录、NPU 设备或控制器状态。配对模式下由 [paired_roles.py](graph_rsi/agents/paired_roles.py) 在当前模型回合中转发命令，角色由 Linux 控制器绑定。工作站只需要调用 `infer`，容器端在调用 CLI 前使用 `install` 绑定二进制输入输出流。

用 `--workspace` 指定容器中由控制器拥有、普通用户有可用磁盘空间的独立目录。默认使用实验目录同级的 `workspaces/<实验名>/`。续跑使用相同路径。开发副本的 `hyper-parallel/hyper_parallel` 和 `.rsi-roles/pass` 归优化账号所有，首次初始化会导入原有的根目录 `pass.py`。此后只提交 `/pass/pass.py` 或开发副本的增量。未晋级的改动可以继续修改，始终相对已验收父版计算差异。Prof 数据按需添加组只读 ACL，历史记录与经验以只读副本发布。

终端隔离覆盖研究和开发命令。正式送测仍遵循 `--trust-python` 的信任约定，候选代码以训练账号权限运行。只在受信任的训练环境中启用。控制器冻结源码、安排训练和归档，策略与验收规则不由角色终端修改。

| 提交类型 | 接口 |
| --- | --- |
| `schedule` | 在 `/pass/pass.py` 写 `rewrite(gm)`，开头注明 `# launches: 节点名1 节点名2`。送测前回放并核对整组覆盖。 |
| `rewrite` | 在 `pass.py` 写幂等的 `rewrite(gm)`，可以直接改整张图，按需用 `# anchor: FX计算节点名` 指明具体计算。 |
| `hp_patch` | 直接改动副本中已跟踪的 HyperParallel 计算模块，可同时改多个文件。控制器自动计算源码差异，按整网绑定与送测。若有 `/pass/pass.py`，默认只送测该文件。首行写 `# include-hp` 可联合送测源码修改。 |
| `runtime` | 顶层 `targets = ('节点名', ...)` 指定一个或多个无副作用、无别名的 ATen 计算节点，`def kernel(...)` 接收原调用参数并返回等价结果。运行时在 ACLGraph 捕获前绑定实现，无需编写 Pass。 |

下面是 `runtime` 的接口示例。实际节点名、签名、数值和性能需要逐项实测。可用接口见 `python_api`，包含 ATen 和已登记的 NPU 融合算子。当前不编译任意原生扩展，也不改共享 HyperParallel 源码。

```python
import torch

targets = ("relu_default",)

def kernel(x):
    return torch.ops.aten.clamp_min.default(x, 0)
```

| 环节 | 判断依据 |
| --- | --- |
| 可选预筛 | 本地常驻性能优化 Agent 已有实测父版时，可以选择 `screen="three_layer"`。八卡运行 3 层、12 步，前 4 步预热，保留首个压缩注意力层。预筛结果单独保存，不计入正式试验次数，也不能晋级。 |
| 正式初筛 | 四层整网关闭性能采样，检查图接口、布局、幂等性及逐卡训练数值。启用候选分析时，本地常驻流程尝试在候选前后各测一次父版，包括尚无晋级方案时的原图。初筛 `gain` 以历史父版为对照。`contemporary_parent` 记录 A1 → B → A2 的同期收益、漂移和不确定性，仅用于诊断。 |
| 数值与显存 | 正式计时每次训练 30 步，前 8 步参与数值检查但不计入稳态步时。逐卡核对输入、有效 token 数、loss、梯度范数及抽样参数，绝对容差 `1e-5`、相对容差 `1e-4`。逐卡核对已分配和预留显存峰值，相对对照及原图的增幅均不得超过 10%，MiB 增量仅作诊断。历史复验沿用候选初筛时的规则，两组 ABBA 必须使用同一套规则。 |
| 晋级 | 初筛为 `keep` 后，进行两组 A → B → B → A，A 为父版，B 为候选。两组稳态步时降幅都必须超过 `--min-gain`（默认 `0.003`，即 0.3%）及两组对照的波动，且相对原图的累计收益为正。含编译的总耗时仅作诊断。只有 `accepted` 才更新最优版本。 |

性能优化 Agent 会看到最近同一父版各次初筛和相应的双组复验结果，包含同期步时、实际门槛和波动。Prof 附带每一步最慢卡的变化，以及两侧各自最慢卡的计算、重叠与暴露时间差。本地八卡 Prof 齐全时，框架还会对比相同算子类型和输入形状的耗时，要求对应卡、对应步骤的调用次数一致，优先展示输入类型改变的组。每组记录逐卡累计耗时的均值、最大值和对应卡号。单算子最慢的卡可能与整步最慢卡不同，并发时间也可能重叠。这些数据用于排查等待和竞争，晋级只看正式回执。

整网初筛结束后若发现数值超差，完整且输入一致的运行会单独提供 `accuracy_diagnostic`。其中的 `observed_ms` 仅供定位性能潜力。按卡列出 loss、梯度范数和参数抽样的首个超差步，能可靠对应时附上参数名。数值失败的计时不参与晋级、父版更新或有效轮数统计。

小网实验由性能优化 Agent 自行决定，只作诊断。图外计算若未改变 FX 图，须在每张卡的第二个预热步执行修改过的源码行，采样和复验须与初筛的模块摘要和命中行一致。正式结论来自八卡整网回执。

远程控制、非自主模式和显式使用 `--investigate-accuracy` 的旧流程仍使用原有接口。

新候选送测前检查 `rewrite(gm)` 的常见接口错误。自主调度回放失败时，能定位的源码行号、第一次或第二次回放以及修复提示会返回给优化 Agent。若指定的实测轮数尚未完成且优化 Agent 申请暂停，Lead 可以结合暂停理由再提供一次建议。仍无安全方案时，流程保留原因并暂停，不自动提交实验。

## 使用方式

新建按时间运行的任务可用 `--until-deadline --budget-s 25200`。持续七小时内自主迭代，不按尝试数、连续落选数、方向数或单次达标停止。剩余时间不足时沿用原有的安全收尾与复验规则。

### 查看启动参数

在仓库根目录用 Python 3.10 或更高版本执行以下命令。查看参数无需模型账户或 NPU。

```bash
python3 -m graph_rsi api-multi --help
python3 -m graph_rsi lead --help
```

### 准备八卡训练环境

| 项目 | 准备工作 |
| --- | --- |
| 设备与系统 | 在已分配八张空闲 Ascend NPU 的 Linux 容器中准备 Bash、Git、Python 3.10+ 和 `npu-smi`。设备号须互不相同，在 0 至 15 之间。控制器只启动一次，由它调用 `torchrun`。 |
| HyperParallel | 使用独立的 [HyperParallel 源码](https://github.com/mindspore-ai/hyper-parallel/tree/692b6f442c46ae008adf9c2b1cfe0553561e2e02)，固定提交 `692b6f442c46ae008adf9c2b1cfe0553561e2e02`，保持 Python 源码未修改。 |
| 训练配方 | 在上游仓库外创建可写的绝对路径，放置可信的 `env.sh` 和 `config.yaml`。`env.sh` 要加载 CANN、导出 `HP_ROOT`，并让 `python` 能导入 PyYAML、PyTorch、torch-npu、transformers、torchdata 及 HyperParallel 的依赖。 |
| 模型与数据 | 以上游 `hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml` 为模板，在 model.config 设置 num_hidden_layers=4、n_routed_experts=16，准备本地模型目录、Engram 资产、tokenizer 和含 `text` 字段的 JSONL。将 model.config_path 指向含 config.json 的模型目录，资产、分词器、数据和缓存使用容器内绝对路径。将 dataset.data_config.max_seq_len 设为 2304。 |
| 训练约束 | 使用 4 层、16 个路由专家、30 步、序列长度 2304、TP 2、EP 2、FSDP 分片 4、全局批量 8、微批量 1、随机种子 42。开启联合图、Muon 和完整激活重计算。具体字段见 [recipe()](graph_rsi/backends/npu/experiment.py)。 |
| 模型后端 | 使用已登录的 Codex CLI，或设置 `OPENAI_API_KEY` 后选 `--backend openai`。三角色默认模型均为 `gpt-6.2-sol`。角色环境变量 `GRAPH_RSI_OPTIMIZER_MODEL`、`GRAPH_RSI_REVIEWER_MODEL`、`GRAPH_RSI_LEAD_MODEL` 优先，其次为 `--model`，Responses 后端还可用 `OPENAI_MODEL`。不自动回退到其他模型。 |
| 本地性能分析 | 使用 `prof_python` 时，Linux 控制器需要 `libseccomp.so.2`。该工具在受限子进程里读取选定的 1 至 32 个采样文件。 |

**执行边界**　模型会收到选定的源码片段、图和采样摘要，在线请求会消耗模型额度。生成的 Python 以训练账号权限执行。请只在可信、隔离且允许发送这些数据的作业中使用，静态检查无法提供进程隔离。

### 在训练容器里启动

以下使用 Codex 常驻性能优化 Agent。使用 `--backend openai` 时，控制器按阶段调用同样的三个角色。将示例配方路径和设备号换成实际分配值。`--out` 必须指向新目录。请记下打印出的 `RUN`，方便续跑。

```bash
codex login status
RECIPE=/path/to/dsv41/recipe
DEVICES=0,1,2,3,4,5,6,7
RUN="runs/dsv41-$(date +%Y%m%d-%H%M%S)"
echo "$RUN"
python3 -m graph_rsi api-multi --backend codex --executor local \
  --devices "$DEVICES" --recipe "$RECIPE" \
  --write-pass --trust-python --autonomous-pass --profile-memory \
  --memory runs/device-memory --out "$RUN" \
  --max-rounds 6 --measured-trials 3 --budget-s 7200 --wait-devices-s 90
```

- `--autonomous-pass` 自动开启候选分析，绑定性能优化 Agent 提交的源码、目标和父版。独立实现可按需阅读源码，明确引用的源码行须可核验。只想增加候选采样可单独用 `--profile-candidates`。
- `--profile-memory` 在独立采样时记录显存。可加 `--investigate-accuracy` 让性能优化 Agent 在数值不一致时定位原因，`--accuracy-steps` 限制每次诊断的操作次数，`--accuracy-skills` 指定可复用的定位方法目录。
- 本例最多提交 6 个候选，目标是获得 3 次有效计时，总预算 2 小时。设备阻塞、时间不足或连续失败可能提前结束。`--target-speedup` 默认 1.02，用于判断是否达标。
- 控制器在容器外时，将 `--executor local` 换为 `--executor ssh --npu my-host --container my-train`。SSH 别名需支持非交互登录，并能在目标主机执行 `docker exec`。`--recipe` 仍指容器内路径。
- 再开一轮独立实验时更换 `--out`，复用可信的 `--memory`。环境和配置匹配时会重测历史最优组合。用全新的经验库可从原图开始。

也可以使用 `lead` 入口新建同样的三 Agent 任务。它固定使用 Codex，用 `--continuous` 开启持续优化，用 `--max-trials` 设置候选上限。与上面的启动命令任选其一。

```bash
python3 -m graph_rsi lead --continuous --executor local \
  --devices "$DEVICES" --recipe "$RECIPE" --out "$RUN" \
  --trust-python --autonomous-pass --profile-memory \
  --max-trials 6 --measured-trials 3 --budget-s 7200 --wait-devices-s 90
```

### 续跑和读结果

中断后，使用原执行方式、原输出目录和原设备环境。新终端中先把 `RUN` 设回原值。续跑保留原截止时间，先查询未完成任务，避免重复送测。直接开发模式只从本任务控制器目录内的 `api-*/sessions/optimizer/linux-*.jsonl` 恢复性能优化会话。旧版 Lead 的对话不会转给新角色。历史最优链、经验和旧版验真凭据仍按原规则校验。若需继续数值诊断，续跑时也加上相应的精度选项。

```bash
python3 -m graph_rsi api-multi --backend codex --executor local \
  --write-pass --trust-python --resume --out "$RUN"
```

用 `lead` 创建的任务也可以通过 `python3 -m graph_rsi lead --trust-python --resume --out "$RUN"` 恢复。

### 从一次实验找到一轮改动

打开 `$RUN/README.md` 查看各轮初筛和复验收益，点击轮次阅读具体原因。程序读取 `$RUN/rounds.json`，其中的路径都以索引所在目录为起点。新任务采用以下布局，只有产生对应数据时才会出现可选文件。

```text
$RUN/
├── README.md                   整体进度、基线和按轮对照表
├── rounds.json                 version 2，含 best、rounds、screens
├── config.yaml                 本机训练配方，按任务中的摘要核验后保存
├── baseline/                   result.json、prof、logs
├── inherited/                  继承复测的 solution.py、result.json 和可用证据
├── rounds/
│   └── 001/
│       ├── report.md           本轮结论、两组复验和相关链接
│       ├── changes.diff        相对父版的源码差异或新增代码层
│       ├── solution.py         送测的完整冻结方案
│       ├── layer.py            多层方案才单列本轮增量
│       ├── result.json         初筛、复验、精度和显存等详细结果
│       ├── agents/             optimizer.md、reviewer.md、lead.md
│       ├── prof                当前候选或晋级版本采样的目录链接
│       └── logs/               preflight、verify 指向原始训练目录
├── best                        指向已晋级轮次或通过复测的 inherited
└── .controller/                续跑、校验、会话和诊断原件
    ├── mission.json            配方、设备、版本与预算
    ├── campaign.json           已完成事件、在途任务和检视记录
    ├── rounds.json             控制器内部索引，供角色只读查询
    ├── t*.json、t*.py          各阶段回执与候选源码
    ├── authorship-*.json       送测代码到优化者原始输出的绑定
    ├── prof-*.json             采样摘要
    ├── candidate-*.json        候选对照证据和诊断
    ├── summary.json            结束状态与最优版本
    ├── overlap-report.md       通算掩盖分析
    └── api-<会话批次>/
        ├── summary.json        本次模型调用汇总
        ├── rejections.json     送测前驳回记录，按需生成
        └── sessions/
            ├── lead/           session.json 和按调用编号保存的 JSON
            ├── optimizer/      同上，result.report 为原始开发报告
            └── reviewer/       同上，result.comments 为检视意见
```

- `best` 使用控制器现有最优链规则。仅初筛通过时不会更新。文件系统不支持符号链接时，按索引的 `best` 定位。Prof 和训练日志仅在本机可用时链接，不复制大文件。
- `changes.diff` 的类型由 `diff_kind` 标识。纯 HyperParallel 改动使用绑定提交的 Git 对象和父版各层还原差异（`hyperparallel`）。FX、联合变更或缺少对应提交时展示完整新增层（`layer`）。所有报告均从冻结记录提取，不执行候选代码。
- `.controller/` 中的 `mission.json`、`campaign.json`、回执、源码、会话、锁及私有索引保留原绑定关系。查询停止原因和退出状态可读 `.controller/summary.json`，通算分析见 `.controller/overlap-report.md`。Agent 继续读取只读的 `/records`，各自的原始会话不共享。恢复时始终传原任务根目录。
- 退出码 `0` 表示达标，`1` 表示已有有效结果但未达标，`2` 表示运行失败、阻塞、暂停或缺少有效测量。

### 训练、开发和经验目录

`--out` 只指定任务记录的根目录。下面三个目录由不同参数控制。`<run>` 取自 `.controller/mission.json` 的 `device.run`，`<sha>` 是完整候选链的摘要，`<scope>` 是 `device.scope`。

```text
$RECIPE/                            --recipe 指定的训练目录
├── config.yaml、env.sh              模型配方与训练环境
└── lead-<run>/
    ├── tickets/<token>/            设备请求、回执及可选的同期父版对照
    └── job/
        ├── baseline/               无采样原图训练
        ├── preflight/<sha>/        候选初筛
        ├── comparisons/<sha>/      A1、B1、B2、A2、A3、B3、B4、A4
        ├── passes/<sha>.py         冻结候选源码
        ├── profile/                原图 Prof 与 FX
        ├── candidate-profiles/<sha>/profile-pass/   候选 Prof
        └── profiles/<sha>/profile-pass/             晋级版 Prof

$WORKSPACE/                         --workspace 指定的独立开发目录
├── hyper-parallel/hyper_parallel/  优化者可写的源码副本
├── results.json、references/       经验、历史结果和参考代码
└── .rsi-roles/
    ├── optimizer/、lead/、reviewer/ 分别挂载为各自的 /scratch
    ├── pass/                       挂载为 /pass
    └── public/                     控制器发布的只读材料

$MEMORY/graph-rsi-npu-v1/           --memory 指定的经验库下的版本目录
├── <scope>.json                    实测经验和报告引用
└── <scope>.best.json               已验收代码链和复验凭据
```

例如，核对第 1 轮的第二组复验时，先读 `rounds/001/result.json` 的 `verify.windows`，再从 `rounds/001/logs/verify/B3/` 打开 `train.log` 和 `rank-0.json` 到 `rank-7.json`。若没有目录链接，按 `<run>` 和该轮 `sha256` 到 `$RECIPE/lead-<run>/job/comparisons/<sha>/B3/` 查找。训练目录在内存盘时，重建容器前需单独保存要保留的原始 Prof 和训练日志。

### 按轮定位代码和实测效果

每次正式提交在 `rounds.json` 的 `rounds` 列表占一条。它在下发、回执、检视、复验和续跑时原子更新。基线、继承复测、Prof 和复验不另计轮次。可选三层预筛单列在 `screens`。静态失败未占用设备，保存在控制器目录内 `api-*/summary.json` 的 `rejections`。

- `layer_source` 直接指向本轮新增的 Python 文件，`parent_source` 和 `source` 分别指向父版与候选完整代码。路径相对任务目录，原图的父版源码为空。
- `hypothesis.report` 保存优化者的完整说明。`review.comments` 保存检视意见。正式结论以 `decision` 和复验回执为准。
- `lead_assessment.text` 是 Lead 根据该轮检视和整网证据给出的独立评价。Lead 在原有方向建议中完成评估。若只剩收尾且还有至少 60 秒，会尝试补评最后一轮。缺少评估时为 `null`。
- `optimizer_handling[]` 按调用顺序记录优化者对该轮检视的处理及理由。每项的 `record` 指向角色输出，`text` 是优化者的说明，`submitted_trial` 只在该次输出与正式送测凭据匹配时指向后续实验。是否有效看对应实验的验收结果。重复提交被驳回时不会被计作新一轮。
- `review_status` 区分已回应、未说明、等待后续尝试、结束时无下一次开发、检视缺失或不可用。旧索引重建后以 `not_recorded` 标识未采集的反馈，不补写模型意见。检视和评价只提供建议，不参与准入、晋级或经验继承。
- `parent_step_ms`、`step_ms`、`saved_ms`、`gain` 描述初筛，正收益表示加快，比例 `0.003` 即 0.3%。缺测值为 `null`。最终看 `decision` 和 `reason`，双组对照详见 `result` 指向的 `result.json` 内的 `verify.windows`。只有 `accepted` 晋级。

### 兼容旧任务和重建报告

旧任务的控制器文件仍在根目录。`--resume`、`--profile-run` 和跨任务经验检索自动识别两种目录。旧任务可以原地重建原版索引，或用 `--publish` 在独立的新目录生成按轮报告。后者保留旧索引和所有旧文件，报告目录不能用于续跑。以下命令都不启动模型或设备。

```bash
# 按原布局重建。新任务也会刷新按轮报告
python3 -m graph_rsi.experiment.rounds "$RUN"

# 另存报告。可选的 --hp 指向含原始提交的 HyperParallel 仓库
python3 -m graph_rsi.experiment.rounds "$RUN" --publish "$REPORT" --hp "$HP_ROOT"
python3 -m unittest discover -s tests
```

## 逐文件索引

索引按目录列出框架源码。点击文件名可查看源码。角色指令由 `Team` 加载，内部模块由控制器或训练进程导入。

**读代码的顺序**　从 [命令入口](graph_rsi/main.py) 和 [控制器](graph_rsi/controller.py) 开始，沿 [常驻性能优化 Agent](graph_rsi/agents/persistent.py) 查看送测流程，再看 [状态与回执](graph_rsi/experiment/session.py)、[每卡训练](graph_rsi/backends/npu/worker.py) 和 [双 ABBA 验收](graph_rsi/backends/npu/verify.py)。训练、角色调用和受限分析分别在独立进程中执行。

### 入口与控制器（7）

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`README.md`](README.md) | 说明架构、运行环境、命令和文件分工 | 首次使用从这里开始 |
| [`.gitignore`](.gitignore) | 排除本地环境、缓存、日志和实验输出 | 将新实验写在 `runs/` 下，提交前检查 `git status` |
| [`graph_rsi/__init__.py`](graph_rsi/__init__.py) | 声明 Graph RSI Python 包 | 从仓库根目录导入 `graph_rsi` |
| [`graph_rsi/__main__.py`](graph_rsi/__main__.py) | 接收 Python 模块启动请求 | 执行 `python3 -m graph_rsi` |
| [`graph_rsi/main.py`](graph_rsi/main.py) | 解析参数、绑定设备、创建或恢复任务并设置退出码 | `cli()` 统一处理 `api-multi` 和 `lead`，`run_team()` 启动三 Agent |
| [`graph_rsi/controller.py`](graph_rsi/controller.py) | 协调方向建议、直接送测、代码检视和复盘 | 从 `Controller.run()` 跟踪一轮决策 |
| [`graph_rsi/comm_pass.py`](graph_rsi/comm_pass.py) | 提供受审的通信改写，支持预取、延迟等待、分桶与梯度提前调度 | `inspect_windows()` 查窗口，非自主模式的 Pass 按固定格式调用 `optimize_communication()` |

### 角色、模型与开发环境（18）　`graph_rsi/agents/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`team.py`](graph_rsi/agents/team.py) | 加载指令，隔离每个角色的历史和用量 | 控制器用 `Team.ask()` 发起一次决策 |
| [`direct.py`](graph_rsi/agents/direct.py) | 在独立工作区启动或恢复 Codex 开发会话，收集本轮修改 | `Direct.submission()` 写入 `results.json` 并调用优化 Agent，`freeze()` 优先读取 `pass.py`，否则提取 HyperParallel 改动 |
| [`worktree.py`](graph_rsi/agents/worktree.py) | 比对独立开发副本与已验收父版，提取本轮源码差异 | `snapshot()` 按固定提交和已验收的修改重建父版，`review_context()` 为 Reviewer 提取相关代码 |
| [`portfolio.py`](graph_rsi/agents/portfolio.py) | 汇总同一父版下的候选，分别列出同期对照和双组 ABBA 的步时变化 | `effects()` 计算节省的毫秒数，`references()` 提供增量源码及可选补丁，供优化 Agent 自行选用 |
| [`observations.py`](graph_rsi/agents/observations.py) | 在直接开发模式下自动归档父版采样、候选表现和实验经验 | `Direct.archive()` 调用 `summarize()` 整理实测事实，不额外调用模型或推断因果 |
| [`paired_roles.py`](graph_rsi/agents/paired_roles.py) | 在工作站与训练容器之间转发角色调用和命令 | `install()` 绑定控制器，`infer()` 执行一次角色请求 |
| [`role_space.py`](graph_rsi/agents/role_space.py) | 管理用户身份、开发副本和只读证据 | `refresh()` 更新公开材料，`mounts()` 给出各角色的挂载范围 |
| [`role_terminal.py`](graph_rsi/agents/role_terminal.py) | 把角色命令交给绑定的执行环境 | `Terminal` 处理 `linux_shell` 请求 |
| [`linux_shell.py`](graph_rsi/agents/linux_shell.py) | 在独立命名空间以角色用户执行命令 | 由 `RoleSpace.execute()` 启动 |
| [`client.py`](graph_rsi/agents/client.py) | 管理角色的 MCP 通道、截止时间与 Responses API 请求 | `turn()` 协调读写，`--backend openai` 选择 `Responses` |
| [`codex_backend.py`](graph_rsi/agents/codex_backend.py) | 启动 Codex、恢复该任务的性能优化会话，统计请求用量 | `start/stop` 管理常驻会话，`Codex.decide()` 处理单轮决策 |
| [`server.py`](graph_rsi/agents/server.py) | 为一个角色的一轮调用限定可读证据和提交字段 | `client.channel()` 拉起子进程，`RoleServer` 检查调用顺序 |
| [`persistent.py`](graph_rsi/agents/persistent.py) | 维持性能优化 Agent 在整个任务中的状态，校验每次送测的凭据和范围 | `run()` 把 `Research` 连接到控制器 |
| [`lead_mcp.py`](graph_rsi/agents/lead_mcp.py) | 为性能优化 Agent 绑定 MCP 工具、任务权限和证据范围 | `loopback()` 提供本机服务，`configure()` 配置单轮只读查询 |
| [`lead_prof.py`](graph_rsi/agents/lead_prof.py) | 读取绑定的采样摘要、单卡 CSV 和 Trace，按需交给受限进程分析 | `query/csv_query` 取数，`wait_chain()` 追踪等待，`analyze()` 执行 `prof_python` |
| [`prof_worker.py`](graph_rsi/agents/prof_worker.py) | 在 Linux 子进程中限制系统调用、CPU 时间、内存和输出 | 由 `lead_prof.py` 的 `_execute()` 启动，分析脚本用 `rows()` 或 `events()` 读取数据 |
| [`accuracy.py`](graph_rsi/agents/accuracy.py) | 性能优化 Agent 定位数值异常，评估定位方法，通过独立修复回执后再保存复用 | 启用 `--investigate-accuracy` 后调用 `Accuracy.device()`，用 `--accuracy-skills` 指定方法库 |
| [`accuracy_worker.py`](graph_rsi/agents/accuracy_worker.py) | 仅解释允许的数值表达式，限制定位方法能访问的数据和操作 | 由 `accuracy.run()` 拉起，`Program.score()` 计算每条样本的异常分数 |

### 角色指令（3）　`graph_rsi/agents/skills/npu/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`optimizer.md`](graph_rsi/agents/skills/npu/optimizer.md) | 分析、选题、实现及失败修订 | 性能优化会话加载 |
| [`reviewer.md`](graph_rsi/agents/skills/npu/reviewer.md) | 代码检视 | 每次独立给出意见 |
| [`lead.md`](graph_rsi/agents/skills/npu/lead.md) | 目标和方向 | 综合各轮结果纠偏 |

### 实验与裁决（12）　`graph_rsi/experiment/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`session.py`](graph_rsi/experiment/session.py) | 维护任务配置、状态锁、待执行请求和归档 | `prepare()` 建任务，控制器用 `DeviceTools.call()` 读写状态 |
| [`scheduler.py`](graph_rsi/experiment/scheduler.py) | 根据回执、父版和剩余预算决定下一步 | `status()` 返回动作，`proposal()` 组装候选，`promote()` 更新父版 |
| [`judge.py`](graph_rsi/experiment/judge.py) | 定义训练配置，核对逐步数值、稳态步时和显存，并汇总逐卡压力 | `baseline()` 和 `DEFAULT` 定义基线，`evaluate/memory_check` 做验收，`pressure()` 生成诊断 |
| [`profiling.py`](graph_rsi/experiment/profiling.py) | 把采样、FX 图、诊断和调度回放关联到指定父版 | `inspect()` 读当前图，`call()` 处理分析请求 |
| [`overlap_report.py`](graph_rsi/experiment/overlap_report.py) | 汇总候选的通信掩盖率、步时与裁决 | 归档时自动导出，可用 `python3 -m graph_rsi.experiment.overlap_report "$RUN"` 重建 |
| [`storage.py`](graph_rsi/experiment/storage.py) | 统一新旧路径、独立工作目录和历史任务发现 | `ledger()`、`create()`、`siblings()` |
| [`publication.py`](graph_rsi/experiment/publication.py) | 生成面向用户的按轮目录、报告和最优链接 | `render()` 从已锁定的记录生成视图 |
| [`rounds.py`](graph_rsi/experiment/rounds.py) | 按候选合并初筛与复验、导出增量代码 | `export()` 根据任务记录重建索引 |
| [`records.py`](graph_rsi/experiment/records.py) | 共用的文件锁、原子写入、源码校验与对照波动计算 | `exclusive()` 保护状态变更，`load/save` 读写 JSON，`read_source()` 校验 Pass |
| [`critical_path.py`](graph_rsi/experiment/critical_path.py) | 比较父版与候选的慢卡、关键等待和跨组传播，供诊断使用 | `brief()` 返回摘要，`read()` 核对已保存的详细证据 |
| [`operator_deltas.py`](graph_rsi/experiment/operator_deltas.py) | 按算子、形状和数据类型对比父版与候选的八卡采样 | `compare()` 在逐卡调用次数一致时比较每步的平均耗时和最大耗时，结果仅供诊断 |
| [`candidates.py`](graph_rsi/experiment/candidates.py) | 绑定父版与候选的计时和采样，保存诊断并防止证据被替换 | `build()` 生成对比，`status()` 安排诊断，`verify()` 复核记录 |

### 经验与继承（2）　`graph_rsi/memory/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`refinement.py`](graph_rsi/memory/refinement.py) | 按父版、实验回执和反证选择可修改的失败层 | 用 `select()` 查本次候选，`seed()` 查匹配的历史任务 |
| [`bank.py`](graph_rsi/memory/bank.py) | 按设备与配置保存经验和最优 Pass 链，复核双 ABBA 回执并防止并发覆盖 | `history/search` 检索经验，`commit()` 记录复盘，`load_best/save_best` 管理最优版本 |

### 昇腾八卡执行（13）　`graph_rsi/backends/npu/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`transport.py`](graph_rsi/backends/npu/transport.py) | 统一设备绑定、代码部署、本地进程与 SSH 请求，处理断线和空闲等待 | `bind()` 选择执行方式，`deploy()` 部署，`rpc()` 发送请求或查询回执 |
| [`remote.py`](graph_rsi/backends/npu/remote.py) | 核验代码与资源摘要，管理设备锁、任务票据和后台进程 | 两种执行方式都用该模块接收请求 |
| [`ascend.py`](graph_rsi/backends/npu/ascend.py) | 解析设备占用、检查训练环境、管理进程组与超时 | `available/check` 检查八卡分配，`_run()` 运行受时限约束的命令 |
| [`job.py`](graph_rsi/backends/npu/job.py) | 执行基线、采样、初筛与复验阶段，生成结构化回执 | 设备进程持锁后调用 `run()` |
| [`experiment.py`](graph_rsi/backends/npu/experiment.py) | 核对上游版本和配方，生成本阶段配置，统一启动八卡训练 | `environment/recipe` 预检，`launch()` 供正式训练和三层预筛共用 |
| [`worker.py`](graph_rsi/backends/npu/worker.py) | 每卡执行训练，挂接联合图与逐步观测，分别处理基线、改图和 ABBA 对照 | 由 `torchrun` 启动，`RSI_WORKER_MODE` 选择 `baseline`、`pass` 或 `compare` |
| [`contract_diagnostic.py`](graph_rsi/backends/npu/contract_diagnostic.py) | 在 HyperParallel 改动未通过图校验时定位接口、输入输出或通信协议差异 | `explain()` 核对两份图签名后报告首处差异，保留原校验结论 |
| [`verify.py`](graph_rsi/backends/npu/verify.py) | 复核两组 ABBA 的来源、数值、稳态收益、噪声和显存，统一验收回执规则 | `verify()` 复验，`valid_acceptance()` 校验回执，离线参数见 `python3 -m graph_rsi.backends.npu.verify --help` |
| [`evidence.py`](graph_rsi/backends/npu/evidence.py) | 按页返回算子、图节点或归类后的失败信息 | 设备端用 `evidence()` 响应只读查询 |
| [`paired_preflight.py`](graph_rsi/backends/npu/paired_preflight.py) | 在本地正式初筛时按 A1、B、A2 顺序测量并标记漂移和中断 | `eligible()` 判断适用性，`contrast()` 计算同一时段的差异 |
| [`screening.py`](graph_rsi/backends/npu/screening.py) | 管理三层预筛部署和独立回执，复用可核验的同一提案结果 | 通过审查后由 `screen()` 发起，`recent()` 查同一父版记录 |
| [`screen_worker.py`](graph_rsi/backends/npu/screen_worker.py) | 在独立目录里对比三层父版和候选，核对八卡命中、数值和显存 | 设备接收预筛请求后调用 `run()` |
| [`affinity.py`](graph_rsi/backends/npu/affinity.py) | 规划互不重叠的 CPU 核，比较同一父版的绑核效果，仅修改当前训练进程 | `diagnose(tools)` 发起独立诊断，`main()` 在各卡应用并复核绑核方案 |

### 证据工具（3）　`graph_rsi/tools/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`instrument.py`](graph_rsi/tools/instrument.py) | 定义工具输入格式和标准输入输出协议 | `tool()` 构造参数约束，`serve()` 为角色提供消息循环 |
| [`hp_reader.py`](graph_rsi/tools/hp_reader.py) | 按指定 Git 版本读取 HyperParallel 的目录与源码 | 设备收到 `hp_source` 请求时调用，支持搜索和按行读取 |
| [`research.py`](graph_rsi/tools/research.py) | 管理性能优化 Agent 的源码查询，核对引用与实现来源 | `investigate()` 收集证据，`verify()` 在送测和恢复时检查 |

### 图改写与审查（11）　`graph_rsi/tools/graph/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`evidence.py`](graph_rsi/tools/graph/evidence.py) | 在联合图下沉前记录结构摘要与审计信息，按需导出实际执行的 FX 图 | `ProfilePass` 挂入编译流程，`graph_summary()` 提取算子、依赖边和形状 |
| [`review.py`](graph_rsi/tools/graph/review.py) | 审查导入、FX 操作和上游调用，按原始源码打包与验证多层 Pass | `review/review_authored` 做静态检查，`pack/unpack` 组装和还原 Pass 链 |
| [`codepass.py`](graph_rsi/tools/graph/codepass.py) | 实际改图并检查接口、元数据、调度与幂等性 | `transform(gm, sources)` 在初筛中逐层核验 |
| [`hp_patch.py`](graph_rsi/tools/graph/hp_patch.py) | 校验 HyperParallel 源码改动，并在各卡训练进程内加载修改后的模块 | `parse()` 读取 `hp_edits`，`prepare()` 按层应用修改，`overlay()` 在内存中加载，保持共享源码不变 |
| [`upstream_guard.py`](graph_rsi/tools/graph/upstream_guard.py) | 核对上游 Pass 的来源、图效果和跨卡通信一致性 | 执行上游调用前后用 `validate()` 和 `verify()` |
| [`window_index.py`](graph_rsi/tools/graph/window_index.py) | 索引父版通信节点和计算邻域，沿依赖追踪可移动范围与限制 | `build/fetch` 建立和核对索引，`neighborhood()` 查邻域，`opportunities()` 查机会 |
| [`overlap.py`](graph_rsi/tools/graph/overlap.py) | 检查改写是否命中声明的目标，比较通信与计算重叠 | `validate_hit()` 校验命中，`compare()` 生成变化摘要 |
| [`grad_overlap.py`](graph_rsi/tools/graph/grad_overlap.py) | 规划梯度就绪后的通信提前量并核对进程组顺序 | `grad_ready` 路径先 `plan()` 再 `apply()` |
| [`parallel_strategy.py`](graph_rsi/tools/graph/parallel_strategy.py) | 建立全图并行策略清单，把提案与成员和实际命中绑定 | `inventory()` 构建策略视图，`select()` 选组，`check_hits()` 检查覆盖 |
| [`fsdp_strategy.py`](graph_rsi/tools/graph/fsdp_strategy.py) | 追踪 FSDP 梯度来源、缩放、补齐和归约，验证整组调度与下游依赖 | `analyze()` 分析策略，`inspect_plan/projections` 审查逐梯度改写 |
| [`ep_strategy.py`](graph_rsi/tools/graph/ep_strategy.py) | 梳理 EP 分发、专家计算与回收路径，核对分块收发计数 | `analyze()` 分析依赖，`plan_chunks()` 计算分块 |

### 性能分析（13）　`graph_rsi/tools/profiler/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`analysis.py`](graph_rsi/tools/profiler/analysis.py) | 汇总多卡采样及 FX 图，可单独比较已有采样 | 执行 `python3 -m graph_rsi.tools.profiler.analysis "$PROFILE_DIR"`，可加 `--causes` |
| [`profile.py`](graph_rsi/tools/profiler/profile.py) | 解析算子与训练步统计，读取只读设备数据库，并按卡、步和形状匹配内核 | `analyze()` 读取导出数据，`rank_db()` 核对卡号，`Signals` 收集计算热点 |
| [`time.py`](graph_rsi/tools/profiler/time.py) | 统一时间单位，计算各步耗时、通信与计算区间及卡间偏差 | `build()` 生成时间线和逐卡视图 |
| [`stream.py`](graph_rsi/tools/profiler/stream.py) | 合并多流区间，计算事件等待与通信、计算的交集 | 时间线分析用 `build()` 解释等待 |
| [`collective.py`](graph_rsi/tools/profiler/collective.py) | 跨卡匹配集合通信，核对成员、等待和可能的跨组上游原因 | `build()` 生成通信组证据，`trace()` 从指定卡和训练步追踪等待链 |
| [`critical.py`](graph_rsi/tools/profiler/critical.py) | 找出每步最慢卡及主流等待中的通信开销 | `build()` 将时间线与卡间偏差关联 |
| [`upstream.py`](graph_rsi/tools/profiler/upstream.py) | 沿等待事件追溯前序算子、通信和主机发起记录 | `build()` 在同一卡的时间轴上查前因 |
| [`cause.py`](graph_rsi/tools/profiler/cause.py) | 对照多卡证据，区分可解释的等待和未解释的间隔 | `explain()` 分析一次采样，`compare()` 核对前后变化 |
| [`fx.py`](graph_rsi/tools/profiler/fx.py) | 提取图依赖、通信发起点、等待点、首个消费者与屏障 | 静态分析用 `build()`，执行时用 `check_schedule()` |
| [`liveness.py`](graph_rsi/tools/profiler/liveness.py) | 估算张量存活区间、别名与释放时机，关联分配记录 | `build()` 分析父版，`compare()` 评估调度变化 |
| [`targets.py`](graph_rsi/tools/profiler/targets.py) | 在事件序列匹配时将 FSDP 通信关联到 FX 位置 | `build()` 生成目标通信的掩盖率和归因证据 |
| [`replay.py`](graph_rsi/tools/profiler/replay.py) | 在 FX 依赖图上预演调度，检查命中和顺序变化 | `replay()` 在送测前执行结构检查，不产生训练计时 |
| [`query.py`](graph_rsi/tools/profiler/query.py) | 按字段筛选、排序和比较性能摘要 | `run()` 查询单份摘要，`compare_profiles()` 合并单卡与跨卡对比 |

## 从已验收版本继续研究

性能优化 Agent 直接操作独立工作副本，可同时改动多个 HyperParallel 计算模块、前反向算法和编译 Pass。角色目录中有 `/pass/pass.py` 时默认只提交该文件。首行写 `# include-hp` 可以同时提交本轮 HyperParallel 源码改动，调度涉及的 `# launches` 放在下一行。两部分作为同一候选一起验收和继承。正式送测始终由控制器在已验收版本上重建，保留原有通信协议、数值、逐卡显存与双组交错对照校验。

工作区 results.json 的 references 列出 当前 HyperParallel 编译 Pass 和相同父版下的候选。source 指向当轮增量代码，diff 是从固定提交与已验收层重建的可选源码补丁。在干净的对应父版副本上可用 git apply --check 检查兼容性。图 Pass 保留原代码。控制器不自动应用、推荐或禁止某个方向。旧方案的表现只适用于当时实测条件。

bracket_saved_ms 是两次父版均值减候选，control_gap_ms 是两次父版之差的绝对值。abba_saved_ms 分别记录每组复验的父版步时减候选步时，正值表示节省。无完整对照时不填造数据。Lead 只看结果摘要并给出建议，Reviewer 独立检视代码。
