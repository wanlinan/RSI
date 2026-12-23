# HyperParallel Graph RSI

Graph RSI 用 **Lead 和 Reviewer 两个 Agent** 优化 HyperParallel 的前向、反向联合 FX 图。当前支持裁剪版 DeepSeek V4.1（DSV4.1）在单机八张昇腾 NPU 上的训练。目标是缩短最慢卡决定的整网稳态步时，同时保持训练数值等价并控制显存增长。

- [Lead](graph_rsi/agents/skills/npu/lead.md) 读取源码、图和采样数据，追踪等待的原因，编写一层图改写（Pass），根据实测结果修订方案。
- [Reviewer](graph_rsi/agents/skills/npu/reviewer.md) 在独立会话里核对源码依据、整组通信、训练语义和风险，批准送测或给出退回理由。
- [Python 控制器](graph_rsi/controller.py) 管理预算、设备和版本。只有它能发起正式训练并依据复验结果更新最优版本。

仓库共 **67 个 Git 跟踪文件**，包括 63 个 Python 实现文件（含包入口）、2 个角色指令文件，以及根目录的 `README.md` 和 `.gitignore`。可直接跳到[使用方式](#使用方式)或[逐文件索引](#逐文件索引)。

## 一轮优化怎么跑

```mermaid
flowchart TD
    A[测量原图，重测可继承的最优版本] --> B[采集当前父版的联合图与八卡性能数据]
    B --> C[Lead 定位瓶颈，提出一层 Pass]
    C --> D{Reviewer 独立审查}
    D -->|退回| C
    D -->|批准| E[控制器回放并检查整组命中]
    E -->|检查失败| C
    E -->|检查通过| F[可选三层预筛，再做四层正式初筛]
    F -->|初筛通过| G{两组 ABBA 复验}
    F -->|未通过| H[保留父版，反馈原因]
    G -->|未通过| H
    G -->|通过| I[保存新父版和验收证据]
    I --> J{调度器决定下一步}
    H --> J
    J -->|父版已变| B
    J -->|继续改进同一父版| C
    J -->|结束| K[输出结果]
```

**父版**是本轮开始时保留的图和 Pass 链，第一轮可以从原图启动。Lead 通过 `strategy_map` 查找跨层、前反向与重算中的通信，用 `wait_chain` 追踪跨组等待，并结合 `hp_source` 核对训练所用的源码。对于 FSDP 梯度归约或 EP 专家分发等联合改写，控制器检查声明的全部成员、依赖与通信顺序。

| 环节 | 判断依据 |
| --- | --- |
| 可选预筛 | 本地常驻 Lead 已有实测父版时，可以选择 `screen="three_layer"`。八卡运行 3 层、12 步，前 4 步预热，保留首个压缩注意力层。预筛结果单独保存，不计入正式试验次数，也不能晋级。 |
| 正式初筛 | 四层整网关闭性能采样，检查图接口、布局、幂等性及逐卡训练数值。启用候选分析且有实测父版时，本地常驻流程还会在候选前后各测一次父版。A1 → B → A2 用于诊断漂移，初筛仍以已记录的父版为对照。 |
| 数值与显存 | 正式计时每次训练 30 步，前 8 步参与数值检查但不计入稳态步时。逐卡核对输入、有效 token 数、loss、梯度范数及抽样参数，绝对容差 `1e-5`、相对容差 `1e-4`。逐卡核对已分配和预留显存峰值，相对对照及原图的增幅均不得超过 3% 和 1024 MiB 两项上限。 |
| 晋级 | 初筛为 `keep` 后，进行两组 A → B → B → A，A 为父版，B 为候选。两组稳态步时降幅都必须超过 `--min-gain`（默认 `0.003`，即 0.3%）及两组对照的波动，且相对原图的累计收益为正。含编译的总耗时仅作诊断。只有 `accepted` 才更新最优版本。 |

## 使用方式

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
| HyperParallel | 使用独立的 [HyperParallel 源码](https://github.com/mindspore-ai/hyper-parallel/tree/07350f73d2a5c4b53262013b3c50b3f6af48f0d9)，固定提交 `07350f73d2a5c4b53262013b3c50b3f6af48f0d9`，保持 Python 源码未修改。 |
| 训练配方 | 在上游仓库外创建可写的绝对路径，放置可信的 `env.sh` 和 `config.yaml`。`env.sh` 要加载 CANN、导出 `HP_ROOT`，并让 `python` 能导入 PyYAML、PyTorch、torch-npu、transformers、torchdata 及 HyperParallel 的依赖。 |
| 模型与数据 | 以上游 `hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml` 为模板，按其说明准备裁剪模型配置、Engram 资产、tokenizer 和含 `text` 字段的 JSONL。将模型、资产、分词器、数据和缓存路径改为容器内绝对路径。 |
| 训练约束 | 使用 4 层、16 个路由专家、30 步、序列长度 2304、TP 2、EP 2、FSDP 分片 4、全局批量 8、微批量 1、随机种子 42。开启联合图、Muon 和完整激活重计算。具体字段见 [recipe()](graph_rsi/backends/npu/experiment.py)。 |
| 模型后端 | 在控制器所在环境安装并登录 Codex CLI，或设置 `OPENAI_API_KEY` 和 `OPENAI_MODEL`，把下方的 `--backend codex` 改成 `--backend openai`。可用 `--model` 指定模型，用 `GRAPH_RSI_LEAD_MODEL` 和 `GRAPH_RSI_REVIEWER_MODEL` 分别覆盖两个角色。 |
| 本地性能分析 | 使用 `prof_python` 时，Linux 控制器需要 `libseccomp.so.2`。该工具在受限子进程里读取选定的 1 至 32 个采样文件。 |

**执行边界**　模型会收到选定的源码片段、图和采样摘要，在线请求会消耗模型额度。生成的 Python 以训练账号权限执行。请只在可信、隔离且允许发送这些数据的作业中使用，静态检查无法提供进程隔离。

### 在训练容器里启动

以下使用 Codex 常驻 Lead。它 在同一会话中反复取证和送审，Reviewer 独立审查。使用 `--backend openai` 时，由控制器按阶段调用两个角色。将示例配方路径和设备号换成实际分配值。`--out` 必须指向新目录。请记下打印出的 `RUN`，方便续跑。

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

- `--autonomous-pass` 要求 Lead 查询当前 HyperParallel 源码、引用读过的行，再调用已核对的上游 Pass 或独立实现 `rewrite(gm)`。它会自动开启候选分析。只想增加候选采样可单独用 `--profile-candidates`。
- `--profile-memory` 在独立采样时记录显存。可加 `--investigate-accuracy` 让 Lead 在数值不一致时定位原因，`--accuracy-steps` 限制每次诊断的操作次数，`--accuracy-skills` 指定可复用的定位方法目录。
- 本例最多提交 6 个候选，目标是获得 3 次有效计时，总预算 2 小时。设备阻塞、时间不足或连续失败可能提前结束。`--target-speedup` 默认 1.02，用于判断是否达标。
- 控制器在容器外时，将 `--executor local` 换为 `--executor ssh --npu my-host --container my-train`。SSH 别名需支持非交互登录，并能在目标主机执行 `docker exec`。`--recipe` 仍指容器内路径。
- 再开一轮独立实验时更换 `--out`，复用可信的 `--memory`。环境和配置匹配时会重测历史最优组合。用全新的经验库可从原图开始。

也可以使用 `lead` 入口新建同样的双 Agent 任务。它固定使用 Codex，用 `--continuous` 开启持续优化，用 `--max-trials` 设置候选上限。与上面的启动命令任选其一。

```bash
python3 -m graph_rsi lead --continuous --executor local \
  --devices "$DEVICES" --recipe "$RECIPE" --out "$RUN" \
  --trust-python --autonomous-pass --profile-memory \
  --max-trials 6 --measured-trials 3 --budget-s 7200 --wait-devices-s 90
```

### 续跑和读结果

中断后，使用原执行方式、原输出目录和原设备环境。新终端中先把 `RUN` 设回原值。续跑保留原截止时间，先查询未完成任务，避免重复送测。Codex 从本任务的 `events.jsonl` 恢复 Lead 会话。若需继续数值诊断，续跑时也加上相应的精度选项。

```bash
python3 -m graph_rsi api-multi --backend codex --executor local \
  --write-pass --trust-python --resume --out "$RUN"
```

用 `lead` 创建的任务也可以通过 `python3 -m graph_rsi lead --trust-python --resume --out "$RUN"` 恢复。

| 在 `$RUN` 下查看 | 能回答的问题 |
| --- | --- |
| `summary.json` | 是否达标、为什么停止、有效计时和晋级各有几次。退出码 `0` 表示已达标，`1` 表示已有有效结果但未达标，`2` 表示运行失败、阻塞、暂停或缺少有效测量。 |
| `mission.json`、`campaign.json` | 设备、预算和经验库如何绑定，哪个候选正在执行，每次初筛和复验如何裁决。 |
| `<实验编号>.py`、`<实验编号>.json` | 记录候选的完整 Pass 链与对应回执。复验通过的版本还会写入经验库。 |
| `api-*/sessions/lead/`、`api-*/sessions/reviewer/` | 两个角色分别看到了什么证据，提交了什么方案或审查意见。调用序号和实验编号分别计数。 |
| `screens/three-layer/` | 哪些候选经过三层预筛、命中了哪些成员，以及预筛是否值得进入正式初筛。 |
| `candidate-diagnosis-*.json`、`overlap-report.md` | 启用候选分析时，对比父版和候选的通信等待、显存与实际步时。原始训练日志和采样留在训练配方目录下的 `lead-<运行标识>/`。 |

## 逐文件索引

索引按目录列出全部跟踪文件。点击文件名可查看源码。角色指令由 `Team` 加载，内部模块由控制器或训练进程导入。文件数可用 `git ls-files | wc -l` 复核，运行产物不计入。

**读代码的顺序**　从 [命令入口](graph_rsi/main.py) 和 [控制器](graph_rsi/controller.py) 开始，沿 [常驻 Lead](graph_rsi/agents/persistent.py) 查看送审流程，再看 [状态与回执](graph_rsi/experiment/session.py)、[每卡训练](graph_rsi/backends/npu/worker.py) 和 [双 ABBA 验收](graph_rsi/backends/npu/verify.py)。训练、角色调用和受限分析分别在独立进程中执行。

### 入口与控制器（7）

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`README.md`](README.md) | 说明架构、运行环境、命令和文件分工 | 首次使用从这里开始 |
| [`.gitignore`](.gitignore) | 排除本地环境、缓存、日志和实验输出 | 将新实验写在 `runs/` 下，提交前检查 `git status` |
| [`graph_rsi/__init__.py`](graph_rsi/__init__.py) | 声明 Graph RSI Python 包 | 从仓库根目录导入 `graph_rsi` |
| [`graph_rsi/__main__.py`](graph_rsi/__main__.py) | 接收 Python 模块启动请求 | 执行 `python3 -m graph_rsi` |
| [`graph_rsi/main.py`](graph_rsi/main.py) | 解析参数、绑定设备、创建或恢复任务并设置退出码 | `cli()` 统一处理 `api-multi` 和 `lead`，`run_pair()` 启动双 Agent |
| [`graph_rsi/controller.py`](graph_rsi/controller.py) | 协调 Lead 提案、独立审查、复验和复盘 | 从 `Controller.run()` 跟踪一轮决策 |
| [`graph_rsi/comm_pass.py`](graph_rsi/comm_pass.py) | 提供受审的通信改写，支持预取、延迟等待、分桶与梯度提前调度 | `inspect_windows()` 查窗口，非自主模式的 Pass 按固定格式调用 `optimize_communication()` |

### 角色、模型与受限分析（10）　`graph_rsi/agents/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`team.py`](graph_rsi/agents/team.py) | 加载指令，隔离每个角色的历史和用量 | 控制器用 `Team.ask()` 发起一次决策 |
| [`client.py`](graph_rsi/agents/client.py) | 管理角色的 MCP 通道、截止时间与 Responses API 请求 | `turn()` 协调读写，`--backend openai` 选择 `Responses` |
| [`codex_backend.py`](graph_rsi/agents/codex_backend.py) | 启动 Codex、恢复该任务的 Lead 会话，统计请求用量 | `start/stop` 管理常驻会话，`Codex.decide()` 处理单轮决策 |
| [`server.py`](graph_rsi/agents/server.py) | 为一个角色的一轮调用限定可读证据和提交字段 | `client.channel()` 拉起子进程，`RoleServer` 检查调用顺序 |
| [`persistent.py`](graph_rsi/agents/persistent.py) | 维持 Lead 在整个优化任务中的状态，校验每次送审的凭据和范围 | `run()` 把 `Research` 连接到控制器 |
| [`lead_mcp.py`](graph_rsi/agents/lead_mcp.py) | 为常驻和单轮 Lead 绑定 MCP 工具、任务权限和证据范围 | `loopback()` 提供本机服务，`configure()` 配置单轮只读查询 |
| [`lead_prof.py`](graph_rsi/agents/lead_prof.py) | 读取绑定的采样摘要、单卡 CSV 和 Trace，按需交给受限进程分析 | `query/csv_query` 取数，`wait_chain()` 追踪等待，`analyze()` 执行 `prof_python` |
| [`prof_worker.py`](graph_rsi/agents/prof_worker.py) | 在 Linux 子进程中限制系统调用、CPU 时间、内存和输出 | 由 `prof_python.py` 启动，分析脚本用 `rows()` 或 `events()` 读取数据 |
| [`accuracy.py`](graph_rsi/agents/accuracy.py) | Lead 定位数值异常，评估定位方法，通过独立修复回执后再保存复用 | 启用 `--investigate-accuracy` 后调用 `Accuracy.device()`，用 `--accuracy-skills` 指定方法库 |
| [`accuracy_worker.py`](graph_rsi/agents/accuracy_worker.py) | 仅解释允许的数值表达式，限制定位方法能访问的数据和操作 | 由 `accuracy.run()` 拉起，`Program.score()` 计算每条样本的异常分数 |

### 角色指令（2）　`graph_rsi/agents/skills/npu/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`lead.md`](graph_rsi/agents/skills/npu/lead.md) | 规定 Lead 如何定位整网瓶颈、设计联合改写并利用反证 | `Team` 创建 Lead 时加载，提交 Pass 前按此核对证据 |
| [`reviewer.md`](graph_rsi/agents/skills/npu/reviewer.md) | 规定独立审查的数值、依赖、通信与显存检查项 | Reviewer 送测前给出 `approve` 或 `reject` 及理由 |

### 实验与裁决（8）　`graph_rsi/experiment/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`session.py`](graph_rsi/experiment/session.py) | 维护任务配置、状态锁、待执行请求和归档 | `prepare()` 建任务，控制器用 `DeviceTools.call()` 读写状态 |
| [`scheduler.py`](graph_rsi/experiment/scheduler.py) | 根据回执、父版和剩余预算决定下一步 | `status()` 返回动作，`proposal()` 组装候选，`promote()` 更新父版 |
| [`judge.py`](graph_rsi/experiment/judge.py) | 定义训练配置，核对逐步数值、稳态步时和显存，并汇总逐卡压力 | `baseline()` 和 `DEFAULT` 定义基线，`evaluate/memory_check` 做验收，`pressure()` 生成诊断 |
| [`profiling.py`](graph_rsi/experiment/profiling.py) | 把采样、FX 图、诊断和调度回放关联到指定父版 | `inspect()` 读当前图，`call()` 处理分析请求 |
| [`overlap_report.py`](graph_rsi/experiment/overlap_report.py) | 汇总候选的通信掩盖率、步时与裁决 | 归档时自动导出，可用 `python3 -m graph_rsi.experiment.overlap_report "$RUN"` 重建 |
| [`records.py`](graph_rsi/experiment/records.py) | 共用的文件锁、原子写入、源码校验与对照波动计算 | `exclusive()` 保护状态变更，`load/save` 读写 JSON，`read_source()` 校验 Pass |
| [`critical_path.py`](graph_rsi/experiment/critical_path.py) | 比较父版与候选的慢卡、关键等待和跨组传播，供诊断使用 | `brief()` 返回摘要，`read()` 核对已保存的详细证据 |
| [`candidates.py`](graph_rsi/experiment/candidates.py) | 绑定父版与候选的计时和采样，保存诊断并防止证据被替换 | `build()` 生成对比，`status()` 安排诊断，`verify()` 复核记录 |

### 经验与继承（2）　`graph_rsi/memory/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`refinement.py`](graph_rsi/memory/refinement.py) | 按父版、实验回执和反证选择可修改的失败层 | 用 `select()` 查本次候选，`seed()` 查匹配的历史任务 |
| [`bank.py`](graph_rsi/memory/bank.py) | 按设备与配置保存经验和最优 Pass 链，复核双 ABBA 回执并防止并发覆盖 | `history/search` 检索经验，`commit()` 记录复盘，`load_best/save_best` 管理最优版本 |

### 昇腾八卡执行（12）　`graph_rsi/backends/npu/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`transport.py`](graph_rsi/backends/npu/transport.py) | 统一设备绑定、代码部署、本地进程与 SSH 请求，处理断线和空闲等待 | `bind()` 选择执行方式，`deploy()` 部署，`rpc()` 发送请求或查询回执 |
| [`remote.py`](graph_rsi/backends/npu/remote.py) | 核验代码与资源摘要，管理设备锁、任务票据和后台进程 | 两种执行方式都用该模块接收请求 |
| [`ascend.py`](graph_rsi/backends/npu/ascend.py) | 解析设备占用、检查训练环境、管理进程组与超时 | `available/check` 检查八卡分配，`_run()` 运行受时限约束的命令 |
| [`job.py`](graph_rsi/backends/npu/job.py) | 执行基线、采样、初筛与复验阶段，生成结构化回执 | 设备进程持锁后调用 `run()` |
| [`experiment.py`](graph_rsi/backends/npu/experiment.py) | 核对上游版本和配方，生成本阶段配置，统一启动八卡训练 | `environment/recipe` 预检，`launch()` 供正式训练和三层预筛共用 |
| [`worker.py`](graph_rsi/backends/npu/worker.py) | 每卡执行训练，挂接联合图与逐步观测，分别处理基线、改图和 ABBA 对照 | 由 `torchrun` 启动，`RSI_WORKER_MODE` 选择 `baseline`、`pass` 或 `compare` |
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
| [`research.py`](graph_rsi/tools/research.py) | 管理 Lead 自主编写 Pass 时的源码查询，核对源码引用与 Pass 来源 | `investigate()` 收集证据，`verify()` 在送测和恢复时检查 |

### 图改写与审查（10）　`graph_rsi/tools/graph/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`evidence.py`](graph_rsi/tools/graph/evidence.py) | 在联合图下沉前记录结构摘要与审计信息，按需导出实际执行的 FX 图 | `ProfilePass` 挂入编译流程，`graph_summary()` 提取算子、依赖边和形状 |
| [`review.py`](graph_rsi/tools/graph/review.py) | 审查导入、FX 操作和上游调用，按原始源码打包与验证多层 Pass | `review/review_authored` 做静态检查，`pack/unpack` 组装和还原 Pass 链 |
| [`codepass.py`](graph_rsi/tools/graph/codepass.py) | 实际改图并检查接口、元数据、调度与幂等性 | `transform(gm, sources)` 在初筛中逐层核验 |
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
