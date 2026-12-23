# HyperParallel Graph RSI

Graph RSI 用 **Lead 和 Reviewer 两个 Agent** 优化 HyperParallel 的前向、反向联合 FX 图。当前支持裁剪版 DeepSeek V4.1（DSV4.1）在单机八张昇腾 NPU 上的训练。目标是缩短最慢卡决定的整网稳态步时，同时保持训练数值等价并控制显存增长。

- [Lead](graph_rsi/agents/skills/npu/lead.md) 读取源码、图和采样数据，追踪等待的原因，编写一层图改写（Pass），根据实测结果修订方案。
- [Reviewer](graph_rsi/agents/skills/npu/reviewer.md) 在独立会话里核对源码依据、整组通信、训练语义和风险，批准送测或给出退回理由。
- [Python 控制器](graph_rsi/controller.py) 管理预算、设备和版本。只有它能发起正式训练并依据复验结果更新最优版本。

仓库共 **164 个 Git 跟踪文件**，包括 94 个 Python 实现文件（含包入口）、2 个角色指令文件、66 个测试文件，以及根目录的 `README.md` 和 `.gitignore`。可直接跳到[使用方式](#使用方式)或[逐文件索引](#逐文件索引)。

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
| 数值与显存 | 正式计时每次训练 30 步，前 8 步只参与数值检查。逐卡核对输入、有效 token 数、loss、梯度范数及抽样参数，绝对容差 `1e-5`、相对容差 `1e-4`。逐卡核对已分配和预留显存峰值，相对对照及原图的增幅均不得超过 3% 和 1024 MiB 两项上限。 |
| 晋级 | 初筛为 `keep` 后，进行两组 A → B → B → A，A 为父版，B 为候选。两组稳态步时降幅都必须超过 `--min-gain`（默认 `0.003`，即 0.3%）及两组对照的波动，且相对原图的累计收益为正。含编译的总耗时仅作诊断。只有 `accepted` 才更新最优版本。 |

## 使用方式

### 在本地检查代码

从仓库根目录执行。查看参数和跑基础测试无需模型账户或 NPU。建议用 Python 3.11 及以上运行测试，安装 PyTorch 可测试 FX 和 Gloo，配置 HyperParallel 后可测试原生通信分桶。缺少对应依赖或平台时，部分用例会跳过。

```bash
python3 -m graph_rsi api-multi --help
python3 -m graph_rsi lead --help
python3 -m unittest discover -s tests
python3 -m unittest discover -s tests -p 'test_multi_device.py' -v
```

最后一条命令用模拟的模型回复和设备回执跑真实控制器，覆盖提案、拒绝后修订、复验、回退和续跑。想单独检查常驻 Lead 和独立审查，可把文件名换成 `test_persistent.py`。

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

以下使用 Codex 常驻 Lead。Lead 在同一会话中反复取证和送审，Reviewer 独立审查。使用 `--backend openai` 时，由控制器按阶段调用两个角色。将示例配方路径和设备号换成实际分配值。`--out` 必须指向新目录。请记下打印出的 `RUN`，方便续跑。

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

以下按目录列出全部跟踪文件。点击文件名可查看源码。内部模块由控制器或训练进程导入，角色指令由 `Team` 自动读取。文件数可在仓库根目录用 `git ls-files | wc -l` 复核，运行产物不计入。

### 入口与控制器（7）

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`README.md`](README.md) | 说明架构、运行环境、命令和文件分工 | 首次使用从这里开始 |
| [`.gitignore`](.gitignore) | 排除本地环境、缓存、日志和实验输出 | 将新实验写在 `runs/` 下，提交前检查 `git status` |
| [`graph_rsi/__init__.py`](graph_rsi/__init__.py) | 声明 Graph RSI Python 包 | 从仓库根目录导入 `graph_rsi` |
| [`graph_rsi/__main__.py`](graph_rsi/__main__.py) | 接收 Python 模块启动请求 | 执行 `python3 -m graph_rsi` |
| [`graph_rsi/main.py`](graph_rsi/main.py) | 创建命令解析器，处理错误和退出码 | `cli(argv)` 解析 `api-multi` 或 `lead` 并调用 `launch.execute` |
| [`graph_rsi/controller.py`](graph_rsi/controller.py) | 协调 Lead 提案、独立审查、复验和复盘 | 从 `Controller.run()` 跟踪一轮决策 |
| [`graph_rsi/comm_pass.py`](graph_rsi/comm_pass.py) | 提供受限的通信改写公开入口 | 非自主模式下，获准的 Pass 可按固定格式调用 `optimize_communication` |

### 角色与模型（12）　`graph_rsi/agents/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/agents/__init__.py) | 声明角色会话包 | 通过 `graph_rsi.agents` 导入 |
| [`team.py`](graph_rsi/agents/team.py) | 加载指令，隔离每个角色的历史和用量 | 控制器用 `Team.ask()` 发起一次决策 |
| [`client.py`](graph_rsi/agents/client.py) | 管理角色的 MCP 通道、截止时间与 Responses API 请求 | `turn()` 协调读写，`--backend openai` 选择 `Responses` |
| [`codex_backend.py`](graph_rsi/agents/codex_backend.py) | 调用临时 Codex 会话，要求按指定格式返回 | 由 `Team` 创建，供独立审查和按轮调用使用 |
| [`server.py`](graph_rsi/agents/server.py) | 为一个角色的一轮调用限定可读证据和提交字段 | `client.channel()` 拉起子进程，`RoleServer` 检查调用顺序 |
| [`persistent.py`](graph_rsi/agents/persistent.py) | 维持 Lead 在整个优化任务中的状态，校验每次送审的凭据和范围 | `run()` 把 `Research` 连接到控制器 |
| [`lead_transport.py`](graph_rsi/agents/lead_transport.py) | 启动本机 MCP 服务和常驻 Codex，恢复当前任务的对话 | `serve()` 提供工具，`start/stop` 管理会话 |
| [`lead_mcp.py`](graph_rsi/agents/lead_mcp.py) | 为单轮 Codex 决策提供只读的证据查询 | `configure()` 绑定本轮视图，`Evidence` 处理工具请求 |
| [`lead_prof.py`](graph_rsi/agents/lead_prof.py) | 查询指定父版或候选的结构化性能摘要 | `catalog()` 列出可用工具，`query()` 执行查询 |
| [`lead_raw.py`](graph_rsi/agents/lead_raw.py) | 按采样和卡号读取本地 Ascend 原始表与时间线 | `query()` 查看数据，`wait_chain()` 查询等待的上下游 |
| [`prof_python.py`](graph_rsi/agents/prof_python.py) | 核验采样文件归属，向分析进程传入只读文件描述符 | Lead 调用 `prof_python` 时由 `analyze()` 选择文件 |
| [`prof_worker.py`](graph_rsi/agents/prof_worker.py) | 在 Linux 子进程中限制系统调用、CPU 时间、内存和输出 | 由 `prof_python.py` 启动，分析脚本用 `rows()` 或 `events()` 读取数据 |

### 角色指令（2）　`graph_rsi/agents/skills/npu/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`lead.md`](graph_rsi/agents/skills/npu/lead.md) | 规定 Lead 如何定位整网瓶颈、设计联合改写并利用反证 | `Team` 创建 Lead 时加载，提交 Pass 前按此核对证据 |
| [`reviewer.md`](graph_rsi/agents/skills/npu/reviewer.md) | 规定独立审查的数值、依赖、通信与显存检查项 | Reviewer 送测前给出 `approve` 或 `reject` 及理由 |

### Lead 精度诊断（4）　`graph_rsi/agents/accuracy/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/agents/accuracy/__init__.py) | 数值失败时组织定位，后续按独立训练回执核对修复 | 开启 `--investigate-accuracy` 后由控制器调用 `Accuracy.device()` |
| [`locate.py`](graph_rsi/agents/accuracy/locate.py) | 将逐步误差和轨迹转成数值样本，检查定位方法能否识别异常 | `project()` 生成样本，`assess()` 评估定位方法 |
| [`worker.py`](graph_rsi/agents/accuracy/worker.py) | 解释受限的数值表达式，限制定位代码可以访问的数据和操作 | 由 `locate.run()` 启动，解析 `score(row, events)` |
| [`library.py`](graph_rsi/agents/accuracy/library.py) | 保存和复核已验证的数值定位方法及其依据 | `AccuracyLibrary` 读写 `--accuracy-skills` 指定的目录 |

### 实验与裁决（13）　`graph_rsi/experiment/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/experiment/__init__.py) | 声明实验管理包 | 通过 `graph_rsi.experiment` 导入 |
| [`launch.py`](graph_rsi/experiment/launch.py) | 校验参数、选择执行位置、绑定新任务或恢复旧任务 | `arguments()` 注册参数，`execute()` 启动团队和控制器 |
| [`session.py`](graph_rsi/experiment/session.py) | 维护任务配置、状态锁、待执行请求和归档 | `prepare()` 建任务，控制器用 `DeviceTools.call()` 读写状态 |
| [`scheduler.py`](graph_rsi/experiment/scheduler.py) | 根据回执、父版和剩余预算决定下一步 | `status()` 返回动作，`proposal()` 组装候选，`promote()` 更新父版 |
| [`contract.py`](graph_rsi/experiment/contract.py) | 定义训练配置、数值容差与显存上限 | 启动和验收共用 `DEFAULT` 与 `baseline()` |
| [`judge.py`](graph_rsi/experiment/judge.py) | 逐步核对训练数据与数值，计算稳态步时、吞吐和显存增长 | 训练端调用 `evaluate()` 和 `memory_check()` |
| [`profiling.py`](graph_rsi/experiment/profiling.py) | 把采样、FX 图、诊断和调度回放关联到指定父版 | `inspect()` 读当前图，`call()` 处理分析请求 |
| [`candidate_evidence.py`](graph_rsi/experiment/candidate_evidence.py) | 合并父版和候选的采样、计时与逐卡证据 | 候选分析时用 `build()` 生成可比较的摘要 |
| [`candidate_review.py`](graph_rsi/experiment/candidate_review.py) | 检查候选诊断的来源、必填字段和下一步建议 | `status()` 安排诊断，`verify()` 复核记录 |
| [`overlap_report.py`](graph_rsi/experiment/overlap_report.py) | 汇总候选的通信掩盖率、步时与裁决 | 归档时自动导出，可用 `python3 -m graph_rsi.experiment.overlap_report "$RUN"` 重建 |
| [`records.py`](graph_rsi/experiment/records.py) | 读写 JSON、原子替换快照并计算对照波动 | 状态文件用 `load/save`，经验库用 `atomic_json` |
| [`source.py`](graph_rsi/experiment/source.py) | 读取有大小限制的 Python 源码并校验摘要 | 送测、继承和复验时调用 `read()` 与 `sha()` |
| [`critical_path.py`](graph_rsi/experiment/critical_path.py) | 比较父版与候选的慢卡、关键等待和跨组传播，供诊断使用 | `brief()` 返回摘要，`read()` 核对已保存的详细证据 |

### 经验与继承（4）　`graph_rsi/memory/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/memory/__init__.py) | 声明经验管理包 | 通过 `graph_rsi.memory` 导入 |
| [`best.py`](graph_rsi/memory/best.py) | 核对最优 Pass 链、父版本和 ABBA 证据，防止并发覆盖 | 任务开始用 `load_best()`，晋级后用 `save_best()` |
| [`experience.py`](graph_rsi/memory/experience.py) | 按环境保存和查找通过校验的经验 | 复盘调用 `commit()`，规划时用 `history/search` |
| [`refinement.py`](graph_rsi/memory/refinement.py) | 按父版、实验回执和反证选择可修改的失败层 | 用 `select()` 查本次候选，`seed()` 查匹配的历史任务 |

### 昇腾八卡执行（19）　`graph_rsi/backends/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/backends/__init__.py) | 声明训练执行包 | 从 `graph_rsi.backends` 导入 NPU 后端 |
| [`npu/__init__.py`](graph_rsi/backends/npu/__init__.py) | 声明昇腾执行模块 | 从 `graph_rsi.backends.npu` 导入设备工具 |
| [`npu/transport.py`](graph_rsi/backends/npu/transport.py) | 校验主机和路径、部署代码快照、发送本地或 SSH 请求 | `bind()` 绑定设备，`rpc()` 启动任务或查询回执 |
| [`npu/local.py`](graph_rsi/backends/npu/local.py) | 在 Linux 容器内写入独立目录，加载配方并启动子进程 | `--executor local` 时由传输层调用 |
| [`npu/remote.py`](graph_rsi/backends/npu/remote.py) | 核验代码与资源摘要，管理设备锁、任务票据和后台进程 | 两种执行方式都用该模块接收请求 |
| [`npu/guard.py`](graph_rsi/backends/npu/guard.py) | 解析 `npu-smi info`，检查分配的卡是否空闲 | 排队和每次启动前调用 `available/check` |
| [`npu/ascend.py`](graph_rsi/backends/npu/ascend.py) | 检查 Ascend 运行环境，管理训练进程组、超时和资源摘要 | 训练端通过 `_CHECK` 预检，通过 `_run()` 启动进程 |
| [`npu/job.py`](graph_rsi/backends/npu/job.py) | 执行基线、采样、初筛与复验阶段，生成结构化回执 | 设备进程持锁后调用 `run()` |
| [`npu/experiment.py`](graph_rsi/backends/npu/experiment.py) | 检查上游版本和配方，生成本阶段配置并启动八进程训练 | 配方排错看 `environment()` 和 `recipe()`，执行看 `main()` |
| [`npu/worker.py`](graph_rsi/backends/npu/worker.py) | 在 HyperParallel 编译和训练流程中插入观测点 | `observe()` 挂接 `TextTrainer`，`Probe` 记录每张卡的训练步 |
| [`npu/pass_worker.py`](graph_rsi/backends/npu/pass_worker.py) | 逐层执行获准的候选，保存图变更和命中次数 | 初筛或候选采样时由训练端选择 |
| [`npu/compare_worker.py`](graph_rsi/backends/npu/compare_worker.py) | 在独立进程中执行对照或候选，核验输入输出与图摘要 | ABBA 复验时按 A 或 B 加载相应版本 |
| [`npu/verify.py`](graph_rsi/backends/npu/verify.py) | 复核两组 ABBA 的配置、图、数值、时间和显存 | `verify()` 给出复验结论，离线重算参数见 `python3 -m graph_rsi.backends.npu.verify --help` |
| [`npu/evidence.py`](graph_rsi/backends/npu/evidence.py) | 按页返回算子、图节点或归类后的失败信息 | 设备端用 `evidence()` 响应只读查询 |
| [`npu/paired_preflight.py`](graph_rsi/backends/npu/paired_preflight.py) | 在本地正式初筛时按 A1、B、A2 顺序测量并标记漂移和中断 | `eligible()` 判断适用性，`contrast()` 计算同一时段的差异 |
| [`npu/screening.py`](graph_rsi/backends/npu/screening.py) | 管理三层预筛部署和独立回执，复用可核验的同一提案结果 | 通过审查后由 `screen()` 发起，`recent()` 查同一父版记录 |
| [`npu/screen_worker.py`](graph_rsi/backends/npu/screen_worker.py) | 在独立目录里对比三层父版和候选，核对八卡命中、数值和显存 | 设备接收预筛请求后调用 `run()` |
| [`npu/affinity.py`](graph_rsi/backends/npu/affinity.py) | 为三层诊断规划各卡互不重叠的 CPU 核，比较同一父版的绑核效果 | `plan()` 生成分配方案，`diagnose(tools)` 单独执行诊断 |
| [`npu/affinity_worker.py`](graph_rsi/backends/npu/affinity_worker.py) | 仅设置本训练进程的 CPU 亲和性 | 绑核诊断时由 `torchrun` 在各卡启动 |

### 证据工具（4）　`graph_rsi/tools/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/tools/__init__.py) | 声明图与性能工具包 | 通过 `graph_rsi.tools` 导入 |
| [`instrument.py`](graph_rsi/tools/instrument.py) | 定义工具输入格式和标准输入输出协议 | `tool()` 构造参数约束，`serve()` 为角色提供消息循环 |
| [`hp_reader.py`](graph_rsi/tools/hp_reader.py) | 按指定 Git 版本读取 HyperParallel 的目录与源码 | 设备收到 `hp_source` 请求时调用，支持搜索和按行读取 |
| [`research.py`](graph_rsi/tools/research.py) | 管理 Lead 自主编写 Pass 时的源码查询，核对源码引用与 Pass 来源 | `investigate()` 收集证据，`verify()` 在送测和恢复时检查 |

### 图改写与审查（16）　`graph_rsi/tools/graph/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/tools/graph/__init__.py) | 声明 FX 图工具包 | 通过 `graph_rsi.tools.graph` 导入 |
| [`passes.py`](graph_rsi/tools/graph/passes.py) | 记录联合图变换前的结构摘要和采样快照 | 训练进程将 `ProfilePass` 插入 HyperParallel 流水线 |
| [`evidence.py`](graph_rsi/tools/graph/evidence.py) | 提取算子、依赖边及形状样本 | `ProfilePass` 调用 `graph_summary()` 生成精简视图 |
| [`chain.py`](graph_rsi/tools/graph/chain.py) | 按顺序封装多层 Pass，恢复时逐层检查 | 组合时用 `pack()`，执行和复验时用 `unpack()` |
| [`review.py`](graph_rsi/tools/graph/review.py) | 静态审查导入、函数入口、FX 操作及上游调用 | `review()` 做基础审查，`review_authored()` 检查自主提案 |
| [`codepass.py`](graph_rsi/tools/graph/codepass.py) | 实际改图并检查接口、元数据、调度与幂等性 | `transform(gm, sources)` 在初筛中逐层核验 |
| [`upstream_guard.py`](graph_rsi/tools/graph/upstream_guard.py) | 核对上游 Pass 的来源、图效果和跨卡通信一致性 | 执行上游调用前后用 `validate()` 和 `verify()` |
| [`window_index.py`](graph_rsi/tools/graph/window_index.py) | 索引当前父版的通信节点、相关依赖和候选窗口 | `build()` 建索引，`fetch()` 核对归属，`neighborhood()` 查邻域 |
| [`opportunities.py`](graph_rsi/tools/graph/opportunities.py) | 从依赖和采样中整理通信等待及可移动范围 | `build()` 为规划提供候选位置和限制 |
| [`overlap.py`](graph_rsi/tools/graph/overlap.py) | 检查改写是否命中声明的目标，比较通信与计算重叠 | `validate_hit()` 校验命中，`compare()` 生成变化摘要 |
| [`comm_pass.py`](graph_rsi/tools/graph/comm_pass.py) | 识别受限通信调用，执行预取、延迟等待或分桶 | `inspect_windows()` 查窗口，公开入口转调 `optimize_communication()` |
| [`grad_overlap.py`](graph_rsi/tools/graph/grad_overlap.py) | 规划梯度就绪后的通信提前量并核对进程组顺序 | `grad_ready` 路径先 `plan()` 再 `apply()` |
| [`parallel_strategy.py`](graph_rsi/tools/graph/parallel_strategy.py) | 建立全图并行策略清单，把提案与成员和实际命中绑定 | `inventory()` 构建策略视图，`select()` 选组，`check_hits()` 检查覆盖 |
| [`fsdp_strategy.py`](graph_rsi/tools/graph/fsdp_strategy.py) | 追踪 FSDP 梯度来源、缩放、补齐及归约的可调度范围 | `analyze()` 从父版索引生成整组依赖证据 |
| [`gradient_audit.py`](graph_rsi/tools/graph/gradient_audit.py) | 在保存的图节点上逐梯度推演调度，核对下游依赖 | `inspect_plan()` 审核单个计划，`projections()` 比较多个方案 |
| [`ep_strategy.py`](graph_rsi/tools/graph/ep_strategy.py) | 梳理 EP 分发、专家计算与回收路径，核对分块收发计数 | `analyze()` 分析依赖，`plan_chunks()` 计算分块 |

### 性能分析（17）　`graph_rsi/tools/profiler/`

| 文件 | 作用 | 用法 |
| --- | --- | --- |
| [`__init__.py`](graph_rsi/tools/profiler/__init__.py) | 声明昇腾采样分析包 | 通过 `graph_rsi.tools.profiler` 导入 |
| [`analysis.py`](graph_rsi/tools/profiler/analysis.py) | 汇总多卡采样及 FX 图，可单独比较已有采样 | 执行 `python3 -m graph_rsi.tools.profiler.analysis "$PROFILE_DIR"`，可加 `--causes` |
| [`profile.py`](graph_rsi/tools/profiler/profile.py) | 解析算子统计和训练步摘要 | `analyze()` 读取 Ascend 导出的目录或 CSV |
| [`time.py`](graph_rsi/tools/profiler/time.py) | 统一时间单位，计算各步耗时、通信与计算区间及卡间偏差 | `build()` 生成时间线和逐卡视图 |
| [`stream.py`](graph_rsi/tools/profiler/stream.py) | 合并多流区间，计算事件等待与通信、计算的交集 | 时间线分析用 `build()` 解释等待 |
| [`collective.py`](graph_rsi/tools/profiler/collective.py) | 跨卡匹配同一集合通信，计算到达时间差和等待 | `build()` 为关键路径提供通信组证据 |
| [`critical.py`](graph_rsi/tools/profiler/critical.py) | 找出每步最慢卡及主流等待中的通信开销 | `build()` 将时间线与卡间偏差关联 |
| [`upstream.py`](graph_rsi/tools/profiler/upstream.py) | 沿等待事件追溯前序算子、通信和主机发起记录 | `build()` 在同一卡的时间轴上查前因 |
| [`cause.py`](graph_rsi/tools/profiler/cause.py) | 对照多卡证据，区分可解释的等待和未解释的间隔 | `explain()` 分析一次采样，`compare()` 核对前后变化 |
| [`fx.py`](graph_rsi/tools/profiler/fx.py) | 提取图依赖、通信发起点、等待点、首个消费者与屏障 | 静态分析用 `build()`，执行时用 `check_schedule()` |
| [`liveness.py`](graph_rsi/tools/profiler/liveness.py) | 估算张量存活区间、别名与释放时机，关联分配记录 | `build()` 分析父版，`compare()` 评估调度变化 |
| [`targets.py`](graph_rsi/tools/profiler/targets.py) | 在事件序列匹配时将 FSDP 通信关联到 FX 位置 | `build()` 生成目标通信的掩盖率和归因证据 |
| [`replay.py`](graph_rsi/tools/profiler/replay.py) | 在 FX 依赖图上预演调度，检查命中和顺序变化 | `replay()` 在送测前执行结构检查，不产生训练计时 |
| [`query.py`](graph_rsi/tools/profiler/query.py) | 对已公开的摘要做受限筛选、排序和比较 | `run()` 查询单份摘要，`compare()` 对照两份采样 |
| [`trial.py`](graph_rsi/tools/profiler/trial.py) | 从已验收的逐卡步记录提取显存压力和慢卡分布 | `pressure()` 为规划和复盘补充诊断 |
| [`operators.py`](graph_rsi/tools/profiler/operators.py) | 按卡和步匹配计算内核，按算子、形状及类型汇总线索 | 构建时间线时用 `Signals` 收集计算热点 |
| [`wait_chain.py`](graph_rsi/tools/profiler/wait_chain.py) | 按通信组和顺序从一个等待追踪可能的上游延迟 | `trace()` 接收采样目录、卡号、训练步、查询词和搜索深度 |

### 回归测试（66）　`tests/`

每个测试文件均可独立运行。将表中的文件名原样代入下面的 `FILE`，命令会自动加载它依赖的测试数据和辅助函数。

```bash
FILE=test_npu_continuous.py
python3 -m unittest discover -s tests -p "$FILE" -v
```

| 文件 | 运行该文件检查的行为 |
| --- | --- |
| [`test_api_multi.py`](tests/test_api_multi.py) | 角色隔离、模型配置、代理请求与密钥保护 |
| [`test_autonomous_provenance.py`](tests/test_autonomous_provenance.py) | 上游引用覆盖范围、历史 Pass 及改名副本的识别 |
| [`test_autonomous_research.py`](tests/test_autonomous_research.py) | 源码与 FX 查询范围、角色工具顺序和取证记录 |
| [`test_autonomous_review.py`](tests/test_autonomous_review.py) | 自主改写规则、上游调用格式及非法组合拦截 |
| [`test_autonomous_upstream_guard.py`](tests/test_autonomous_upstream_guard.py) | 上游版本与配置绑定、通信组和跨卡顺序 |
| [`test_candidate_evidence.py`](tests/test_candidate_evidence.py) | 父子采样配对、缺失采样时保留计时、检测证据变化 |
| [`test_candidate_review.py`](tests/test_candidate_review.py) | 候选诊断、反馈交接、显存否决及报告重建 |
| [`test_candidate_views.py`](tests/test_candidate_views.py) | 归档后读取成对证据、拒绝错误父版与过期索引 |
| [`test_comm_pass.py`](tests/test_comm_pass.py) | 受限通信接口、FX 调度、HyperParallel 原生分桶 |
| [`test_continuous_job.py`](tests/test_continuous_job.py) | 候选相对父版和原图的收益、独立采样与回执 |
| [`test_continuous_verify.py`](tests/test_continuous_verify.py) | 逐层执行、两组 ABBA、测量波动与累计约束 |
| [`test_critical_path.py`](tests/test_critical_path.py) | 慢卡切换、共同采样步、跨组延迟、证据校验和缺失数据 |
| [`test_ep_strategy.py`](tests/test_ep_strategy.py) | 专家分发、计算、回收与分块收发计数的一致性 |
| [`test_evidence.py`](tests/test_evidence.py) | FX 摘要、符号形状、去重依赖及图的只读性 |
| [`test_fsdp_strategy.py`](tests/test_fsdp_strategy.py) | 梯度产生、缩放、补齐和归约的整组依赖与调度边界 |
| [`test_grad_overlap.py`](tests/test_grad_overlap.py) | 梯度提前调度、跨卡一致性及双进程 Gloo 等价性 |
| [`test_hp_reader.py`](tests/test_hp_reader.py) | 固定提交下的源码检索、行号、路径和文件访问范围 |
| [`test_judge.py`](tests/test_judge.py) | 输入、逐步数值、吞吐量、逐卡显存与异常数据 |
| [`test_lead_mcp.py`](tests/test_lead_mcp.py) | 按任务和当前回执限制只读工具，隔离模型会话 |
| [`test_lead_prof.py`](tests/test_lead_prof.py) | 按父版与候选限定性能摘要的查询和对比范围 |
| [`test_lead_raw.py`](tests/test_lead_raw.py) | 本地采样路径、卡号和原始表查询限制，阻止符号链接越界 |
| [`test_lead_scope.py`](tests/test_lead_scope.py) | 单算子和跨层联合改写的成员选择、别名与命中限制 |
| [`test_local_launch.py`](tests/test_local_launch.py) | 本地启动、经验库作用域、参数校验与原地续跑 |
| [`test_multi_device.py`](tests/test_multi_device.py) | Lead 和 Reviewer 协作流程、拒绝后重试、继承与断点恢复 |
| [`test_multi_opportunities.py`](tests/test_multi_opportunities.py) | 通信机会与真实采样的匹配、缺失证据和禁移条件 |
| [`test_multi_rate_limit.py`](tests/test_multi_rate_limit.py) | HTTP 429 的等待时间、重试上限和错误内容处理 |
| [`test_multi_window_index.py`](tests/test_multi_window_index.py) | 通信窗口的父版归属、节点查询与存储释放边界 |
| [`test_npu_bank.py`](tests/test_npu_bank.py) | 最优链的精确继承、并发更新和回执完整性 |
| [`test_npu_continuous.py`](tests/test_npu_continuous.py) | 晋级后重新采图、回退、复盘、停止条件与跨任务继承 |
| [`test_npu_evidence.py`](tests/test_npu_evidence.py) | NPU 采样与图的分页、字段过滤和错误分类 |
| [`test_npu_local.py`](tests/test_npu_local.py) | 本地设备绑定、部署快照、Bash 环境与过期任务处理 |
| [`test_npu_memory.py`](tests/test_npu_memory.py) | 经验记录的证据要求、去重、环境隔离与查找 |
| [`test_npu_review.py`](tests/test_npu_review.py) | Python Pass 的入口、允许操作、语法和顶层副作用 |
| [`test_npu_transport.py`](tests/test_npu_transport.py) | 部署包与模块入口、设备空闲判断、断线重试和锁 |
| [`test_operator_route.py`](tests/test_operator_route.py) | 计算节点精确绑定、错误目标拒绝与逐卡首次误差 |
| [`test_operator_signals.py`](tests/test_operator_signals.py) | 不同卡、步、算子和数据形状的计算热点匹配 |
| [`test_overlap_binding.py`](tests/test_overlap_binding.py) | 实际改动与提案目标的一致性、重复尝试限制 |
| [`test_paired_preflight.py`](tests/test_paired_preflight.py) | A1/B/A2 顺序、诊断漂移、控制组中断和复验时间预留 |
| [`test_parallel_strategy.py`](tests/test_parallel_strategy.py) | 联合策略选择、整组命中、源码与调度的绑定 |
| [`test_passes.py`](tests/test_passes.py) | 采图钩子拒绝叠加规则，仅在指定采样进程导出 FX |
| [`test_persistent.py`](tests/test_persistent.py) | 常驻 Lead 取证、独立审查、提交凭据、暂停与续跑 |
| [`test_prof_cause.py`](tests/test_prof_cause.py) | 等待归因去重、跨轮对照与反证 |
| [`test_prof_collective.py`](tests/test_prof_collective.py) | 跨卡集合通信匹配、分组、缺卡与时间差 |
| [`test_prof_critical.py`](tests/test_prof_critical.py) | 最慢卡选择和并发时间区间的去重 |
| [`test_prof_fx.py`](tests/test_prof_fx.py) | FX 移动边界、别名、通信顺序和图修改检查 |
| [`test_prof_liveness.py`](tests/test_prof_liveness.py) | 张量生命周期估算、分配记录与数据缺失 |
| [`test_prof_python.py`](tests/test_prof_python.py) | 采样文件选择、只读访问、输出限制和 Linux seccomp 隔离 |
| [`test_prof_query.py`](tests/test_prof_query.py) | 查询字段、筛选、排序、分组及输入保护 |
| [`test_prof_ranks.py`](tests/test_prof_ranks.py) | 全卡采样开关、显存跟踪以及计时与采样分离 |
| [`test_prof_remote.py`](tests/test_prof_remote.py) | 队列超时、历史采样归属和只读查询 |
| [`test_prof_replay.py`](tests/test_prof_replay.py) | 调度预演、重复执行、无效改写与不可跨越的依赖 |
| [`test_prof_stream.py`](tests/test_prof_stream.py) | 多流等待的区间合并、裁剪与重复计算 |
| [`test_prof_targets.py`](tests/test_prof_targets.py) | 重复执行的 FSDP 图与通信事件的完整匹配 |
| [`test_prof_time.py`](tests/test_prof_time.py) | 单步时间、卡间对齐、混合或损坏的采样 |
| [`test_prof_trial.py`](tests/test_prof_trial.py) | 逐卡峰值、显存增长起点与数值失败摘要 |
| [`test_prof_upstream.py`](tests/test_prof_upstream.py) | 等待前的主机发起、其他通信与跨组依赖 |
| [`test_profile.py`](tests/test_profile.py) | 算子统计、通信加权汇总、格式回退与异常 CSV |
| [`test_profiling.py`](tests/test_profiling.py) | 归档采样、草案、续跑、重新采集和证据完整性 |
| [`test_refinement.py`](tests/test_refinement.py) | 失败层的选择、修订次数限制与跨任务证据核验 |
| [`test_screen_remote.py`](tests/test_screen_remote.py) | 三层预筛的部署身份、设备锁、任务票据及回执隔离 |
| [`test_screen_worker.py`](tests/test_screen_worker.py) | 三层配置、逐卡检查、训练步和成员覆盖 |
| [`test_screening.py`](tests/test_screening.py) | 预筛触发条件、单独记录、结果复用及 CPU 绑核诊断 |
| [`test_steady_acceptance.py`](tests/test_steady_acceptance.py) | 稳态步时门槛、总耗时诊断、原图收益和历史回执兼容 |
| [`test_strategy_map.py`](tests/test_strategy_map.py) | 全图并行策略清单、跨层通信和绑定范围 |
| [`test_wait_chain.py`](tests/test_wait_chain.py) | 跨通信组的等待追踪、卡间时钟差及取证边界 |
| [`test_worker.py`](tests/test_worker.py) | 训练钩子的执行次序、异常恢复和采样干扰隔离 |
