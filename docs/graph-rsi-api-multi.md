# Graph RSI 的 API 多 Agent 实验

**[Linux 容器内启动 DSV4.1 自主优化](graph-rsi-autonomous.md#启动与续跑)**　训练容器内登录 Codex 后，使用 `--backend codex --executor local`。加 `--autonomous-pass` 和独立经验库，允许调用经核实的 HyperParallel 上游 Pass 或自主实现新 Pass，排除 RSI 示例和内置变换。

**想让 Graph Agent 自己写新 Pass，可直接看 [从 prof 生成 Python Pass](graph-rsi-pass-author.md)。** 启用 `--write-pass` 后，Graph Agent 读取训练器采样和当前 FX 联合图，提交完整的 `rewrite(gm)` 源码。Reviewer 审查后，受信任的 CPU 训练进程验证代码。下面先介绍默认的配置模拟模式。

用一轮显存超限的实验说明这套系统怎么工作。通信开发者想提前取回参数，初筛从 101 ms 降到 95.95 ms，但有一张卡多用了 1536 MiB。Python 拒绝该候选。复盘角色将“缩小预取预算”传给规划者，下一轮换成显存开发者。它把在途上限从 0.25 GiB 降到 0.0625 GiB，重新送审、测量和复测。

以上数字来自本地模拟。默认模式共用原有 [Agent 实验控制器](../graph_rsi/backends/simulation/protocol.py)，源码模式复用 [HyperParallel 离线控制器](../graph_rsi/backends/cpu/campaign.py)。指定 `--executor local` 或 `--npu` 后，使用设备实验控制器。可直接查看[真实 API 验证记录](graph-rsi-multi-validation.md)和[配置步骤](#在控制器上配置模型)。

## 先离线跑一次

在 RSI 仓库根目录执行，每次使用新的输出目录。

```sh
python -m graph_rsi api-multi --out runs/team-demo --max-rounds 4
```

默认 `--backend offline`。只用 Python 标准库，无需密钥。固定策略模拟模型对工具的调用，实际启动独立的 MCP 子进程，经过权限检查、提案校验、实验、复测和复盘。机器上即使有 API Key 也不会触发联网。这个模式能检查框架行为，无法评估真实模型是否遵守 Skill 或能否找到更好的 Pass。

| 提案轮次 | 由谁提出 | 相对父版的改动 | 模拟初筛步时 | 单卡最大显存增量 | 比未优化基线确认下降 |
|---|---|---|---:|---:|---:|
| 1 | comm | 开启参数预取 | 95.950 ms | 1536.00 MiB | 超限，未晋级 |
| 2 | memory | 从基线开启小预算预取 | 95.950 ms | 81.92 MiB | 5.00% |
| 3 | comm | 在第 2 轮基础上开启梯度归约重叠 | 92.617 ms | 163.84 MiB | 8.30% |
| 4 | graph | 在第 3 轮基础上下沉 wait_tensor | 90.496 ms | 245.76 MiB | 10.40% |

基线为 101 ms，表中百分比均相对该基线，不能逐行相加。`experiment/round-0001` 用于初始化，所以第 1 个候选的记录在 `round-0002`。给定相同场景，模拟器按配置计算预设收益。请勿把表中数据用于预测 NPU 收益。

## 模拟模式中谁能看到什么

```mermaid
flowchart TD
    H["Python 框架生成基线、prof 和 FX 证据"] --> P["Profiler 诊断热点"]
    P --> L["Planner 选择一个开发者"]
    L --> C["Comm 通信"]
    L --> M["Memory 显存"]
    L --> G["Graph 图改写"]
    C --> V["Python 校验父版、改动范围与去重"]
    M --> V
    G --> V
    V --> R{"Reviewer 是否同意送测"}
    R -->|拒绝| X["停止，保留审查记录"]
    R -->|同意| E["Python 初筛，满足条件再做两组交错复测"]
    E --> F["Reflection 根据实测数据给出下一步建议"]
    E -->|上轮事实和最佳版本| L
    F -->|复盘建议| L
    E -->|下一轮图证据| P
```

每轮按依赖顺序运行，三种开发者只选一个，完整一轮共调用五个角色。下表可以直接打开各角色的 Skill。每个角色有自己的 `read_角色名` 和 `submit_角色名` 两个工具。

| 角色与 Skill | 主要读取内容 | 能提交的结果 |
|---|---|---|
| [profiler](../graph_rsi/agents/skills/profiler/SKILL.md) | prof 摘要和 FX 匹配位置 | 热点方向与证据 |
| [planner](../graph_rsi/agents/skills/planner/SKILL.md) | 诊断、上一轮观测、复盘建议、可用角色、剩余轮数 | 选开发者或停止，并说明依据 |
| [comm](../graph_rsi/agents/skills/comm/SKILL.md) | 任务、父版、通信占比和合法通信选项 | 预取、归约重叠或分桶 |
| [memory](../graph_rsi/agents/skills/memory/SKILL.md) | 任务、父版、上轮峰值增量、显存上限 | 0.0625 或 0 GiB 预取预算 |
| [graph](../graph_rsi/agents/skills/graph/SKILL.md) | 任务、父版、算子、FX 位置和合法选项 | 追加一条有匹配证据的 FX 规则，或选择 ACLGraph 捕获策略 |
| [reviewer](../graph_rsi/agents/skills/reviewer/SKILL.md) | 父版和候选差异、提案、证据、显存风险和验收门槛 | 同意送测或拒绝，并给出理由 |
| [reflection](../graph_rsi/agents/skills/reflection/SKILL.md) | 框架给出的初筛、命中、显存、数值、复测、晋级信息 | 下轮方向或停止，以及一条教训 |

### 上下文、Skill 和工具权限怎么分开

1. [编排器](../graph_rsi/agents/team.py) 为每个角色创建本次运行独有的会话 ID，单独读取它的 `SKILL.md`。每次调用只带该角色最近三次已校验的输出和当前允许读取的字段。跨角色传递表中列出的结果，其他会话消息和推理项不会整体转发。
2. [API 客户端](../graph_rsi/agents/client.py) 使用独立请求，设置 `store=false`，不使用 `previous_response_id` 或共享会话。第一次请求只能读证据，第二次带上同一角色的工具返回值，只能提交。每步只向模型提供一个严格函数定义。完整响应项只在本次调用过程中保留。协议可参考 [OpenAI 工具调用说明](https://developers.openai.com/api/docs/guides/function-calling)。
3. 模拟、CPU 和分轮 API 路径通过独立的本地 [MCP 服务进程](../graph_rsi/agents/server.py)交付角色任务。八卡 Codex 主 Agent 使用[持续的 MCP 会话](graph-rsi-autonomous.md#主-agent-怎样直接查-prof)。分轮调用时，控制器通过 stdio 完成初始化、工具发现和调用，把授权视图放在初始化参数里。模型没有原始 JSON-RPC 通道。服务端检查工具名、顺序、字段集合、枚举和文本长度，不能切换角色、越权读、改门槛、执行 Shell 或反复提交。参见 [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)。
4. 默认模拟模式中，模型只提交选项名和证据。Python 决定候选配置、绑定当前 `context_id`、检查是否已有相同实验，调用原有 [proposal.resolve](../graph_rsi/backends/simulation/proposal.py) 和 [controller.step](../graph_rsi/backends/simulation/protocol.py)。只有显式启用 `--write-pass --trust-python` 才会运行生成的 Python 源码。
5. 这套权限面向模型工具调用。编排器是受信任的本地进程，持有所有配置。MCP 子进程不继承 API 密钥，仍以当前操作系统用户运行。具有工作目录读取权的人可以查看各角色记录。需要防范不可信本地程序时，应另设系统账户或容器并限制目录访问。

### 反馈怎么改变下一轮

打开 `runs/team-demo`，按下面顺序看一遍即可。

| 文件 | 要看的内容 |
|---|---|
| `experiment/round-0002/feedback.json` | 第一次提案的 `failure=memory`，显存增加 1536 MiB，`promoted=false` |
| `sessions/reflection/0001.json` | 只根据实验观测生成 `next_focus=memory` 和 `lesson` |
| `sessions/planner/0002.json` | `view.previous` 是测量事实，`view.reflection` 是建议，`result.developer` 是实际分派 |
| `sessions/memory/0002.json` | 显存角色在授权预算中选择 `small_prefetch` |
| `proposal-0002.json` | 提案记录上轮教训、基线父版与新配置 |
| `experiment/round-0003/feedback.json` | 检查两组复测和 `promoted`。通过后，第 3 个提案才从 `best` 继续 |
| `summary.json` | 汇总各轮实测字段、最佳版本、停止原因、角色调用数和返回的 token 计数 |

每轮初筛检查数值、改写命中、各卡 allocated 和 reserved 峰值。任何一项峰值的增量超过 3% 或 1024 MiB 都会淘汰。初筛步时降幅超过 2% 和基线波动后，做两组“基线、候选、候选、基线”交错复测。两组步时降幅都要超过门槛，含预热的总耗时也要改善。两组中较小的降幅用于晋级比较。

每轮更新的是角色历史、可选配置与已验证的父版。Skill 在运行时保持固定，摘要记录文件哈希。失败轮不会覆盖最佳版本。审查拒绝或接口异常会停止，检查 `summary.json` 的 `status` 和对应的角色文件。`aborted` 表示中途异常，缺失的复盘不能作为经验使用。重新运行请换目录。

## 运行离线验证

```sh
python -m unittest discover -s tests -p test_api_multi.py -v
python -m graph_rsi api-multi --scenario regression --out runs/team-regression --max-rounds 3
python -m graph_rsi api-multi --scenario transpose --out runs/team-fx --max-rounds 1
```

- `regression` 模拟初筛变快、复测变慢。检查下一轮是否仍从基线出发。`quality` 注入数值错误，`memory` 注入显存超限，`noop` 模拟图规则未命中，`flat` 模拟收益不足。
- `transpose` 需本地 PyTorch。它用 CPU 真实生成 FX 图并消去互逆转置，在两个随机种子上逐项比较 loss 和梯度。详细记录在 `experiment/round-0002/03-screen/rank-0.json` 的 `audit.cpu_check`。分布式计时仍为模拟，规则命中不会自动获得性能收益。
- 测试用本地 HTTP 替身覆盖 OpenAI 分支，检查密钥和模型路由、上下文、工具协议、审查拒绝与异常中断。离线模型不会产生 API 用量，`responses` 是本地响应次数。

## 在控制器上配置模型

运行 `api-multi` 的 Python 进程负责连接模型。在 Linux 训练容器里直接启动时，在同一容器内完成 [Codex CLI 登录](graph-rsi-autonomous.md#第二步拉代码并登录-codex)。用 SSH 控制训练时，登录控制器所在的机器即可。只有 `--backend openai` 需要额外配置 OpenAI API Key。

下面按普通 CPU 一轮、五次角色决策估算。多轮分析、查源码、候选复盘与重试都会改变实际调用次数。

| 决策来源 | 配置方式 | 一轮典型调用 |
|---|---|---|
| `--backend offline` | 默认本地确定性策略 | 无在线调用 |
| `--backend openai` | OpenAI Responses API，使用自己的 Key | 5 个角色各读一次、提交一次，共 10 次请求 |
| `--backend codex` | 已安装并登录的 Codex CLI，支持当前使用的 `codex exec` 参数 | 5 次独立临时会话，MCP 读写由本地程序完成 |

两种在线方式都会向模型发送角色证据，可能包含计算图、采样摘要、Pass 源码和实验反馈。API 单独计费，请确认数据允许发送。两种方式都不会在调用出错时切换到离线策略。可从 `sessions/<角色>/session.json` 查看模型和已收到的用量。网络异常时，本地记录可能不完整。

### 仅直连 Responses API 时配置 Key

使用 `--backend codex` 时跳过本节。Linux Bash 可在当前窗口隐藏输入，配置 `--backend openai` 需要的环境变量。

```bash
read -rsp 'OpenAI API Key ' OPENAI_API_KEY
echo
export OPENAI_API_KEY
export OPENAI_MODEL=gpt-6.3-astra
```

环境变量可被同一用户的其他进程读取，长期部署请优先使用密钥管理服务。不要把 Key 写入 Git、Skill、训练配方、启动参数或日志。

### 模型选择顺序

| 配置项 | 读取顺序，从左到右 |
|---|---|
| API 模型 | `GRAPH_RSI_<ROLE>_MODEL` → `--model` → `OPENAI_MODEL` |
| API 密钥 | `GRAPH_RSI_<ROLE>_API_KEY` → `OPENAI_API_KEY` |
| Codex 模型 | `GRAPH_RSI_<ROLE>_MODEL` → `--model` → CLI 默认值 |

八卡模式的模型变量是 `GRAPH_RSI_LEAD_MODEL` 与 `GRAPH_RSI_REVIEWER_MODEL`。以下为 CPU 和模拟模式。例如设置 `GRAPH_RSI_GRAPH_MODEL` 可只改变代码开发角色，其余角色仍用全局模型。可选角色为 `PROFILER`、`PLANNER`、`COMM`、`MEMORY`、`GRAPH`、`REVIEWER`、`REFLECTION`。各角色可以共用一个 Key。支持 [GPT-6.3 Astra](https://developers.openai.com/api/docs/models/gpt-6.3-astra) 等支持 Responses 严格工具调用的模型。Key 配置参考 [OpenAI 快速入门](https://developers.openai.com/api/docs/quickstart)。

直连客户端固定访问 `api.openai.com/v1/responses`。需要网络代理时，支持 `HTTPS_PROXY=http://代理主机:端口` 建立 CONNECT 隧道，并尊重 `NO_PROXY`。保持 TLS 校验，不跟随重定向，不打印完整错误体。MCP 进程、CPU 训练进程和 SSH 启动参数都不需要模型凭据。

## 用真实模型跑本地训练

参考[准备训练器环境](graph-rsi-pass-author.md#先复现)配置 `HP_ROOT`。示例会在本机执行生成的 Python，需可信隔离环境。不要把任意外部代码放进经验库。每次用新输出目录。

```sh
python -m graph_rsi api-multi --backend openai --model gpt-6.3-astra --write-pass --trust-python --workload-py examples/hyperinfrarsi/python/concat_readout.py --out runs/cpu-01 --memory runs/cpu-bank --max-rounds 4
python -m graph_rsi api-multi --backend openai --model gpt-6.3-astra --write-pass --trust-python --workload-py examples/hyperinfrarsi/python/concat_readout.py --out runs/cpu-02 --memory runs/cpu-bank --max-rounds 2
```

[CPU 编排器](../graph_rsi/backends/cpu/authoring.py)让 Profiler、Planner、Graph、Reviewer、Reflection 接力。CPU 不模拟跨卡通信。Graph 直接提交 Python 代码，Reviewer 拒绝后可以根据反馈改写。控制器执行、验收并绑定源码摘要。CPU 训练在本机进行，模型请求仍然需要联网。

### 经验怎么传到下个任务

1. **记下结果。** [经验库](../graph_rsi/memory/cpu_bank.py)记录失败类型、梯度字段、位置、分配变化、配对计时、复测状态和简短复盘。角色调用失败时，已写出的实测事实仍然保留，缺失的复盘显示为空。
2. **决定能否复用。** 负载内容、训练配置、机器、依赖版本、HyperParallel 提交和验收限制决定作用域。相同作用域默认召回最近六条，重复恢复同一层的相同结论只保留最近一条。新任务和旧任务都要指定同一个可信 `--memory`。省略时 CPU 只在本次任务内循环。
3. **决定能否执行。** 复盘文字不能让源码入选。只有控制器独立复测达标、逐层数值及分配校验通过、源码和回执摘要一致的链可以发布。存量链按初筛与确认加速比中较小者比较。只回放历史前缀不会覆盖完整链。使用 `--no-inherit` 可仅召回经验，关闭自动回放。
4. **重新实测。** 新任务先跑基线，再将历史 Pass 逐层绑定到新父图并重新执行。恢复失败就停止加载后续层，保留控制器认可的父版。新任务把当前恢复结果交给 Planner 和 Graph，允许在已保留的层上继续写新 Pass。若恢复已达标，就不再消耗模型调用。

`summary.json` 的 `recalled` 是召回的历史，`restoration` 是新任务的逐层复验，`rounds` 是本次新写的提案，`published` 表示是否更新共享库。判断达标应看 `target_confirmed`。用 `--budget-s` 设置总预算，CPU 默认 1800 秒。超时、基线过噪和没有有效测量分别记录为 `time_budget_exhausted`、`baseline_noise` 和 `no_valid_trial`。候选保留或程序正常退出都不能代替复测结论。

## 每轮如何选择优化方向

八卡 Codex 模式由同一个主 Agent 决定研究顺序、范围和送审时机。它可以对照 `kernel_hardware.operator_signals`、原始 CSV 和 FX 核实一处异常，也可以直接追踪全网关键路径。`observe` 获取当前实验回执，`review_pass` 一次向独立 Reviewer 提交完整方案。

通信调度可以只改一个发起点，也可自选部分成员、跨层调整或采用完整命名组。[送测前检查](graph-rsi-autonomous.md#自选范围与送测前检查)会逐一核对声明和回放位置。EP 分块还需要核对分发、专家计算、合并、逆置和反向的顺序，覆盖空分片与额外缓冲。无法维持集合通信协议的改写不得送测。

主 Agent 可以在同一会话查询成功经验和失败反例。控制器从本次任务与最近一次兼容归档中最多选出六个同父版、仅因性能未通过的候选，记录在 `performance_misses`。它会复核回执、评审、图审计、反思与已请求的采样文件。未开启候选采样时只能参考计时结果。组合需解释各实验的互补机制、冲突和反例，作为一个新层独立评审、计时和复验。旧结论和最优前缀保持不变。

## 每一轮怎样利用上一轮的 Prof

新建 NPU 任务加 `--profile-candidates` 即可启用。使用 `--measured-trials 10 --max-rounds 30` 时，目标是完成 10 个有实际图变化的有效计时，允许额外尝试以弥补编译失败等情况。预算耗尽或触发其他停止条件仍会提前结束。旧任务续跑保留原开关和状态机。

1. **先计时，再诊断。** 在已验收的版本上追加一层。用无 Prof 的训练检查稳态步时、吞吐、数值和逐卡显存。图有变化且数值通过时，即使收益不足，也单独采集候选的八卡 Prof。新部署的多 Agent 模式对完成训练、逐卡审计有效但显存增长超标的候选也做独立诊断，维持淘汰决定。真实 OOM、输入或数值不符、缺卡、采样失败时报告证据缺口，不推算缺失值。
2. **主 Agent 诊断候选。** 控制器收到初筛回执后进入 `diagnose_candidate`，以该次初筛 ID 配对当时父版。主 Agent 看候选源码和假设、两侧共同卡步、最慢卡通信等待、上下游通信组、异步流、热点核以及显存生命周期。它要解释哪一段改善、代价转到哪里、哪些证据与假设相反，再给可证伪的下一步。只有两步采样时，标明方向是否一致。证据不足写 `insufficient`。若候选进入复核，主 Agent 还要对照两组 ABBA 判定是否成立。
3. **按证据修订。** 主 Agent 和 Reviewer 能看到最近三条候选诊断。主 Agent 可选 `refine`，基于一个有潜力的落选末层源码改动一个变量，也可选 `new` 换机制。修订时只把修改后的层接到已验收的父版上。每条分支最多修订两次。数值或显存不合格、无实际改图、缺少采样文件或来源无法核验的候选不能作为修订源码。首次提案还可从同一上级目录下最近的兼容已关闭任务找正向落选样本，检查设备、经验库、父版图指纹、代码和评审回执。
4. **用实测验收。** 主 Agent 的建议不能批准发布。低于门槛就保留原父版并写入经验。通过初筛的仍要独立复验，只有复验全部通过才切换父版并重新采集。例如，重叠率提高 3 个百分点、稳态步时缩短 0.4% 的候选满足默认 0.3% 的初筛性能要求。若任一组对照波动达到 0.4%，则两组的稳态步时降幅都须严格超过这一波动才可晋级。

查看 `candidate-evidence-<初筛ID>.json` 和 `candidate-diagnosis-<初筛ID>.json` 可复查前后证据及建议。`campaign.json` 的 `candidate_diagnoses` 保存诊断，修订回执的 `hypothesis.revision_of` 指明参考来源。查阅 `api-*/sessions/lead` 中的查询和提交记录，核对后续方案引用的证据。诊断与证据会按摘要校验，断线后复用已保存的证据。

## 接入已有的 NPU 实验控制器

[主 Agent 与独立 Reviewer 的角色指令和运行流程](../graph_rsi/README.md#各个-agent-怎么做决定) · [八卡三轮候选实测](graph-rsi-overlap-validation.md) · [CPU 调查和方法库](graph-rsi-profiler-loop.md)

| 训练位置 | 启动参数 | 连接方式 |
|---|---|---|
| 当前 Linux 训练容器 | `--executor local` | 直接启动设备进程。无需传 `--npu` 或 `--container`。 |
| 已有远端训练容器 | `--npu "$NPU_HOST" --container "$NPU_CONTAINER"` | 控制器通过 SSH 在远端执行 Docker 命令。 |

两条路径均需准备好 DSV4.1 训练配方和分配给任务的八张 NPU。两者沿用相同的验收标准、经验库和历史最优重测规则。模型选择独立于执行位置。容器内启动和迁移已有经验见[本机运行说明](graph-rsi-autonomous.md#启动与续跑)。下面保留 SSH 与直连 API 的例子，准备方式见[远端设备说明](graph-rsi-npu-lead.md)。

```sh
python -m graph_rsi api-multi --backend openai --model gpt-6.3-astra --write-pass --trust-python --npu "$NPU_HOST" --container "$NPU_CONTAINER" --devices "$NPU_DEVICES" --recipe "$NPU_RECIPE" --memory runs/device-bank --max-rounds 4 --out runs/device-01
```

准备直接在训练机运行时，使用[容器内八卡启动命令](graph-rsi-autonomous.md#启动与续跑)。[原 SSH 实验设计](graph-rsi-overlap-design.md)介绍父版定位、梯度归约提前发起、同一目标复盘和自动生成的 `overlap-report.md`。

[启动器](../graph_rsi/experiment/launch.py)复用 `lead.prepare`、`DeviceTools`、设备经验库和最优链。[控制器](../graph_rsi/controller.py)负责采样、恢复、试验、复测和收尾。[主 Agent](../graph_rsi/agents/skills/npu/lead.md)诊断、选题、写 Pass 和复盘，Codex 支持[直接查 Prof](graph-rsi-autonomous.md#主-agent-怎样直接查-prof)。[独立 Reviewer](../graph_rsi/agents/skills/npu/reviewer.md) 批准后才允许回放或送测。候选失败时继续从已验收父版出发。

- CPU 与 NPU 使用不同的经验目录和验收标准。持续任务从 `--memory` 读取设备经验和最佳链。`--inherit-run` 用于已关闭的旧版单轮任务，`--profile-run` 用于兼容的已关闭持续采样任务。
- 设备任务默认预算为 43200 秒，可用 `--budget-s`、`--max-rounds`、`--measured-trials` 等控制。未设置有效测量目标时，连续 3 次提案被拒会暂停。指定 `--measured-trials` 且还没达到轮数时，允许连续尝试最多 12 次被拒的提案。此限制只用于阻止反复提交无效方案，主 Agent 仍可提前停止。静态拒绝不计入实测轮数。中断后保持原执行方式和 `--out`，加 `--resume`。控制器保留原始预算，先检查在途任务，避免重复启动。
- 设备控制器可以读取同一运行目录内预先生成的 `index-<采样编号>.json`，把 rank 0 上的通信窗口分组提供给主 Agent。按发起节点名查询时，主 Agent 还会收到对应局部子图和输入。索引须匹配父版、采样编号及报告摘要，没有索引时使用常规 MCP 查询。候选可移动范围来自静态依赖，仍需回放和八卡实测。
- 在首次启动时增加 `--profile-candidates`，会自动拉取本次父版的通信窗口索引，给合规候选增加独立八卡采样。主 Agent 拿到实际父版与候选的差异，结合最近同一父版的诊断变化和反证。内存分析可同时用 `--profile-memory`，两侧开关保持一致。额外采样会增加时间与磁盘占用，未采样的显存和步时决定验收结果。断线续跑无需重传开关。详见[采样与决策](ascend-prof-analysis.md#候选采样与决策)。
- 新建任务时可以加 `--autonomous-pass`。系统会启用候选采样，要求主 Agent 阅读当前设备版本的 HyperParallel 源码并提供可核对的引用。它可以直接调用满足条件的 HyperParallel 上游 Pass，或独立写一个新 Pass。使用独立的 `--memory` 目录，以免载入不符合自主模式要求的旧样例。不能同时传旧采样 `--profile-run`。续跑时沿用原任务设置，无需重新传该选项。源码片段会发给模型，使用前需确认外发权限。
- 角色记录在 `api-<会话编号>/sessions`，最终判断以设备任务自身的实验回执为准。只有目标被确认且经验归档完成才能视为达标。

上面的 SSH 示例可用以下命令继续。容器内任务改用[本机续跑命令](graph-rsi-autonomous.md#第四步续跑或开启下一次实验)。

```sh
python -m graph_rsi api-multi --backend openai --model gpt-6.3-astra --write-pass --trust-python --npu "$NPU_HOST" --out runs/device-01 --resume
```
