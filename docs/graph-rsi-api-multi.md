# Graph RSI 的 API 多 Agent 实验

**想让 Graph Agent 自己写新 Pass，可直接看 [从 prof 生成 Python Pass](graph-rsi-pass-author.md)。** 启用 `--write-pass` 后，Graph Agent 读取训练器采样和当前 FX 联合图，提交完整的 `rewrite(gm)` 源码。Reviewer 审查后，受信任的 CPU 训练进程验证代码。下面先介绍默认的配置模拟模式。

用一轮显存超限的实验说明这套系统怎么工作。通信开发者想提前取回参数，初筛从 101 ms 降到 95.95 ms，但有一张卡多用了 1536 MiB。Python 拒绝该候选。复盘角色将“缩小预取预算”传给规划者，下一轮换成显存开发者。它把在途上限从 0.25 GiB 降到 0.0625 GiB，重新送审、测量和复测。

以上数字来自本地模拟。默认模式共用原有 [Agent 实验控制器](../graph_rsi/agent/controller.py)，源码模式复用 [HyperParallel 离线控制器](../graph_rsi/infra/campaign.py)。下文介绍[模型配置](#在控制器上配置模型)。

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
| [profiler](../graph_rsi/multi/skills/profiler/SKILL.md) | prof 摘要和 FX 匹配位置 | 热点方向与证据 |
| [planner](../graph_rsi/multi/skills/planner/SKILL.md) | 诊断、上一轮观测、复盘建议、可用角色、剩余轮数 | 选开发者或停止，并说明依据 |
| [comm](../graph_rsi/multi/skills/comm/SKILL.md) | 任务、父版、通信占比和合法通信选项 | 预取、归约重叠或分桶 |
| [memory](../graph_rsi/multi/skills/memory/SKILL.md) | 任务、父版、上轮峰值增量、显存上限 | 0.0625 或 0 GiB 预取预算 |
| [graph](../graph_rsi/multi/skills/graph/SKILL.md) | 任务、父版、算子、FX 位置和合法选项 | 追加一条有匹配证据的 FX 规则，或选择 ACLGraph 捕获策略 |
| [reviewer](../graph_rsi/multi/skills/reviewer/SKILL.md) | 父版和候选差异、提案、证据、显存风险和验收门槛 | 同意送测或拒绝，并给出理由 |
| [reflection](../graph_rsi/multi/skills/reflection/SKILL.md) | 框架给出的初筛、命中、显存、数值、复测、晋级信息 | 下轮方向或停止，以及一条教训 |

### 上下文、Skill 和工具权限怎么分开

1. [编排器](../graph_rsi/multi/runner.py) 为每个角色创建本次运行独有的会话 ID，单独读取它的 `SKILL.md`。每次调用只带该角色最近三次已校验的输出和当前允许读取的字段。跨角色传递表中列出的结果，其他会话消息和推理项不会整体转发。
2. [API 客户端](../graph_rsi/multi/client.py) 使用独立请求，设置 `store=false`，不使用 `previous_response_id` 或共享会话。第一次请求只能读证据，第二次带上同一角色的工具返回值，只能提交。每步只向模型提供一个严格函数定义。完整响应项只在本次调用过程中保留。协议可参考 [OpenAI 工具调用说明](https://developers.openai.com/api/docs/guides/function-calling)。
3. 每次角色执行都有一个新的本地 [MCP 服务进程](../graph_rsi/multi/server.py)。控制器通过 stdio 完成初始化、工具发现和调用，把授权视图放在初始化参数里。模型没有原始 JSON-RPC 通道。服务端检查工具名、顺序、字段集合、枚举和文本长度，不能切换角色、越权读、改门槛、执行 Shell 或反复提交。参见 [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-06-18/server/tools)。
4. 默认模拟模式中，模型只提交选项名和证据。Python 决定候选配置、绑定当前 `context_id`、检查是否已有相同实验，调用原有 [proposal.resolve](../graph_rsi/agent/proposal.py) 和 [controller.step](../graph_rsi/agent/controller.py)。只有显式启用 `--write-pass --trust-python` 才会运行生成的 Python 源码。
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

只有显式指定 `--backend openai` 才会发出模型请求。选择支持 Responses API、严格函数调用和无状态推理项传递的模型。通过本机密钥管理工具设置环境变量，不要把密钥写入源码、命令行或 Skill。

| 配置项 | 优先级从高到低 |
|---|---|
| 模型 | `GRAPH_RSI_<ROLE>_MODEL` → `--model` → `OPENAI_MODEL` |
| 密钥 | `GRAPH_RSI_<ROLE>_API_KEY` → `OPENAI_API_KEY` |

`<ROLE>` 可取 `PROFILER`、`PLANNER`、`COMM`、`MEMORY`、`GRAPH`、`REVIEWER`、`REFLECTION`。例如为审查者设置 `GRAPH_RSI_REVIEWER_MODEL` 和 `GRAPH_RSI_REVIEWER_API_KEY`。如果每个角色都必须使用自己的密钥，可取消全局回退并分别配置。源码模式只启用 profiler、planner、graph、reviewer、reflection。启动时会检查参与角色有无可用设置，不检查各密钥是否互不相同。

```sh
python -m graph_rsi api-multi --backend openai --max-rounds 1 --out runs/team-api
```

上面的命令使用真实模型决策，实验侧仍是模拟。若要根据 CPU 训练采样直接生成 Python，先阅读[源码执行边界](graph-rsi-pass-author.md#先复现)。完整一轮通常发出 10 次请求，可能产生费用。发送的内容包括角色 Skill、该角色的近期输出和授权证据。源码模式还会把图结构、性能摘要和代码送给对应角色。异常时不会静默改用离线策略。

`sessions/<角色>/session.json` 汇总已收到的响应数和 API 返回的 token 用量。未收到响应的请求无法在本地确定实际消耗。离线模拟的调用次数不会产生模型费用。
