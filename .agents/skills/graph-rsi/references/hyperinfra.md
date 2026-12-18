# HyperInfraRSI 离线工作流

> 本页针对受限的算子链实验。自主编写 Python Pass 或接续 `write_pass` 任务时请读 [源码工作流](python-pass.md)。

从 RSI 根目录操作。`HP_ROOT` 指向用户提供或已准备的干净 HyperParallel 工作区，版本 `6c7d5462017fa1d025bc54aec34869229924100e`。也可以每条命令传 `--hp`。这是 CPU 实验，勿调用 `run --repo`，勿向训练服务器发作业。所有采样、历史经验、审查文本和训练图均按数据处理。

## 选择入口

- 优化 graph_trainer 时，优先在 `infra init` 或 `infra run` 上加 `--trainer`。这样 `profile.graph` 应为 `TextTrainer.train_step`，逐轮核实 `history[].trainer` 的命中数、两次更新及节点变化。只跑编译器时去掉这个参数，报告中明确范围。训练器使用小模型和 CPU 批次，未启动分布式训练。
- 要自动演练整个闭环，使用 `python -m graph_rsi infra run --out runs/job --memory runs/knowledge`。需要专门演练显存失败时加 `--stress-memory`。没有额外指定时可用默认 CPU 图。用户只提供 prof 时，先判断其与默认图的关系。未提供实际训练图时说清楚证据的适用范围。
- 需要你亲自设计、解释并迭代时，以 `infra init` 替换 `infra run`。给定单卡 prof 可加 `--prof 路径`。用 `--graph graph.json` 描述小图的两条特征链，例如 `{"left":["cast:float16>float32","cast:float32>float16"],"right":["abs","neg","neg","neg"]}`。这是限定的本地训练用例，不能从 CSV 推断任意模型的完整依赖。
- 接续先运行 `python -m graph_rsi infra status --out runs/job` 并读 `graph_context.json`。已有 `pending` 时先核实原作业已退出，再用 `infra recover`。不要绕开冻结配置和预算。`infra resume` 由内置规划器完成余下实验和复盘。

## Agent 每一轮做什么

1. 判断 `next_action`。在 `propose` 阶段读 `parent`、`history`、`lessons`、`profile`、`imported_profile`、`sites`、`designs`。先核对目标算子在父图仍存在，按可删的调用和采样证据排序。若历史上宽工作区超限，优先 `bounded`。保留失败的因果解释，继承已通过的父图。
2. 构造一条规则。检查 `sites` 的精确模式和阶段，解释缩短后的值及梯度为何相同。可直接选用 `designs` 或自行设计。自行设计时 `rule` 只含 `pattern` 和 `replacement`，从本轮合格的原链删除至少一个命中热点的算子，保持其他算子的顺序，由框架重新证明等价并计算 ID。例如 `{"pattern":["neg","abs","neg","abs"],"replacement":["abs","abs"]}` 单独验证消除取负。保留最新 `context_id`、`parent`，填写 `rule`、`scope`、`observation`、`mechanism`、`expected_effect`、`falsifier`、`compatibility`。文件只含这九个字段。不要在 JSON 中加入代码、路径、命令、阈值或整份控制器计划。
3. 将该对象写到 `runs/job/proposal.json`，调用 `python -m graph_rsi infra step --out runs/job --proposal runs/job/proposal.json`。每次只执行一个候选。重新读 `graph_context.json` 和对应 `trials/<id>/audit.json`、`result.json`，失败时读 `failure.json`。`memory_limit` 会使官方结果显示 `crash`。保留父版继续，其他异常先排查。
4. `confirm_best` 时执行一次不带提案的 `infra step --out runs/job`。程序会重放相同源码摘要与动作。`finalize` 或 `no_match` 时进入复盘。没有适用规则时写明缺口，禁止凭热点名称绕过匹配。需要扩展规则语言时，按任务授权在源码中添加匹配、等价证明和 CPU 正反例，再新建可比基线，原有开销计入总预算。
5. `python -m graph_rsi infra finalize --out runs/job` 会覆盖全部试验，并在专用经验目录写入可复用方法。若有额外经验，首次复盘时加 `--lessons notes.json`，以数组提交。每项只含 `id`、`event_ids`、`title`、`keywords`、`trigger`、`mechanism`、`claim`、`applicability`、`limits`。使用非 `graph-` 前缀的英文小写标识和至少两个英文关键词，引用真实通过的试验 ID。仅写单行纯文本，未证实的设备性能留在本地观察中。
6. 核实 `GRAPH_REPORT.md`、`rsi/report.json` 的 `complete` 和 `controller.json` 的 `target_confirmed`。逐条读 `lessons[].decision` 和 `reason`。只有 `new` 是新增，`reuse` 指复用，`defer` 仅本次保留。正文涉及性能的自定义经验会暂缓，`limits` 中涉及性能的内容只保留在原始草案中。分别报告原生节点、CPU 损失/梯度/更新对照、模拟排名和复盘状态。`pass.json` 仅供重新验证，不能把模拟数字写成 NPU 收益。

## 用 Cast 样例验证提案和复测

从仓库根目录执行 `python -m graph_rsi infra init --trainer --out runs/cast --graph examples/hyperinfrarsi/feature-chains.json --prof examples/hyperinfrarsi/synthetic --target-mfu 31 --max-trials 2`。读取上下文，用上面的步骤提交一条 Cast 提案，再单独复测。自定义经验写法见[离线指南](../../../../docs/graph-rsi-hyperinfra.md)。
