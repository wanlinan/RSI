# 角色隔离与交付记录

[返回快速启动](../README.md) · [验收计划与迭代策略](verification.md) · [案例索引](cases.md)

## 一轮如何流转

| 阶段 | 角色收到的内容 | 角色负责的输出 |
| --- | --- | --- |
| `analyze` · Leader | 固定的原始目标 | 提炼需求编号、描述、文字验收条件和约束，初始 `sources` 为空。保留明确约束，避免将参考背景、示例或估算自行升级为硬性要求 |
| `design → design_review → plan` | 可选的首轮方案检视或返工时触发的方案复审 | Developer 提交路线，Reviewer 找出风险和反例，Leader 确定方案、共享路径和回退策略 |
| `develop` · Developer | 本轮任务、历史回归项、累计约束、上次结果及持续保留的项目副本 | 代码、验收计划与脚本、配置、实测证据和必要说明。全部自测通过后送审，有未解阻塞时用 `blocked` 请求 Leader 裁决 |
| `triage` · Leader（仅阻塞时） | 原始目标、部分交付快照及阻塞依据 | 将仍可推进的工作发回 Developer，或明确所需外部条件后暂停。尝试次数耗尽时转入下一轮方案复审 |
| `review` · Reviewer | 原始目标、正式验收条件、基线、候选项目、补丁、验收计划、脚本、配置与历史问题 | 独立检视实现、项目测试和验收方法，报告触发条件、位置、依据、影响和建议。零意见也交回 Leader |
| `decide` · Leader | 原始目标、正式条件与审查文件的路径、当前代码及原始验收证据 | 独立检视验收，逐条裁决代码意见，决定局部修复、完整返工、方案复审或交付 |

首次分析固定产品要求。开发后执行 `review → decide`。局部修复在本轮增加 `attempt`，保留原候选，Reviewer 可重点检视增量。增量复核通过后还要在同一候选上进行完整终审。每次返工都复验产品要求。重复根因、未减少的阻塞和共享接口变化等风险会触发方案复审。

Developer 的 `work` 包含开放缺陷、验收缺口、设计指引及复审原因。`attempt` 是本轮尝试编号。`round` 和 `objective` 给出轮次与固定目标，`requirements` 是本轮需求，`regression_requirements` 列出历史回归编号，`constraints` 为累计约束。`previous_result` 首次调用为 `null`，后续包含上次状态、工作区位置及按需提供的说明，阻塞裁决后还包含 `previous_result.triage`。完整需求可查 `public/requirements_registry.json`。被拒绝的意见保留在裁决记录里，Developer 不接收原始检视报告。

Python 控制器负责角色调度、隔离、保存状态、检查交付格式和导出结果。正常通过时 Developer 提交 `{"status":"passed","report":null}`，需要说明已知限制时才填写 `report`。阻塞时必须写明原因和证据。控制器在 `passed` 时按 `acceptance/plan.json` 核实版本、日志和断言，为每个有效编号生成一条结果和对应证据路径。正式任务的验收脚本由 Developer 编写和执行。Leader 核查脚本与实测结果，控制器不另行执行项目验收。

### Reviewer 如何独立检视

初审和复审都会加载 [Reviewer](../.agents/skills/rsi-reviewer/SKILL.md) 内置的 [independent-code-review](../.agents/skills/rsi-reviewer/independent-code-review/SKILL.md)。Reviewer 从 `inbox/request.json` 读取原始目标，比较基线、候选项目和累计补丁，寻找高风险路径和反例。Reviewer 逐条复核 `recheck_ids`，在 `rechecks` 中给出结论与依据。新发现通过 `findings` 报告根因、影响和触发方式。

Reviewer 先根据原始目标、正式验收条件和源码推导反例，再只读检查本次候选的 `acceptance/plan.json`、`acceptance/scripts/` 和 `acceptance/configs/`。检查脚本能否捕获错误结果、断言和阈值是否合理、测试参数与对照组是否符合要求。验收缺口与代码问题一起写入 `findings`，由 Leader 裁决。完整审查、增量复查和终审均使用当次已冻结的交付快照。

控制器不会将包含开发上下文的 `requirements.json`、`development.json`、`evidence/`、开发笔记或会话交给 Reviewer。验收脚本和配置目录会完整复制，开发笔记、运行日志和结论应分别保存在私有记忆与实验目录中。回到方案复审时会清除上一份候选快照。

部署时请完整复制 `.agents/skills/rsi-reviewer/` 及其子目录。控制器将主规则写入 Reviewer 的指令，并在其只读技能目录中提供专题资料和工具。无需在容器内全局安装该技能，Leader 和 Developer 不会收到它。

### Leader 如何检视验收

在 `triage` 和 `decide` 阶段，Leader 通过 `requirements_path` 读取正式需求清单，通过 `development_path` 读取本次状态与必要说明。在 `decide` 阶段还需通过 `review_path` 读取 `review.json`，通过 `results_path` 读取本次验收的 `results.json` 并核对同目录的原始日志。控制器在本地校验这些引用文件的摘要，防止中断后复用与当前输入不符的答复。

即使 Reviewer 没有意见，Leader 也须重新对照原始目标，检查需求是否遗漏、验收断言是否有效、基线和配置是否可比、观测范围与原始证据能否支持结论。可只读复算关键数据。裁决写入当轮 `decision.json`。

- `acceptance_review.objective_covered` 表示需求是否覆盖原始目标，`summary` 说明覆盖范围和缺口。
- `acceptance_review.checks` 对每个有效需求（含回归）恰好记录一次 `id`、`passed` 和 `evidence`。缺证、冲突或不满足条件时标记失败。控制器拒绝漏项、重复或未知编号，原目标未覆盖或任何一项未通过时禁止完成。
- `decisions` 逐条裁决本轮代码意见。采纳项关联已有的 `requirement_ids`。验收缺口可以独立触发返工。历史问题用 `resolutions` 逐一处置，关闭问题需要 Reviewer 复核通过和覆盖对应要求的当次 `test_ids`。

### Developer 遇到阻塞时

Developer 先自行排查、修复并重测。源码缺少必要能力或拒绝目标配置时，Developer 负责补齐实现，在保留指定配置的前提下验证行为，不能仅删除检查。若确实需要裁决，报告应分别列出已完成的验证、仍能推进的源码或测试工作，以及实际缺少的外部条件，附上失败证据与尝试记录。

**`blocked` 是 Developer 向同一位 Leader 提出的裁决请求。** 控制器保存部分交付并进入 `triage`，此时尚未送审。Leader 在 `summary` 中说明理由，在 `blockers` 中逐项记录类别 `kind`、缺口 `detail`、依据 `evidence` 和下一步 `next_step`，再用 `action` 指明处理方式。

- **`continue`**。只要仍有源码、配置或测试可推进（`implementation`），即使同时缺资源或信息，也要继续。Leader 给出具体下一步，在 `constraints` 中列出必要的新增约束。Developer 沿用当前工作区、本轮原任务和回归项。同一轮可多次发回。
- **`pause`**。只有可推进的工作全部完成，剩余问题都依赖缺失的外部资源（`resource`）或无法推导的必要信息（`information`），才可暂停。Leader 说明需要谁提供什么，`constraints` 为空数组。补足条件后从已保存的阶段恢复。

## 谁能看到哪些文件

每个角色在独立的 `/work` 中运行，同一任务内按角色复用自己的 Codex 会话。下表是角色视角的路径。

| 路径 | 可见性与用途 |
| --- | --- |
| `public/` | 三方只读无 Git 元数据的 `baseline/`、原始目标 `objective.json` 和正式验收条件 `requirements_registry.json`。仅 Leader 和 Developer 可读 `resources.json` |
| `inbox/request.json` | 当前角色只读，控制器为每次调用写入 |
| `inbox/delivery/` | Reviewer 只读 `project/`（含项目测试）、`candidate.patch`、`incremental.patch`、`acceptance/plan.json`、`acceptance/scripts/` 和 `acceptance/configs/`。Leader 在 `triage` 读取阻塞说明和部分交付物，在 `decide` 读取候选、验收输入、当前检查日志、`results.json`、开发状态与 `review.json`。两种交接都排除 Developer 任务书及其上轮报告 |
| `memory/`、`outbox/` | 各自私有可写。角色可保存笔记，控制器将角色的结构化回复存入对应 `outbox/` |
| `workspace/project/` | 仅 Developer 可修改项目文件，`.git` 只读。其他角色通过快照检视 |
| `acceptance/`、`experiments/round-NNN/attempt-NNN/` | 仅 Developer 可访问这些工作目录。送审时控制器复制验收计划、脚本和配置供 Reviewer 和 Leader 检视，实测证据只交给 Leader |
| `/resources`、`/work/jobs/` | 配置资产时仅 Developer 可读资产，Ascend 模式下还可读本次运行的训练作业 |

角色之间不共享私有笔记、会话和正在修改的工作区。控制器的运行目录包含日志、会话和项目副本，请限制访问，避免向外分发整个目录。Codex CLI 使用启动用户的登录信息，角色隔离不提供独立的登录身份。训练环境为兼容 Ascend 驱动保留容器内的 root 身份，使用独立挂载、进程、IPC 和网络命名空间并限制系统调用。建议仅在受控环境中运行可信项目，避免挂载无关数据或凭据。

### 实际运行的 Agent 产物文件树

下图展示正式运行目录 `$RUN`。方案、同轮修复、阻塞与增量审查按实际路径生成记录。

```text
$RUN/
├── public/
│   ├── objective.json                原始任务目标
│   ├── requirements_registry.json    固定的产品需求和验收条件
│   ├── resources.json                本次可用的运行资源说明
│   └── baseline/                     启动时的项目源码快照
├── agents/<角色>/outbox/
│   └── <调用编号>.json                该角色一次调用的结构化答复
├── agents/developer/experiments/
│   ├── metrics.jsonl                验收执行器的逐次计时，控制器按开发调用汇总
│   └── round-001/attempt-001/       本次验收原始结果和日志
├── controller/
│   ├── state.json                    当前状态、轮次、阶段和错误信息
│   ├── runtime.json                  角色配置、后端、资产位置与运行参数
│   ├── findings.json                缺陷台账与复核结果
│   ├── metrics.jsonl                初始化、阶段、验收、导出耗时与调用日志编号
│   ├── retries.jsonl                 可重试故障的退避记录（发生时）
│   ├── reply-<编号>.json             格式校验通过后的阶段答复，供中断恢复
│   ├── sessions.json                 各角色恢复会话所用的标识
│   ├── logs/<调用编号>/
│   │   ├── request.json              本次发给角色的请求
│   │   ├── model.json                本轮调用的模型与推理强度
│   │   ├── events.jsonl              Codex 逐条执行事件
│   │   ├── stderr.log                本次调用的标准错误输出
│   │   └── call/
│   │       ├── schema.json           角色答复需满足的 JSON 格式
│   │       └── answer.json           Codex 返回的原始结构化答复
│   └── jobs/<作业编号>/              启用 Ascend 训练工具时生成
│       ├── command.json              启动脚本、进程数、参数和超时设置
│       ├── status.json               作业退出状态或错误
│       ├── run.log                   训练进程日志
│       └── output/                   训练脚本写出的指标和其他结果
├── designs/round-001/                方案、风险和裁决
├── attempts/round-001/attempt-001/   同轮之前已裁决候选的完整快照
├── blockers/round-001/attempt-001/   每次阻塞单独留档，裁决后有 4 个顶层文件
│   ├── requirements.json             当次 Developer 收到的任务书
│   ├── development.json              Developer 已完成的工作和阻塞依据
│   ├── triage.json                   Leader 的阻塞分类、行动和新增约束
│   ├── candidate.patch               阻塞时相对初始 HEAD 的累计补丁
│   ├── project/                      阻塞时的部分项目快照
│   ├── acceptance/                   当次脚本和配置快照
│   └── evidence/                     当次已有的实测证据
├── deliveries/round-001/             本轮最新候选及其审查记录
│   ├── requirements.json             本轮需求、回归项、约束和上次结果
│   ├── development.json              状态、按需提供的说明和控制器归档的逐项结果
│   ├── review.json                   Reviewer 的独立检视报告和代码意见
│   ├── decision.json                 Leader 的验收结论、逐条裁决和下轮要求
│   ├── candidate.patch               送审时相对初始 HEAD 的累计补丁
│   ├── incremental.patch             相对上一个送审版本的增量补丁
│   ├── project/                      送审项目快照
│   ├── acceptance/
│   │   ├── plan.json                检查依赖、执行方式和断言
│   │   ├── scripts/                  Developer 编写的验收脚本
│   │   └── configs/                  验收脚本使用的配置
│   └── evidence/
│       └── attempt-001/              results.json 和检查日志
└── final/                            完整终审并通过验收后导出
    ├── findings.json                 最终缺陷台账
    ├── metrics.jsonl                 截至成功导出的完整计时记录
    ├── summary.md                    Leader 最终总结
    ├── accepted.patch                最终接受的累计补丁
    ├── project/                      最终项目快照
    ├── acceptance/                   最终验收脚本和配置
    ├── evidence/                     最后一轮交付的证据
    │   └── self-test.md              仅在导出时根据通过验收的候选生成
    └── review_history/round-001/     送审记录和可选的增量检视记录
        ├── revisions/attempt-001/    同轮局部修复前的审查与裁决
        └── attempt-001/              每次阻塞另存对应的 3 个 JSON
```

历史材料的数量随方案复审、尝试次数和阻塞次数变化。仓库案例只供阅读与复核，未包含恢复运行所需的全部文件。

归档 `development.json` 中的证据路径相对于 Developer 工作目录。给 Leader 的同名文件只保留状态和必要说明，逐项检查直接核对 `results.json` 与原始日志。查看交付快照时，将 `experiments/round-001/` 前缀替换为同轮的 `evidence/`。完整作业日志保留在 `controller/jobs/`。RSI 不会自动修改源仓库、提交或推送。对于非空补丁，可先在与基线一致的干净仓库中检查能否应用。

```sh
git -C "$REPO" apply --check "$RUN/final/accepted.patch"
```
