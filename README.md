# RSI · 从一个目标到可检视的代码交付

在 Linux 上给 RSI 一份本地 Git 仓库和一条任务目标。Leader 拆解需求与验收条件，Developer 编写测试、开发和实测，Reviewer 独立检视代码与验收方法。Leader 根据原始目标裁决，决定继续迭代、等待外部条件或导出 `final/`。开发使用独立副本，源仓库保持原样。

RSI 固定产品需求，按缺陷跟踪修复。Developer 在沙箱内执行验收计划，控制器核对原始日志并生成逐项结果。局部修复可在同一轮完成，交付前必须经过独立完整审查。参阅[验收计划与迭代策略](docs/verification.md)。

[安装](#安装) · [运行第一个任务](#运行第一个任务) · [配置模型](#配置模型) · [状态与恢复](#状态与恢复) · [Ascend 八卡训练](#ascend-八卡训练) · [角色隔离与交付记录](docs/workflow.md) · [案例索引](docs/cases.md)

## 复制到Codex，一键启动

在 Codex 中打开**要开发的项目**。点击下方链接，复制代码块，替换 `【】` 中的内容后发送。

| 场景 | 复制哪份 Prompt |
| --- | --- |
| 首次使用，希望 Codex 负责部署、跟踪和交付 | [通用版](prompts/general.md)，只填开发需求 |
| 熟悉 RSI，想用几句话启动任务 | [极简版](prompts/minimal.md)，只填开发需求 |
| 需要真实八卡 NPU 验收 | 复制[通用版](prompts/general.md)，再追加 [Ascend 八卡补充版](prompts/ascend-8npu.md)，填好环境信息后一起发送 |

RSI 需要可用的 Linux 环境和已登录的 Codex CLI。启动任务会产生模型用量，八卡预检还会占用已分配的设备。请勿在 Prompt 中填写密码、密钥或登录凭据。

## 安装

普通项目不需要 NPU 或指定名称的容器。准备 **Linux、Python 3.10+、Git、Codex CLI 和 bubblewrap**。控制器仅使用 Python 标准库。运行环境需要允许用户、PID 和 IPC 命名空间以及只读挂载。Codex CLI 需要支持 `exec resume`、`--output-schema` 和账号可用的模型。

在克隆或解压后的 RSI 根目录运行以下命令。保留隐藏的 `.agents/` 目录。

```bash
bash install.sh
export PATH="$HOME/.local/bin:$PATH"
rsi --doctor
```

安装器把程序和 23 个必需的 Skill 文件部署到 `~/.local/lib/rsi/<版本摘要>/`，生成 `~/.local/bin/rsi`，随后自动检查环境。它不联网安装系统依赖、不请求 sudo、不写 shell 配置，也不复制认证文件、运行记录或案例。**安装成功只代表文件就绪。** 如依赖或登录缺失，安装器打印修复建议，`rsi --doctor` 仍会返回非零。

- **登录**。在运行 RSI 的同一 Linux 用户下执行 `codex login`、`codex login status`。需要可挂载的 `$CODEX_HOME/auth.json`，默认在 `~/.codex/`。只有系统密钥环中的登录状态不够。不要把账号文件放进仓库、任务或模型配置。
- **隔离**。优先使用原生 Codex 可执行文件，并保留其配套的 `codex-resources`。若使用包装脚本，确认隔离探测 `codex-sandbox` 通过。系统提供的 `bwrap` 和 CLI 自带的版本均可使用。检查受限时请更换为支持所需隔离的 Linux 环境。
- **自定义安装**。用 `PYTHON=/path/to/python3 bash install.sh --prefix "$HOME/tools"` 选择解释器与前缀，再使用 `"$HOME/tools/bin/rsi"`。更新时再次运行安装器，旧版本和运行目录会保留。若已有无关的同名文件，请换用独立前缀。
- **源码方式**。可以跳过安装，把下文的 `rsi` 替换为 `python3 /path/to/RSI/rsi.py`。安装与源码方式使用同一入口。原生 Windows 不支持角色隔离。

## 运行第一个任务

以下示例创建一个临时 Git 项目，写入初始提交后开始一次真实角色调用流程。需要可访问模型的网络和已登录账号，可能产生模型用量。只想检查环境时，执行到 `--doctor` 即可。

```bash
set -e
DEMO=$(mktemp -d)
REPO="$DEMO/project"
RUNS="$DEMO/runs"
git init -q "$REPO"
printf '# Math demo\n' > "$REPO/README.md"
git -C "$REPO" add README.md
git -C "$REPO" -c user.name=Demo -c user.email=demo@example.org commit -qm "Initial commit"
cat > "$DEMO/task.json" <<'JSON'
{
  "requirement": "在项目根目录新增 math_utils.py，实现支持负数的 add(a, b) 函数，并验证结果。"
}
JSON
rsi --doctor --repo "$REPO" --runs "$RUNS"
rsi "$DEMO/task.json" --repo "$REPO" --runs "$RUNS" --rounds 5
```

使用现有项目时，把 `--repo` 指向本地仓库根目录，按 [任务模板](task.example.json) 只填 `requirement` 非空字符串。程序以启动时的 Git HEAD 为基线，未提交的更改不进入副本。当前支持普通文件和可执行文件，不支持符号链接和子模块。目标项目本身的依赖由运行者准备。

正式任务和八卡预检都会自动检查环境。发现阻断项时会在启动角色前退出。成功启动后，第一行标准输出为本次独立的运行目录，后续显示角色、阶段和调用编号。每次新任务使用新目录，只有 `--resume` 会继续已有会话。

## 配置模型

默认沿用原版三个角色的 `gpt-6.3-astra` 和 `ultra`。如果账号没有权限，使用可用组合。下面是配置结构示例，请替换示例模型名，并核对账号支持的推理强度。

```json
{
  "model": "your-default-model",
  "effort": "high",
  "roles": {
    "leader": {"effort": "medium"},
    "developer": {"model": "your-development-model"},
    "reviewer": {"model": "your-review-model", "effort": "high"}
  }
}
```

可以从 [config.example.json](config.example.json) 开始编辑。只读取 `--config` 显式指定的文件。优先级从高到低依次为全局命令行覆盖、角色字段、文件顶层字段、内置默认值。配置不接受密钥、服务地址或任意命令。未知字段与重复键会报错。

```bash
rsi --doctor --config config.json --json
rsi task.json --repo "$REPO" --runs "$RUNS" --config config.json
# 如果三方统一使用同一模型，也可以直接指定
rsi task.json --repo "$REPO" --runs "$RUNS" --model your-model --effort high
```

`--doctor` 检查本机登录、CLI 能力和隔离后的可执行性，打印解析出的角色配置。它不会发送模型请求，也不能确认远端模型权限、配额或网络连通性。实际调用不会静默切换模型。每次角色调用的最终配置记在 `controller/logs/<调用编号>/model.json`。

## 从旧版升级

原来的 Intake 已更名为 **Leader**，负责需求分析、阻塞裁决和最终验收。新任务使用 `roles.leader`、`agents/leader/` 和 `rsi-leader`。旧配置仍可使用 `roles.intake`，同一份配置不能同时指定两个名称。

先确认旧控制器和训练作业已结束。首次用新版 `--resume` 继续未完成的角色调用时，控制器会在运行目录锁内迁移旧角色工作区、技能缓存、Codex 会话目录及线程标识，保留原记忆和历史交付。遇到新旧目录或会话键并存时会报错，防止覆盖。查询状态、检查已完成的任务和单独恢复导出不会迁移角色目录。

旧版未完成任务首次恢复时保留已登记的需求与工作区，将历轮已采纳的代码意见转入缺陷台账，交由 Reviewer 复核。使用旧格式且尚在 `review` 或 `decide` 的候选需要 Developer 补齐验收计划并重新验证。已批准的导出仍可离线完成。

## 状态与恢复

把第一次运行输出的目录赋给 `RUN`。状态查询不启动角色，不要求重新登录。

```bash
RUN=/path/to/runs/rsi-xxxxxxxx
rsi --status "$RUN"
rsi --status "$RUN" --json
rsi --resume "$RUN"
# 如果已达到轮数上限，在原目录提高总上限
rsi --resume "$RUN" --rounds 10
```

任务完成、暂停、中断或达到上限时，终端自动打印各轮、各次尝试、阶段和验收检查的耗时，以及各角色、控制器和累计执行时间。`rsi --status "$RUN"` 可再次查看，`--json` 的 `timing` 字段便于进一步统计。原始记录在 `controller/metrics.jsonl`，完成后随 `final/metrics.jsonl` 交付。验收时间已包含在开发阶段，暂停等待恢复的时间不计入累计执行。[计时口径和日志字段](docs/verification.md#结果与测量)

|状态|下一步|
|---|---|
|`ready` / `running`|查看 `controller/logs/`。原进程意外退出后可在同目录恢复。目录锁阻止两个控制器同时写入。|
|`paused`|阅读 `blockers/round-*/attempt-*/triage.json` 或 `designs/round-*/plan.json`。补齐 Leader 指明的外部条件后显式恢复。|
|`budget_limit`|用 `--budget-minutes` 增加累计调用预算后恢复。|
|`round_limit`|提高 `--rounds`，保留原有轮次、会话和记录。|
|`error`|先查 `controller/state.json`、最近一次 `stderr.log`、`events.jsonl` 和训练作业回执。修复环境后继续。|
|`completed`|检查 `final/summary.md`、`accepted.patch`、`project/`、`acceptance/`、`evidence/` 和 `review_history/`。再次恢复不会重跑角色。|

**自动重试有明确边界。** 在还没有工具活动、训练请求或答复时，CLI 报告可识别的临时断流、连接失败或部分 429/5xx 响应，控制器默认额外尝试两次。首次等待 5 秒，随后加倍，上限 300 秒。每次调用有独立日志，重试写入 `controller/retries.jsonl`。认证和配额错误、角色超时、无效答复、证据缺失、验收失败或 Leader 暂停不会被当成临时故障自动重试。训练结果继续由 Developer 与 Leader 处理。

**恢复使用同一个运行目录。** `controller/runtime.json` 记录生效的模型、后端、资产位置和预算。正常恢复无需再提供模型配置文件、任务文件或目标仓库。禁止中途改换角色模型、后端、资产目录或设备顺序。旧版运行没有这份配置时，须重新传入原后端、资产参数和足够的总轮数。原始资产内容应保持一致。

控制器保存通过格式校验的答复。若答复落盘后在快照阶段被中断或磁盘写满，恢复时先核对阶段和请求，匹配后可沿用答复并重新执行校验。若上次尚未持久化答复，恢复可能重新调用该角色。恢复前确认旧进程与训练任务已结束。已获批准的导出中断可在本地文件完整时离线恢复。没有进入正式状态的初始化失败或单独的 `probe-*` 预检需要重新启动。

|选项|默认值|含义|
|---|---:|---|
|`--rounds`|5|总轮数上限，同轮尝试达到上限后进入下一轮|
|`--max-attempts`|3|每轮最多尝试次数，包含首次开发|
|`--design-review`|关闭|首次开发前先提交并评审方案，后续仍会按风险触发复审|
|`--budget-minutes`|0|累计角色调用时间上限，0 表示无限制，在两次调用之间检查|
|`--timeout`|7200|每次角色调用的秒数，包含等待训练的时间|
|`--retries`|2|每次角色调用额外的传输重试上限，0–5，0 表示关闭|
|`--retry-delay`|5|首次重试等待秒数，1–300|
|`--min-free-gib`|0|启动或恢复前的最低可用磁盘空间，单位 GiB。检查不预留空间，长期任务需持续关注磁盘|

命令返回 0 表示相应操作成功，1 表示暂停、达到轮数或时间预算上限、或八卡预检未通过，2 表示参数、环境或执行错误，130 表示收到中断。查询命令返回 0 代表成功读取状态，请同时查看 `status` 字段。

## Ascend 八卡训练

在已分配设备的单机 Linux 容器内运行。容器名称、SSH 地址、训练资产和工作目录由使用者决定。RSI 不登录主机、不申请设备、不自动安装驱动。启用 `--backend ascend` 后，只有 Developer 通过 `/npu.py` 发起设备作业。

1. 在受控容器内以 root 启动，具备 `unshare`、`mount`、`chroot`、`libseccomp.so.2` 以及所需的挂载和网络命名空间权限。只对可信代码开放训练环境。
2. 安装匹配的驱动、CANN、PyTorch 和 torch_npu，加载 CANN 环境并设置 `ASCEND_HOME_PATH`。保留标准驱动路径 `/usr/local/Ascend/driver`。Python 环境、输入与运行目录都放在 `/tmp` 之外。
3. 按分配顺序设置 `ASCEND_RT_VISIBLE_DEVICES`，包含八个不同十进制编号，逗号分隔且无空格。用 `npu-smi info -m` 确认逻辑、物理编号一致且能映射到板卡。无法确认映射时停止，避免按固定的每板芯片数猜测。作业会检查板卡空闲并尝试加锁，等待时间由 `RSI_DEVICE_WAIT` 设置，默认 1200 秒。
4. `--assets` 提供只读模型配置、分词器和训练数据，可在其中用 `config.yaml` 说明布局。它和 `--runs` 必须是互不包含的独立目录。按实际情况设置下列路径。

```bash
REPO=/workspace/target
ASSETS=/workspace/inputs
RUNS=/workspace/rsi-runs
: "${ASCEND_RT_VISIBLE_DEVICES:?请先设置已分配的八个设备编号}"
opts=(--backend ascend --assets "$ASSETS" --runs "$RUNS" --config config.json)
rsi --doctor --repo "$REPO" "${opts[@]}" &&
rsi --preflight "${opts[@]}" --timeout 3600 &&
rsi task.json --repo "$REPO" "${opts[@]}" --rounds 10 --timeout 43200
```

使用默认模型时可以从 `opts` 删除 `--config config.json`。上例使用 Bash。环境诊断不申请设备，也不执行训练。独立的 `--preflight` 会真实调用 Developer 做八卡 HCCL、前后向和三步 SGD 验证，成功写入 `probe-*/verified.json`。用 `&&` 确保预检通过才开始正式任务，直接启动正式任务不会自动跑八卡预检。设备锁不能代替集群调度器。

旧版 `--wln` 仅作为兼容别名保留，内置 Skill 的原始文字不变。新脚本统一使用 `--backend ascend`。详见 [Developer 训练工具](docs/ascend.md)。

## 如何检查交付

初审和复审自动加载内置独立检视技能。Reviewer 对照原始目标和正式验收条件，只读检视基线、候选代码、项目测试、补丁、验收计划、脚本和配置。开发报告、私有对话、实验日志和自测结论不随快照交给 Reviewer。Leader 按文件路径读取正式验收条件和本次审查意见，核对原始结果与日志并逐项裁决。Developer 仅在有必要说明的事项或遇到阻塞时填写报告。最终导出时生成 `final/evidence/self-test.md`。[角色可见范围及记录目录](docs/workflow.md) 说明了完整信息流。每个角色复用独立会话，使用同一启动用户的 CLI 登录。整个运行目录包含私有记录，分享前请检查交付内容。

- [Host Engram 整图混精训练](examples/dsv41-host-engram/README.md) 记录 8 轮开发和 35 项需求验收。
- [DSV4.1 整网 MFU 优化](examples/dsv41-mfu/README.md) 记录 9 轮开发与 30 项验收。第 8 轮八卡独立确认相对提升 12.390935%，第 9 轮只修改测试。

案例来自此前的实际实验，供阅读和复核。它们不包含完整运行目录、设备、登录身份或训练资产，不能直接用作 `--resume` 输入。

维护者可以在仓库根目录执行 `python3 -B -m unittest discover -s tests -v`。测试使用临时目录和模拟角色验证部署、恢复、隔离与验收约束，不会启动真实模型或训练作业。
