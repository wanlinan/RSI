# RSI · 固定目标的自主开发与检视

用户提供一条开发目标。Intake 拆解目标并制定文字验收条件，Developer 自行写脚本、实现、运行验收和修复，Reviewer 检视通过自测的交付物。每轮都由 Intake 对照原始目标裁决检视意见。只有 Intake 确认无需继续修改，才生成 `final/`。

## 快速启动

Intake、Developer 和 Reviewer 的每次 Codex 调用都由 `agents.py` 指定模型 `gpt-6.3-astra` 和推理强度 `ultra`，包括预检与会话恢复。运行环境的 Codex CLI 和账号需要支持这组设置。控制器不会在调用失败后改用其他模型或强度。

在 Linux 上准备 Python 3.10+、Git、已登录且支持 `exec resume` 和 `--output-schema` 的 Codex CLI，以及可用的 bubblewrap（`bwrap`，也可由 CLI 附带）。运行环境须允许创建隔离所需的命名空间和挂载。控制器只依赖 Python 标准库。以下命令在 RSI 目录执行。

1. 将目标项目检出到本地，确认所需版本已提交。`--repo` 接受本地 Git 仓库路径，默认是当前目录。控制器从启动时的 `HEAD` 创建独立副本并移除远端，未提交的改动不会进入基线。当前只支持普通 Git 文件，不支持符号链接和子模块。
2. 复制 `task.example.json` 为 `task.json`，只填一个非空字符串字段 `requirement`。可在目标里写明精度、性能等业务约束，无需另交测试命令。

```json
{
  "requirement": "在项目根目录新增 math_utils.py，实现支持负数的 add(a, b) 函数。"
}
```

3. 运行普通项目任务。需要八卡训练的项目请用下一节的命令。

```sh
REPO=/workspace/target
RUNS=/workspace/rsi-runs
python rsi.py task.json --repo "$REPO" --runs "$RUNS" --rounds 1
```

第一行打印本次运行目录 `rsi-*` 的绝对路径，随后打印角色、阶段和调用编号。`--runs` 默认是 `runs/`。`--rounds` 默认 5，表示允许的总轮数。`--rounds 1` 允许 Developer 在首轮内多次修复、重测和请求 Intake 裁决阻塞。只有检视后 Intake 要求返工才进入下一轮。`--timeout` 默认 7200 秒，分别限制每次角色调用，包含该角色等待训练的时间。

## 在 wln 容器中先做八卡预检

在已获授权、已分配设备的 **wln 容器内** 执行命令。`--wln` 启用 Developer 专用训练工具，不负责登录或创建容器。请事先确认以下条件。

- 容器内的启动进程具有 root 身份，可运行 `unshare`、`mount`、`chroot`，可使用 `libseccomp.so.2`。容器内可访问已分配的 Ascend 设备、驱动和 `npu-smi`，已加载 CANN 环境（含 `ASCEND_HOME_PATH`），所用 Python 环境可导入 `torch` 和 `torch_npu`。
- `ASCEND_RT_VISIBLE_DEVICES` 由实际分配决定，值为八个不同的十进制设备编号，按使用顺序用英文逗号连接，不含空格。工具会尝试锁定设备并检查板卡空闲状态，默认最多等待 1200 秒，可通过 `RSI_DEVICE_WAIT` 调整。
- `--assets` 指向独立的只读输入目录，按任务准备模型配置、分词器、数据及其他离线资产。可用 `config.yaml` 说明资源布局，训练脚本中以 `/resources` 引用。`--assets` 和 `--runs` 选用 `/tmp` 以外的独立真实路径，不得互相包含。请只放本任务需要的材料。

```sh
REPO=/workspace/target
RUNS=/workspace/rsi-runs
ASSETS=/workspace/task-assets
: "${ASCEND_RT_VISIBLE_DEVICES:?请先设置已分配的八卡编号}"
python rsi.py --preflight --wln --assets "$ASSETS" --runs "$RUNS" &&
python rsi.py task.json --repo "$REPO" --wln --assets "$ASSETS" \
  --runs "$RUNS" --rounds 1 --timeout 14400
```

预检与正式任务是两个独立会话。上面的 `&&` 使预检失败时停止，单独启动正式任务不会自动执行预检。

预检让 Developer 通过训练工具运行仓库自带的 `preflight.py`。控制器检查脚本是否保持原样、进程退出码以及八个 rank 的记录，包括 HCCL 后端、三步 SGD、损失下降和预期权重。成功时在 `probe-*/verified.json` 记录作业编号和逐卡数据。预检仅验证这条八卡训练通路，具体模型、精度和显存目标仍由 Developer 在正式任务中验证。

预检失败时，先查看 `probe-*/controller/preflight.json` 里的 Developer 报告，再查 `controller/jobs/<作业编号>/status.json`、`run.log` 和 `output/rank-*.json`。若角色尚未启动或没有提交作业，查看终端报错和 `controller/logs/<调用编号>/stderr.log`。

### Developer 如何使用 NPU

普通角色 shell 不直接挂载 NPU。启用 `--wln` 后，只有 Developer 能把自编脚本放在 `/work/acceptance/scripts/`，从自己的 `/work` 发起以下类型的调用。这里的文件名仅为示例。

```sh
python /npu.py --ranks 8 --timeout 1800 train.py
python /npu.py --baseline --ranks 8 --timeout 1800 train.py
```

默认用本轮代码，`--baseline` 切换到原始基线。`--ranks` 支持 1、2、4、8 个本机分布式进程，0 表示直接运行 Python 并保留八卡可见。脚本参数放在文件名之后。单次作业超时为 1 至 7200 秒，默认 1800 秒。

训练进程在单独的命名空间中运行，仅启用本机回环网络。`/project`（工作目录）、`/acceptance`、`/resources` 和 `/jobs` 只读。持久输出写入 `/output`（`$RSI_OUTPUT`），临时文件写入 `/tmp`。Developer 可从 `/work/jobs/<作业编号>/` 读取命令、退出状态、日志和输出，再挑选必要证据放进当轮实验目录。分卡占用检查在进入训练环境前执行。训练环境内可能无法调用 `npu-smi info`，可用框架内的逐卡峰值统计等接口记录资源用量。作业退出码仅表示进程执行结果。

## 一轮如何流转

| 阶段 | 角色收到的内容 | 角色负责的输出 |
| --- | --- | --- |
| `analyze` · Intake | 固定的原始目标 | 提炼需求编号、描述、文字验收条件和约束，初始 `sources` 为空。保留明确约束，避免将参考背景、示例或估算自行升级为硬性要求 |
| `develop` · Developer | 本轮任务、历史回归项、累计约束、上次结果及持续保留的项目副本 | 代码、验收脚本和配置、实测证据、逐项报告。全部自测通过后送审，有未解阻塞时用 `blocked` 请求 Intake 裁决 |
| `triage` · Intake（仅阻塞时） | 原始目标、部分交付快照及阻塞依据 | 将仍可推进的工作发回 Developer，或明确所需外部条件后暂停。两种情况均保留当前轮次 |
| `review` · Reviewer | 当轮交付快照、原始基线、有效需求 | 检视累计代码、脚本、证据和回归情况，给出带编号、位置、依据和建议的问题清单。零意见也交回 Intake |
| `decide` · Intake | 原始目标、交付快照和检视意见 | 逐条决定采纳或拒绝并说明理由。将采纳项转化为新需求和文字验收条件，用 `sources` 关联意见编号。无需修改时确认完成 |

Developer 每次收到相同的顶层字段。`round` 和 `objective` 给出轮次与固定目标，`requirements` 是本轮需求，`regression_requirements` 列出历史回归编号，`constraints` 为累计约束。`previous_result` 首次调用为 `null`，后续包含上次报告和工作区位置，阻塞裁决后还包含 `previous_result.triage`。完整需求可查 `public/requirements_registry.json`。被拒绝的意见保留在裁决记录里，Developer 不接收原始检视报告。

Python 控制器负责角色调度、隔离、保存状态、检查交付格式和导出结果。`passed` 必须对每个有效需求（含回归项）提交一条通过记录，引用存在且非空的脚本与当轮证据。控制器还检查意见裁决是否完整、采纳项是否映射到新需求。**正式任务的验收脚本由 Developer 编写、发起并判定，控制器不另行执行项目验收。** 仅有文件和通过标记无法证明数值正确，Reviewer 需要核对证据。

### Developer 遇到阻塞时

Developer 先自行排查、修复并重测。源码缺少必要能力或拒绝目标配置时，Developer 负责补齐实现，在保留指定配置的前提下验证行为，不能仅删除检查。若确实需要裁决，报告应分别列出已完成的验证、仍能推进的源码或测试工作，以及实际缺少的外部条件，附上失败证据与尝试记录。

**`blocked` 是 Developer 向同一位 Intake 提出的裁决请求。** 控制器保存部分交付并进入 `triage`，此时尚未送审。Intake 在 `summary` 中说明理由，在 `blockers` 中逐项记录类别 `kind`、缺口 `detail`、依据 `evidence` 和下一步 `next_step`，再用 `action` 指明处理方式。

- **`continue`**。只要仍有源码、配置或测试可推进（`implementation`），即使同时缺资源或信息，也要继续。Intake 沿用首次分析的格式追加具体需求，赋予全新编号、可验证的文字条件和空 `sources`，在 `constraints` 中列出必要的新增约束。Developer 沿用当前工作区、本轮原任务和回归项。同一轮可多次发回。
- **`pause`**。只有可推进的工作全部完成，剩余问题都依赖缺失的外部资源（`resource`）或无法推导的必要信息（`information`），才可暂停。Intake 说明需要谁提供什么，`requirements` 和 `constraints` 均为空数组。补足条件后从同一轮的 `develop` 恢复。

## 谁能看到哪些文件

每个角色在独立的 `/work` 中运行，同一任务内按角色复用自己的 Codex 会话。下表是角色视角的路径。

| 路径 | 可见性与用途 |
| --- | --- |
| `public/` | 三方只读。`objective.json`、`requirements_registry.json`、`resources.json` 和无 Git 元数据的 `baseline/` |
| `inbox/request.json` | 当前角色只读，控制器为每次调用写入 |
| `inbox/delivery/` | Intake 在 `triage` 读取部分交付快照，Reviewer 在 `review` 读取送审快照，Intake 在 `decide` 还可读取 `review.json`。均为只读 |
| `memory/`、`outbox/` | 各自私有可写。角色可保存笔记，控制器将角色的结构化回复存入对应 `outbox/` |
| `workspace/project/` | 仅 Developer 可修改项目文件，`.git` 只读。其他角色通过快照检视 |
| `acceptance/scripts/`、`acceptance/configs/`、`experiments/round-NNN/` | Developer 写入验收脚本、配置和本轮证据。交付后其他角色可读对应快照 |
| `/resources`、`/work/jobs/` | 配置资产时仅 Developer 可读资产，wln 模式下还可读本次运行的训练作业 |

角色之间不共享私有笔记、会话和正在修改的工作区。控制器的运行目录包含日志、会话和项目副本，请限制访问，避免向外分发整个目录。Codex CLI 使用启动用户的登录信息，角色隔离不提供独立的登录身份。训练环境为兼容 wln 驱动保留容器内的 root 身份，使用独立挂载、进程、IPC 和网络命名空间并限制系统调用。建议仅在受控环境中运行可信项目，避免挂载无关数据或凭据。

## 查看结果和恢复

将 `RUN` 设为正式运行第一行打印的目录。以下路径随阶段推进生成。若正在裁决阻塞或已经暂停，先查 `blockers/` 中对应轮次最近一次尝试。通过自测后再查 `deliveries/` 中的送审记录。

```sh
RUN=/workspace/rsi-runs/rsi-xxxxxxxx
cat "$RUN/controller/state.json"

# 首轮第一次阻塞的报告和裁决（如有）
cat "$RUN/blockers/round-001/attempt-001/development.json"
cat "$RUN/blockers/round-001/attempt-001/triage.json"

# 首轮通过自测后的交付
ls "$RUN/deliveries/round-001"
cat "$RUN/deliveries/round-001/development.json"
cat "$RUN/deliveries/round-001/review.json"
cat "$RUN/deliveries/round-001/decision.json"
```

| 状态 | 含义和后续动作 |
| --- | --- |
| `ready` / `running` | `stage` 和 `round` 指明当前阶段与轮次。`controller/logs/<调用编号>/events.jsonl` 记录角色执行过程 |
| `paused` | Intake 已裁定暂停，`stage` 为 `develop`。检查最近一次 `triage.json`，补足所需外部条件后恢复同一轮，无需提高轮数上限 |
| `error` | 在 `error` 字段及调用日志中排查原因，恢复时从未完成阶段继续 |
| `round_limit` | Intake 已提出下一轮需求，但总轮数用尽。提高 `--rounds` 后恢复 |
| `completed` | 已导出 `final/`。正式任务以退出码 0 结束，未完成时返回非零 |

恢复时使用原运行目录，不再提供任务文件或仓库。保留原来的执行模式、资产目录和设备顺序。下例分别展示首轮暂停和轮数用尽后的恢复命令，请按状态选用。普通任务省略 `--wln --assets "$ASSETS"`。

```sh
# paused，补足外部条件后继续首轮
python rsi.py --resume "$RUN" --rounds 1 --timeout 14400 --wln --assets "$ASSETS"

# round_limit，将总上限从 1 提高到 3
python rsi.py --resume "$RUN" --rounds 3 --timeout 14400 --wln --assets "$ASSETS"
```

控制器把每轮的交付材料和最终结果分别保存，文件内容的来源如下。

```text
blockers/round-001/attempt-001/   每次请求阻塞裁决单独留档
  requirements.json     当次 Developer 输入
  development.json      Developer 的阻塞报告
  project/              控制器保存的当次部分项目快照
  candidate.patch       当次相对初始 HEAD 的累计补丁
  acceptance/           当次脚本和配置
  evidence/             当次实测证据
  triage.json           Intake 的阻塞分类、依据、行动和追加任务
deliveries/round-001/
  requirements.json     控制器组装的 Developer 输入，需求和条件由 Intake 提出
  project/              控制器导出的 Developer 项目快照
  candidate.patch       控制器生成的相对初始 HEAD 的累计补丁
  acceptance/           Developer 编写的 scripts/ 和 configs/ 快照
  evidence/             Developer 收集的当轮证据快照
  development.json      Developer 报告与逐项验收记录
  review.json           Reviewer 的检视报告
  decision.json         Intake 的裁决与下一轮要求
final/
  summary.md            Intake 最终总结
  project/              最终项目快照
  accepted.patch        最终累计补丁
  acceptance/           最终脚本和配置
  evidence/             最后一轮交付的证据
  review_history/       历轮 JSON 记录，含各轮 attempt-NNN/ 下的阻塞记录
```

`development.json` 中的证据路径相对于 Developer 工作目录。查看交付快照时，将 `experiments/round-001/` 前缀替换为同轮的 `evidence/`。完整作业日志保留在 `controller/jobs/`。RSI 不会自动修改源仓库、提交或推送。对于非空补丁，可先在与基线一致的干净仓库中检查能否应用。

```sh
git -C "$REPO" apply --check "$RUN/final/accepted.patch"
```

## 流程测试

```sh
python -m unittest discover -s tests -v
```

单元测试使用模拟角色验证流程和交付约束。实际八卡训练环境请用 `--preflight` 单独验证。
