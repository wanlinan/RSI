# 固定需求 RSI

给定一个本地 Git 仓库和一条固定需求，Intake 生成验收条件和 Python 验收脚本。Developer 开发后，控制器在干净副本执行脚本，通过后交给 Reviewer 检视。通过后输出可应用的 Git 补丁。运行期间需求不变，迭代的是目标项目代码。

## 启动

准备 Python 3.10+、Git 和已登录的 Codex CLI，确保命令行可以运行 `codex exec`。控制器只用 Python 标准库。从本目录复制配置：

```sh
python -c "import shutil; shutil.copyfile('task.example.json', 'task.json')"
```

编辑 `task.json`，只填写 `requirement`。旧配置请删除 `checks`。

```json
{"requirement": "在项目根目录新增 math_utils.py，实现支持负数的 add(a, b) 函数。"}
```

```sh
python rsi.py task.json --repo /path/to/project --rounds 5 --passes 5 --timeout 1800
```

省略 `--repo` 时使用当前目录。只读取启动时的 HEAD 提交，未提交文件、被忽略的依赖和子模块工作区不会复制。每次 Agent 调用单独计时，单位为秒。每次启动创建独立的 `runs/rsi-*` 目录并打印路径。

## 验收执行环境

Intake 生成的脚本和候选项目代码都会实际运行。请使用独立的低权限测试账号或受控的任务容器，避免挂载密钥、个人主目录及无关项目。普通用户默认在控制器所在环境执行，Git 副本只隔离文件变化。以 root 启动 CLI 时必须指定可信的隔离执行器。不要直接用透传参数的脚本代替隔离。

```sh
python rsi.py task.json --repo /path/to/project --rounds 1 \
  --executor /path/to/isolated-launcher --acceptance-timeout 3600
```

`--executor` 接受运维方提供的可执行文件路径。控制器以候选仓库为工作目录，按参数数组调用 `launcher <python> -u <accept.py>`。执行器负责降低权限、隔离资源、保留所需环境变量、转发退出码和日志。如需映射容器路径，须同步映射脚本、基线和输出路径。算力资源的分配、锁定和清理由部署环境负责。超时默认沿用 `--timeout`，在 POSIX 下控制器会终止本地进程组，外部调度任务须由执行器负责撤销。

脚本可从环境变量获取以下资源。

| 变量 | 用途 |
| --- | --- |
| RSI_BASELINE | 未应用补丁的同一提交副本 |
| RSI_OUTPUT_DIR | 本轮独立输出目录，存放测量记录和日志 |
| RSI_RESULTS | 必须写入的 JSON 结果文件路径 |
| RSI_RESOURCES | 可选，由部署环境指定的资源说明或目录 |

控制器将资源路径和可见设备变量传给 Intake。除 RSI_RESOURCES 外还支持 DSV41_CONFIG、DSV41_DATA_DIR、ENGRAM_ASSETS_PATH、ASCEND_RT_VISIBLE_DEVICES 和 CUDA_VISIBLE_DEVICES。未配置的变量不会传入。只提供非敏感路径和设备编号。

脚本输出示例，每条条件恰好一行。未测、跳过和受阻均须报告为 false。

```json
[{"id":"C1","passed":true,"evidence":"3 cases passed, see tests.log"}]
```

## Intake 统筹流程

1. Intake 分析基线，提交计划、按 C1、C2 等编号的验收条件和完整的 accept.py。控制器检查语法，一次生成，全程使用内存中的同一份脚本。
2. Developer 在开发副本实现和自测。控制器在新副本应用候选补丁并执行脚本。退出码为 0、脚本内容未变、结果格式有效且全部通过才送审。缺项、重复 ID、空证据、执行异常和超时都阻止送审。下一轮 Developer 获得最近三轮的验收结果和日志尾部，以及全部未解决的必改项。
3. Reviewer 在新副本核对补丁、验收脚本和实测证据。assessment 按条件顺序给出结论和证据，verification 按 ID 验证上轮必改项，findings 列出新增意见。
4. Python 为新意见编号，例如 R2-P1-3 表示第 2 轮第 1 次检视的第 3 条。Intake 通过 adjudicate 逐条裁决。接纳的意见进入 queued，未接纳的带理由进入 disputed。
5. 有争议时在同一补丁上重新检视。Reviewer 在 reconsideration 中逐条撤回或补证维持，维持的送 Intake 再裁决。已接纳项一直保留，争议清空后和未修复项一起交给开发。每次调用都是新会话，通过 JSON 传递上下文。
6. 控制器执行验收通过、每条条件满足、没有未解决意见才交付。漏报或重复 ID、条件数量错误或条件未通过却无可处理意见均停止报错。开发最多 --rounds 轮，每份补丁最多 --passes 次检视，均默认 5。

## 运行目录和内容来源

A 表示 Agent 生成内容，Codex CLI 通过 -o 写入 JSON。P 表示控制器创建、采集或通过 Git 生成。只有 Developer 直接编辑项目代码。

```text
runs/rsi-*/
├── task.json                P  用户输入快照
├── intake.json              A  计划、验收条件和脚本源码
├── accept.py                P  从 Intake 输出提取的脚本
├── developer/               P  开发副本，A 修改代码与测试
├── round-N/
│   ├── develop.json         A  Developer 变更和自测报告
│   ├── candidate.patch      P  本轮累计补丁
│   ├── acceptance/
│   │   ├── candidate/       P  独立候选副本
│   │   ├── baseline/        P  原始提交副本
│   │   ├── accept.py        P  该轮执行的固定脚本
│   │   ├── run.log          P  验收进程输出
│   │   ├── output/results.json 脚本生成的逐条证据
│   │   └── summary.json     P  退出码、耗时、哈希、结果和日志尾部
│   └── pass-M/                 控制器验收通过后才创建
│       ├── review/          P  独立检视副本
│       ├── review.json      A  Reviewer 条件核对、复检、争议回应和新意见
│       ├── adjudicate.json  A  Intake 逐条裁决和理由，有待裁决意见时生成
│       └── routing.json     P  未修复、已接纳待修改、待复核意见
├── result.json              P  基线、历史和最终状态
├── final/                   P  成功时从基线和通过的补丁重建的项目
└── accepted.patch           P  成功时导出的补丁
```

每个角色输出旁还有控制器生成的 `<角色>.input.json`（输入）、`<角色>.schema.json`（输出格式）和 `<角色>.log`（CLI 日志）。异常时可查对应调用的日志和输入。

原仓库不会自动合并、提交或推送。查看 `result.json` 中的基线、逐轮记录和最终状态，在对应基线上应用：

```sh
git -C /path/to/project apply --check /absolute/path/to/accepted.patch
git -C /path/to/project apply /absolute/path/to/accepted.patch
```

| 退出码 | 状态 | 含义 |
| --- | --- | --- |
| 0 | accepted / already_satisfied | 通过。后者为空补丁，无需应用 |
| 1 | disputed | 检视次数用尽仍有争议，不交付 |
| 1 | exhausted | 用完轮次仍未通过 |
| 2 | error | 配置、Git、模型或报告异常，检查对应日志 |

每轮的 `candidate.patch`、角色 JSON、日志和副本保留在 `round-N/`。大型仓库需要预留磁盘空间。日志可能含源码和敏感信息。只在可信仓库或隔离环境运行，Git 副本不提供系统级隔离。脚本与候选代码在同一测试环境中运行，退出码与 JSON 无法保证证据真实性，仍需独立检视。

## 控制器测试

```sh
python -m unittest discover -s tests -v
```

测试使用临时 Git 仓库，模拟模型输出，无需登录。旧八卡专用版本见 [bfd79ec](https://github.com/wanlinan/RSI/tree/bfd79eca06072849fd708aa5d3c06952ea1cc4b4)。
