# 固定需求 RSI

给定一个本地 Git 仓库、一条固定需求和一组验收命令，控制器调用 Codex 自动分析、开发、检视和返工。通过后输出可应用的 Git 补丁。运行期间需求不变，迭代的是目标项目代码。

## 启动

准备 Python 3.10+、Git 和已登录的 Codex CLI，确保命令行可以运行 `codex exec`。控制器只用 Python 标准库。从本目录复制配置：

```sh
python -c "import shutil; shutil.copyfile('task.example.json', 'task.json')"
```

编辑 [task.example.json](task.example.json) 的副本 `task.json`，把 `requirement` 换成目标和边界条件，把 `checks` 换成项目的验收命令。每条命令是参数数组，按顺序在测试副本根目录直接执行，退出码 0 表示通过。需要安装依赖时将准备命令放在最前面。命令不会自动展开管道、变量或通配符。

```sh
python rsi.py task.json --repo /path/to/project --rounds 5 --passes 5 --timeout 1800
```

省略 `--repo` 时使用当前目录。只读取启动时的 HEAD 提交，未提交文件、被忽略的依赖和子模块工作区不会复制。每次调用模型和每条验收命令分别计时，单位为秒。每次启动创建独立的 `runs/rsi-*` 目录并打印路径。

## Intake 统筹流程

1. Intake 读取基线和任务，生成开发计划及非空的验收条件列表。每轮开发和检视都收到原始需求和同一份条件。用户的命令固定执行，模型生成的条件由 Reviewer 逐项举证。
2. Developer 在持续保留的工作区开发、自测。每轮收到全部未关闭的必改项及最近三轮历史。控制器提取相对基线的补丁，在独立副本执行验收。失败直接返工。
3. Reviewer 在新副本核对补丁。assessment 按条件顺序给出结论和证据，verification 按 ID 验证上轮必改项，findings 列出新增意见。
4. Python 为新意见编号，例如 R2-P1-3 表示第 2 轮第 1 次检视的第 3 条。Intake 通过 adjudicate 逐条裁决。接纳的意见进入 queued，未接纳的带理由进入 disputed。
5. 有争议时在同一补丁上重新检视。Reviewer 在 reconsideration 中逐条撤回或补证维持，维持的送 Intake 再裁决。已接纳项一直保留，争议清空后和未修复项一起交给开发。每次调用都是新会话，通过 JSON 传递上下文。
6. 命令全部通过、每条条件满足、没有未解决意见才交付。漏报或重复 ID、条件数量错误或条件未通过却无可处理意见均停止报错。开发最多 --rounds 轮，每份补丁最多 --passes 次检视，均默认 5。

## 运行目录和内容来源

A 表示 Agent 生成内容，Codex CLI 通过 -o 写入 JSON。P 表示控制器创建、采集或通过 Git 生成。只有 Developer 直接编辑项目代码。

```text
runs/rsi-*/
├── task.json                P  用户输入快照
├── intake.json              A  Intake 计划和验收条件
├── developer/               P  开发副本，A 修改代码与测试
├── round-N/
│   ├── develop.json         A  Developer 变更和自测报告
│   ├── candidate.patch      P  本轮累计补丁
│   ├── test/                P  验收副本，命令可能生成文件
│   ├── check-K.log          P  第 K 条命令输出
│   ├── checks.json          P  验收结果
│   └── pass-M/                 验收通过后才创建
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
| 2 | error | 配置、Git、模型或命令启动异常，检查对应日志 |

每轮的 `candidate.patch`、角色 JSON、日志和副本保留在 `round-N/`。大型仓库需要预留磁盘空间。日志可能含源码和敏感信息。只在可信仓库或隔离环境运行，验收命令以当前用户权限执行，Git 副本不提供系统级隔离。若要防止项目自身测试被削弱，可使用仓库外的固定验收脚本。

## 控制器测试

```sh
python -m unittest discover -s tests -v
```

测试使用临时 Git 仓库，模拟模型输出，无需登录。旧八卡专用版本见 [bfd79ec](https://github.com/wanlinan/RSI/tree/bfd79eca06072849fd708aa5d3c06952ea1cc4b4)。
