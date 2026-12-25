# 固定需求 RSI

给定一个本地 Git 仓库、一条固定需求和一组验收命令，控制器调用 Codex 自动分析、开发、检视和返工。通过后输出可应用的 Git 补丁。运行期间需求不变，迭代的是目标项目代码。

## 启动

准备 Python 3.10+、Git 和已登录的 Codex CLI，确保命令行可以运行 `codex exec`。控制器只用 Python 标准库。从本目录复制配置：

```sh
python -c "import shutil; shutil.copyfile('task.example.json', 'task.json')"
```

编辑 [task.example.json](task.example.json) 的副本 `task.json`，把 `requirement` 换成目标和边界条件，把 `checks` 换成项目的验收命令。每条命令是参数数组，按顺序在测试副本根目录直接执行，退出码 0 表示通过。需要安装依赖时将准备命令放在最前面。命令不会自动展开管道、变量或通配符。

```sh
python rsi.py task.json --repo /path/to/project --rounds 5 --timeout 1800
```

省略 `--repo` 时使用当前目录。只读取启动时的 HEAD 提交，未提交文件、被忽略的依赖和子模块工作区不会复制。每次调用模型和每条验收命令分别计时，单位为秒。每次启动创建独立的 `runs/rsi-*` 目录并打印路径。

## 一次运行

1. **接收需求**。保存任务和基线提交。只读会话检查仓库并提取验收标准、风险和计划。
2. **开发**。开发会话在独立副本修改代码和自测。返工沿用该副本，输入包含原始需求、计划和最近三轮反馈。
3. **验收**。控制器生成相对基线的完整补丁，包括新增文件和二进制变更。在新副本应用补丁，执行固定命令。首个失败或超时直接返回开发，附上日志末尾。
4. **独立检视**。另建干净副本应用同一补丁。全新只读会话依据原始需求和代码给出结论。拒绝意见进入下一轮，检视修改了补丁则停止。
5. **交付**。全部通过才输出 `accepted.patch`。原仓库不会自动合并、提交或推送。查看 `result.json` 中的基线、逐轮记录和最终状态，在对应基线上应用：

```sh
git -C /path/to/project apply --check /absolute/path/to/accepted.patch
git -C /path/to/project apply /absolute/path/to/accepted.patch
```

| 退出码 | 状态 | 含义 |
| --- | --- | --- |
| 0 | accepted / already_satisfied | 通过。后者为空补丁，无需应用 |
| 1 | exhausted | 用完轮次仍未通过 |
| 2 | error | 配置、Git、模型或命令启动异常，检查对应日志 |

每轮的 `candidate.patch`、角色 JSON、日志和副本保留在 `round-N/`。大型仓库需要预留磁盘空间。日志可能含源码和敏感信息。只在可信仓库或隔离环境运行，验收命令以当前用户权限执行，Git 副本不提供系统级隔离。若要防止项目自身测试被削弱，可使用仓库外的固定验收脚本。

## 控制器测试

```sh
python -m unittest discover -s tests -v
```

测试使用临时 Git 仓库，模拟模型输出，无需登录。旧八卡专用版本见 [bfd79ec](https://github.com/wanlinan/RSI/tree/bfd79eca06072849fd708aa5d3c06952ea1cc4b4)。
