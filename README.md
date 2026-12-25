# Linux 八卡 Graph RSI

目标是缩短 HyperParallel GraphCompiler 下 DSV4.1 的八卡稳态训练步时。每轮从最新已验收版本出发，Developer 深入验证三个方向，最终只送验一个。只有性能、正确性、显存和检视全部通过，才将该补丁叠加到基线上。

## 每轮流程

```mermaid
flowchart TD
    P[采集已验收基线的八卡原始 Prof] --> D[Developer 读取私有历史并选出三个方向]
    D --> E[分别从相同基线开发、自选四卡小网、测量和分析 Prof]
    E -->|仍有可验证的改进空间| E
    E -->|三个方向都有证据支持的结论| C[比较最佳实现和八卡收益潜力]
    E -->|确实无法继续| N[记录限制，保留原基线]
    C -->|没有合格方案| N
    C -->|只提交一个方向| Q[将最佳补丁应用于送审工作树并四卡复验]
    Q --> F{控制器复核实测记录}
    F -->|通过| V{八卡 ABBA}
    F -->|未通过| B[原会话补验或返工]
    V -->|未通过| B
    V -->|通过| R[Reviewer 检视]
    R -->|无待处理意见| A[接收并更新基线]
    R -->|有待处理意见| L[Lead 逐条裁决]
    L -->|无必改项| A
    L -->|有必改项| B
    B -->|继续同一方向| Q
    B -->|无法验收或额度用完| N
    N --> H[记录本轮结论]
    A --> H
    H -->|还有轮次，创建新会话| P
```

### 决策与交接

- [Developer Skill](.agents/skills/rsi-developer/SKILL.md) 第五、六节定义选题、独立实验、逐次记录、判断剩余优化空间和比较方案的方法。第七至十节定义失败归因、返工、跨轮学习和交付要求。修改优化策略时优先改这里。
- [主流程](graph_rsi/flow.py) 每轮只开一个 Developer 会话。探索和比较在同一次 `develop` 调用内完成。Python 不读取候选列表来排分，不规定优化顺序、迭代次数或收益估算公式。每个方向的记录由开发维护，不能从一次四卡正收益推断已达到上限。
- [角色接口](graph_rsi/agents.py) 仅接收开发的 `scenario`、`change`、`checks`、`limitations`、`ready` 和 `require_fx`。首次进入 ABBA 时，控制器把开发选定的方向名记录为 `winner`，同轮只接收该方向的返工。是否仍为同一技术方案由 Developer 负责说明，Reviewer 检查实现。
- 每次返工都要重新四卡验证、八卡 ABBA 和检视。Lead 只裁决有待处理的意见，必改项保留原 ID。若无法验收，Developer 以 `ready=false` 说明数据、根因和再探索条件，本轮不递补第二名。剩余轮次从最新已接收版本重新采样。
- 控制器只接收 `hyper_parallel/compile/` 下示例以外的 Python 源码和 `tests/` 下的 Python 测试。拒绝重复验收已测的相同实现，允许检视要求的补充测试。输入仓库保持不变。基线采样、对照训练或会话异常会中止运行，保留已完成记录。

## Linux 运行

在已分配八张昇腾 NPU 的环境中准备 Git、Python 3.10+、PyYAML、CANN、HCCL、PyTorch、torch-npu、HyperParallel 对应依赖与支持 `exec resume`、`--json`、`--output-schema` 的 Codex CLI。先在该环境完成登录，确保 CLI 的只读和工作区写入沙箱可用。训练账户需要访问本地数据、Git 工作树和 Codex 服务。

目录隔离需要 Linux 支持创建命名空间。[sandbox.py](graph_rsi/sandbox.py) 优先使用 PATH 中的 [Bubblewrap](https://github.com/containers/bubblewrap)（`bwrap`），也能使用 Codex 独立版随附的 `codex-resources/bwrap`。缺少工具或沙箱创建失败时，命令不会在沙箱外重试。容器以 root 运行时，角色进程在沙箱内映射到普通用户，无需创建宿主账号。

以 HyperParallel 的 `hyper_parallel/compile/examples/dsv41_graph/train_demo_graph_muon.yaml` 为模板，将 Engram、模型、tokenizer、训练数据和缓存改为可访问的绝对路径。保持文本打包、30 步、PP=1、`compile.enabled` 和 `compile.use_joint_graph`，配方关闭 profiler 与 dry-run。基线采样由框架另行开启。

从本仓库根目录运行。替换设备号与路径，`--out` 使用尚不存在的目录。工作树和公共历史建议放在 `/data` 等普通目录下，Codex 内层沙箱重新挂载 `/dev` 时会遮住 `/dev/shm` 中的工作树。

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python -m graph_rsi --hp /data/hyper-parallel --config /data/dsv41.yaml \
  --out /data/runs/dsv41-001 --history-dir /data/graph-history
```

默认只做一轮。`--rounds 5` 表示五轮独立优化，每轮采一次八卡 prof。开发主动结束或提交额度用尽也占一轮。`--evidence /data/notes.md` 可附加参考资料。

`--attempts` 控制每轮提交次数，包括被退回的送测和检视返修。默认 0 表示不限次数。每次调用内的自测不占提交次数。若开发持续提交且未获接收，默认配置可能长时间占用资源，可用正整数限制每轮提交次数。

## 小网筛选与完整验收

| 项目 | 基线采样 | 开发验证 | 正式验收 |
|---|---|---|---|
| 设备数 | 8 | 4 | 8 |
| 训练配方 | 完整配方开启采样 | Developer 自行编写 YAML | 完整配方关闭采样 |
| 测量顺序 | 当前基线 | A → B | A1 → B1 → B2 → A2 |
| 步数和预热 | 10 步，采集第 9、10 步 | 由开发指定 | 30 步，预热 8 步 |

控制器在 `recipe.yaml` 保存八卡配方快照。开发按实际瓶颈自定层数、序列长度、专家数、批量和并行配置。每次四卡 `--check` 使用同一份开发配方依次测量基线与候选，步数取自 `training.max_steps`，预热参数满足 `0 <= warmup < max_steps`。使用 DSV4.1 联合图、PP=1，计时关闭 profiler 和 dry-run。诊断可单独配置 Prof 或运行自写脚本。

开发需要证明小网能复现目标路径，尽可能用共同小网复测各自最优版本。不同配方的降幅不能直接排名。送测要求逐步输入、数值和逐卡显存通过，稳态步时降幅严格为正。若方向需要改写 FX，四卡和八卡均须检测到图变化，仍需开发和检视者核对目标路径。

开发只使用 `ASCEND_RT_VISIBLE_DEVICES` 中前四个设备，启动参数 `--quick-ranks` 仅接受 4。八卡采样和验收使用全部设备。启用 `RSI_WLN_DIES_PER_BOARD=2` 时，控制器在采样、实验和对照运行期间锁定所需设备并检查空闲状态。`RSI_ABBA_WAIT_SECONDS` 同时控制八卡采样和八卡验收等待时间，未设置时默认不等待。等待期间释放已取得的锁。外部调度环境请沿用调度器分配。

## Developer 自主实验

对每个方向，在私有目录从只读 `baseline_dir` 独立克隆一份源码，核对 HEAD 与 `base` 相同。每次改动都保存相对基线的完整补丁、实际配置、优化理由、实现方式和测量结果。以下示例在 Developer 非登录 Shell 中使用，变量指向开发已准备好的文件，`warmup` 取自小网预热分析。

```bash
# 在原版和独立的候选工作树上使用同一个诊断脚本
rsi-npu --recipe "$prof_cfg" --base --script "$probe"
rsi-npu --recipe "$prof_cfg" --patch "$patch" --script "$probe"

# 探索期间针对独立补丁做四卡对照，保持送审工作树干净
rsi-npu --recipe "$cfg" --patch "$patch" --warmup "$warmup" --check

# 完成各方向比较后，仅在首次交付时将胜出补丁应用到送审工作树
git apply --check "$best_patch"
git apply "$best_patch"

# 在实际送审工作树复验，返工后也要重新执行
rsi-npu --recipe "$best_cfg" --warmup "$best_warmup" --check
```

[实验入口](graph_rsi/npu_client.py) 读取本地补丁和配方文本。[控制器](graph_rsi/npu.py) 只在临时基线克隆中应用 `--patch`，实验结束即释放临时工作树。脚本、实际补丁、配方和测量数据分别保存在对应实验目录。自写命令可用 `--script`、`python -` 或 `bash -c`。省略 `--recipe` 时，仅自写命令可读取八卡配方作为参考。

控制器只复核当前调用最后一次 `--check`。它必须在实际送审工作树发起，不能带 `--patch` 或 `--base`。控制器核对基线、补丁、配方原文、步数、预热和逐卡记录。最后一次对照中断、补丁变化或验证失败，均需开发在原会话补验。控制器不会用之前的成功结果兜底。

- 默认每次 `develop` 不限制四卡实验次数，单次上限 900 秒。一组 `--check` 占一次，A 和 B 共用超时预算。可用 `--developer-npu-runs` 和 `--developer-npu-timeout` 调整。设 `--developer-npu-runs 0` 关闭开发实验和送验，仍会采集八卡基线。
- 自定义配方不能增加宿主机挂载范围。数据、tokenizer 和 Engram 等资源沿用原始配方。训练进程只读代码和 `RSI_RECIPE`，向 `RSI_OUTPUT` 写入产物。命令和脚本不超过 96 KiB，连同配方、补丁的总请求不超过 4 MiB。
- 自写命令返回退出码、末尾 8 KiB 日志和结果目录。超时返回 124，实验请求被拒绝或启动异常返回 125。通过 `/rsi/results/try-M/run-NNN/` 访问本轮实验，在后续轮次通过 `/rsi/history/feature-N/try-M/run-NNN/` 回查。
- 默认训练后端为 `bwrap`。在已分配八卡的 Linux `wln` 容器中，可在启动控制器前设置 `export RSI_TRAIN_BACKEND=wln`。该选项同时用于基线采样、开发实验和正式验收。可选 `RSI_TORCH_EXTENSIONS_SEED` 指向可信且无符号链接的缓存目录，每次启动会复制到临时目录。开发 Agent 自身仍在原 Bubblewrap 沙箱。
- `wln` 后端依赖容器已有的 root 权限、独立挂载、PID 和 IPC 命名空间、libseccomp 和 Ascend 驱动。工作目录、源码、训练资源和输出目录需位于容器的 `/tmp` 之外。训练进程继承容器设备权限，可执行自写命令，网络沿用容器配置。仅在可信且已分配设备的环境使用。启动失败时不会切换为无隔离执行。

## 每轮优化报告

控制器通过 [report.py](graph_rsi/report.py) 更新 `<out>/README.md`，逐次记录开发改动和自测、实测步时及降幅、限制、Reviewer 意见、Lead 裁决和接收提交。报告附上已有的补丁、测量结果和采样链接。若 Developer 保存了约定名称的私有分析文档，报告会提供本地链接。文档内容和格式不参与送验判断。

降幅以当轮基线为准。没有有效测量时显示「—」，未触发的检视和裁决单独标注。报告仅汇总本次运行，先写临时文件再替换，后续轮次中断时仍可查看已完成的轮次。即使指定 `--history-dir`，报告也只保存在本次输出目录。报告包含角色意见，仅供人阅读，三个角色和训练进程均不可见。

## 三个角色与私有目录

| 目录或文件 | [开发](.agents/skills/rsi-developer/SKILL.md) | [Reviewer](.agents/skills/rsi-reviewer/SKILL.md) | [Lead](.agents/skills/rsi-lead/SKILL.md) |
|---|---|---|---|
| `private/developer/` | 角色自己的会话和调用记录 | 不可见 | 不可见 |
| 本轮 `analysis/` 内的脚本、记录与独立源码 | 同一轮内持续读写 | 不可见 | 不可见 |
| `knowledge/` | 自行维护笔记，控制器结论 `history.jsonl` 只读 | 不可见 | 不可见 |
| `private/reviewer/` | 不可见 | 读写 | 不可见 |
| `private/lead/` | 不可见 | 不可见 | 读写 |
| 当前 `work/feature-N/` | 开发和返修可写 | 只读 | 只读 |
| `rsi-npu` 命令 | 仅在开启实验的 `develop` 阶段可用 | 不可见 | 不可见 |
| `developer-npu/feature-N/` | 只读本次运行各轮实验记录 | 不可见 | 不可见 |
| 其他轮送审工作树 | 不可见 | 不可见 | 不可见 |
| `best/`、Git 元数据、公共历史和实验记录 | 只读 | 只读 | 只读 |
| 框架角色技能 | 只读自己的 SKILL.md | 只读自己的 SKILL.md | 只读自己的 SKILL.md |

权限表描述由控制器启动的各角色 CLI 进程。控制器负责提交补丁、更新基线和追加公共历史。基线采样与 A/B 训练另起沙箱，只读本次待测代码、配方、测量脚本和所需训练资源，持久写入限于本次采样或测量的输出目录。训练进程看不到角色私有目录和其他轮次的测量结果。临时文件随沙箱退出清理。

[agents.py](graph_rsi/agents.py) 为每个角色设置独立的 `CODEX_HOME`、会话数据库和日志目录。每轮第一次使用某角色时创建会话，后续用该角色的确切 ID 续接。开发在首次调用和续接时都可以读写本轮分析目录、开发笔记和送审代码。下一轮即使同名也重建会话。未触发的角色不消耗模型调用。缺失、重复或错误的 ID 会使运行停止。

```text
<out>/
  README.md                       面向人的逐轮优化报告
  private/
    developer/
      codex/                      会话上下文、数据库和 CLI 日志
      knowledge/
        history.jsonl             控制器记录每轮验收结论、限制和实验位置
        optimization_history.md   开发自建的方向索引
        accepted.md / rejected.md 开发根据已知结果更新
      feature-1/
        session.json              本角色本轮的会话 ID
        analysis/
          scripts/                Developer 自主编写的分析脚本
          results/                分析输出与执行命令日志
          bottlenecks.md          Developer 的分析结论
          opportunities.json      开发初选方向及依据
          directions/<slug>/
            src/                  此方向的独立源码克隆
            iteration-001/
              experiment.md       改动原因、方式、命令和结果解释
              change.patch        本次完整补丁
              config.yaml         开发自定的四卡配方
              metrics.json        测量结果、波动或缺失原因
              profile/            Prof 对照证据和剩余瓶颈
            best.patch            最佳可用补丁
            conclusion.md         优化上限或不可行的证据
          comparison.md           各方向对照与选择理由
          submission.md           胜出版本及历次返工记录
        try-1/
          develop.*               规划、编码和验证共用的一次调用记录
    reviewer/                     独立的 codex/、feature-N/try-M/review.*
    lead/                         独立的 codex/、feature-N/try-M/adjudicate.*
  developer-npu/feature-1/try-1/
    run-001/                       开发自选实验，独立于正式验收
      request.json                 原始命令、脚本和运行参数
      recipe.yaml / change.patch   实验配方与候选快照（适用时）
      result.json                  基线标记、退出码、耗时
      train.log                    本次训练或诊断的完整日志
      output/                      脚本保留的结果
      check.requested              开发请求 --check 时创建，标识本次对照
      quick.json / A/ / B/         使用 --check 时的小网对照数据
  public/
    history.jsonl                 共享的逐轮实验记录
    feature-1/
      baseline/                   manifest.json、rank-0.fx.py、原始 prof、采样日志
      try-1/                      change.patch、A1/B1/B2/A2、result.json、experiment.json
  work/feature-1/                 胜出方向的送审工作树
  best/                           当前已接收基线
  recipe.yaml                     八卡正式配方快照
  tasks.json                      通用目标与轮数
  accepted.patch                  相对初始版本的累计补丁，首次接收后生成
  summary.json                    已接收项、待办及实验历史位置
```

每个新会话从自己的私有历史和公共实验记录恢复必要信息。控制器每轮结束后写入开发私有的 `knowledge/history.jsonl`，含实际基线、选中方向、验收状态、失败说明和分析目录。开发在下一轮据此更新自己的索引。私有材料保留在同一次运行的输出目录内，跨运行仅共享指定的公共实验历史。

每次角色调用保留输入 JSON、完整提示词、输出约束、输出 JSON、事件 JSONL 和错误日志。私有目录按 Linux `0700` 创建，输入输出文件为 `0600`。角色通过流程规定的结构化材料交接。即使共用 Linux 账号，启动时也只挂载各自允许访问的目录。CLI 运行期间通过临时链接只读复用原登录和配置，结束清理链接。

隔离范围限于框架启动的进程和文件系统。沙箱外的同账号用户仍能访问运行目录，三个角色共用 Codex 登录，框架未额外隔离网络。请在可信环境运行，勿发布 `private/`，避免在代码、配方和日志中包含凭据。

使用 `--history-dir` 时，请指定专用公共目录。三个角色都能读取整个目录，它与源码目录、本次输出目录不能相互包含。公共历史写到指定目录的 `history.jsonl`，实验明细写入 `runs/<本次输出目录名>/feature-N/`。不同运行使用不同输出目录名即可共享记录。追加历史时使用 Linux 文件锁。公共历史包含选中场景名、基线、配方与补丁摘要、实验路径、测量结果、接收状态及必改项 ID。分析脚本、结果、候选比较及其估计、角色对话、提示词、检视原文等不写入公共历史。

## 验收与测试

1. [profiling.py](graph_rsi/profiling.py) 在八卡完整配方上单独运行 10 步，采集第 9、10 步。计时试验关闭 profiler，采样时长不参与收益计算。[quick.py](graph_rsi/quick.py) 管理小网配方与 A/B 结果核对。
2. A1 → B1 → B2 → A2 分别执行原版、候选、候选、原版，每次 30 步。各步取最慢卡耗时，再对第 9–30 步取中位数。
3. [metrics.py](graph_rsi/metrics.py) 要求两个配对降幅都严格超过 `--min-gain`（默认 0.3%）与对照波动。逐卡逐步核对输入签名、loss、梯度范数与参数抽样，数值容差为 `1e-5 + 1e-4 × |A1|`。已分配和预留显存峰值增量均不得超过 3% 和 1024 MiB 中的较小值。仍需专项测试验证未抽样梯度与分片正确性。

在 Linux 上执行 `python -m unittest discover -s tests -v` 可运行无需 NPU 或模型调用的回归测试。[权限测试](tests/test_sandbox.py) 使用真实沙箱和临时 Git 工作树，缺少 `bwrap` 时跳过挂载测试。主程序退出码 0 表示全部接收，1 表示有待办，2 表示中止。
