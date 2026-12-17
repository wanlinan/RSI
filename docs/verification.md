# 离线核验　下一轮真的用了新流程吗？

[返回报告](../README.md) · [RedRSI-RL 机制与论文结果](redrsi-rl.md) · [核验所用代码版本](https://github.com/redai-studio/RedRSI-RL/tree/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e)

> **结论**　开启流程演化后，三轮实际启动的探索分支依次为 2、3、4 个。固定组始终为 2 个。两组的模拟分数完全相同。通用日志模板遇到缺失数值时，还可能给出“通过”。这三件事可以在没有 GPU、NPU 和模型服务的环境里分别验证。

这里记录的是本次调研做的离线实验。使用仓库自带的 DAPO 样例、离线编码后端和[合成评估器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/base_evaluator.py#L258-L292)，没有运行真实训练，也没有连接 Relax 热调优服务。

## 1　两组三轮的执行记录

| 组别与轮次 | 实际执行 | 探索分支数 | 本轮结束后做的决定 | 模拟分数 |
| --- | --- | ---: | --- | ---: |
| 动态 1 | W1 | 2 | 首轮结束，主动分成三个方向，生成 W2 | 1.8778 |
| 动态 2 | W2 | 3 | 没有刷新成绩且资源充足，生成 W3 | 1.8778 |
| 动态 3 | W3 | 4 | 连续停滞，尝试把相关模块重新交给同一分支，生成 W4 | 1.8778 |
| 固定 1 | W1 | 2 | 继续使用 W1 | 1.8778 |
| 固定 2 | W1 | 2 | 继续使用 W1 | 1.8778 |
| 固定 3 | W1 | 2 | 继续使用 W1 | 1.8778 |

读日志容易多算一轮。[控制器](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/controller.py#L2224-L2274)在 `dag_gantt.json` 记录本轮执行的 `from_version`，在 `steps.jsonl` 记录结束时生成的 `to_version`。再用 `events.jsonl` 里的节点启动事件交叉核对，才知道 W2 和 W3 确实被执行过。**W4 只生成了，没有跑过。**

动态组一共启动 9 个探索分支，固定组启动 6 个。轮数相同，工作量不同。[样例系数](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/evaluation/eval_dapo_math500.py#L14-L30)算出的 1.8778 也不能解读成真机提速 87.78%。

### 固定组做过一处兼容修补

原版使用 `--no-evolve` 时遇到 `KeyError: 'from_version'`。[关闭演化时返回的字典](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L148-L156)缺少两个版本号，后面的日志代码会读取它们。只在固定组独立副本补齐这两个字段，使它们都指向当前版本。没有修改评分函数、流程选择或上游项目。

## 2　单独测试八种决策

把人工构造的信号直接送进 [WorkflowEvolver](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/workflow_evolver.py#L137-L371)，隔离真实调度的时间波动。八次检查均符合下表。整机验证节点每次都保留了八卡配置。

| 输入 | 观察到的输出 |
| --- | --- |
| 等待比例刚好 18% | 两个小测试各申请 2 卡 |
| 等待比例 25% | 两个小测试各申请 1 卡 |
| 新流程首次从 1.0 降至 0.9 | 保持新流程 |
| 再一次为 0.9 | 恢复原来的双卡安排，版本号递增 |
| 两个分支改了相同的文件 | 重新分配文件范围 |
| 没有提升，资源碎片率 10% | 探索分支从 2 增至 3 |
| 资源碎片率 50% | 探索分支从 2 减至 1 |
| 关闭演化，同时制造等待和冲突 | 输入的任务图原样返回 |

## 3　如果日志缺了，能否拦住假进步

只测试[自动生成的通用检查模板](https://github.com/redai-studio/RedRSI-RL/blob/ad8ba7bac6747e849553eeb49ab87dcdd6450c6e/core/redrsi_cli.py#L133-L202)内嵌的 Python 解析部分。基线为第 1 步，损失 2.00，奖励 0.50，KL 散度 0.30，吞吐 100 词元/秒。每次都把模拟进程退出码设为 0。KL 在这里表示模型输出分布的差异。

| 给模板的候选日志 | 返回通过 | 原因 |
| --- | --- | --- |
| 空日志 | 是 | 没有可比较的曲线点 |
| 第 1 步，损失 2.03，奖励 0.37，KL 33 | 是 | 损失偏差 0.03、奖励下降 0.13 都在容差内，模板未核对 KL |
| 第 1 步，损失 2.08 | 否 | 损失偏差 0.08 超过 0.05 |
| 第 1 步，奖励 0.34 | 否 | 奖励下降 0.16 超过 0.15 |
| 只有第 2 步，损失 8.00 | 是 | 没有与基线重合的步号 |
| 只有吞吐 150 词元/秒 | 是，且报告 1.5 倍 | 能算速度，缺少质量数据 |

模板仅对同名指标和相同步号做比较。如果一个有效数据点都没有，数值检查可能沿用启动检查的通过状态。**建议先检查必需指标、有效数字和对齐步数，缺任何一项都标记为证据不足，禁止刷新最佳成绩。** 实际项目可以接入自己的检查脚本，这张表不能代替对专用脚本的测试。

## 4　复跑步骤

准备 Python 3.11 或更高版本和 Git，在独立的空目录里操作。样例会创建代码仓库、提交、历史记录和本地经验库，Git 需要可用的提交身份。仅在自己信任的隔离环境里执行下载的代码。下列命令使用 Bash。

```bash
git clone https://github.com/redai-studio/RedRSI-RL.git red
git -C red checkout ad8ba7bac6747e849553eeb49ab87dcdd6450c6e
git clone red comparison
```

将下面的差异保存为当前目录的 `control.patch`，保留结尾换行。

```diff
diff --git a/core/workflow_evolver.py b/core/workflow_evolver.py
index 6067455..026037f 100644
--- a/core/workflow_evolver.py
+++ b/core/workflow_evolver.py
@@ -150,6 +150,8 @@ class WorkflowEvolver:
                 "step": step,
                 "mutated": False,
                 "reason": "enable_self_evolution is false",
+                "from_version": current_workflow["version"],
+                "to_version": current_workflow["version"],
                 "mutations": [],
             }
             self._persist_snapshots(step, current_workflow, diff)
```

```bash
git -C comparison apply ../control.patch
cd red
python -B -c "from core.sample_repo import ensure_sample_target_repo as make;from pathlib import Path;make(Path('../evolve').resolve(),scenario_name='dapo_math500')"
python -B run_rsi.py --steps 3 --target-repo ../evolve --run-id evolve --logs-root ../traces --codex-mode offline --relax-url http://127.0.0.1:1 --eval evaluation/eval_dapo_math500.py --step-delay 0
cd ../comparison
python -B -c "from core.sample_repo import ensure_sample_target_repo as make;from pathlib import Path;make(Path('../control').resolve(),scenario_name='dapo_math500')"
python -B run_rsi.py --steps 3 --target-repo ../control --run-id control --logs-root ../traces --codex-mode offline --relax-url http://127.0.0.1:1 --eval evaluation/eval_dapo_math500.py --step-delay 0 --no-evolve
cd ..
```

检查 `traces/evolve/` 和 `traces/control/` 下的 `events.jsonl`、`steps.jsonl`、`dag_gantt.json` 与 `workflow_history/`。调度时间和已有经验会影响运行，应使用新的工作目录。下面两个脚本分别保存到与 `red/` 同级的目录运行。

<details>
<summary>展开八组流程测试 · 保存为 verify_redrsi.py</summary>

```python
"""Offline behavior checks for RedRSI-RL ad8ba7bac6747e849553eeb49ab87dcdd6450c6e.

Run with Python 3.10+ from a separate, trusted checkout:
    python verify_redrsi.py /path/to/RedRSI-RL
Only the workflow evolver is called. All proposals and telemetry are synthetic.
No training, accelerators, model backend, or network are required.
"""
from __future__ import annotations
import copy
import json
from pathlib import Path
import sys
import tempfile

def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: python verify_redrsi.py PATH_TO_REDRSI_RL")
    root = Path(sys.argv[1]).resolve(strict=True)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(root))
    from core.workflow_evolver import WorkflowEvolver
    from core.dag_scheduler import SchedulerTelemetry
    from core.yaml_lite import load_yaml_file
    seed = load_yaml_file(root / "workflow/default_workflow.yaml")
    if not __debug__:
        raise SystemExit("Run without -O so assertions stay enabled.")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        def new(name):
            out = d / name
            return WorkflowEvolver(out / "workflow.yaml", out / "history", out / "run")

        def step(e, w, tag, k=2, wait=0., conflict=False, frag=0., improved=True, speed=1.):
            obs = SchedulerTelemetry(step=k, step_wall_s=100., gang_wait_s=wait*100,
                gang_wait_ratio=wait, gpu_fragmentation=frag, cpu_to_gpu_bubble_s=0.,
                mvcc_conflict_rate=float(conflict)*0.5, mvcc_conflicts=int(conflict),
                mvcc_merged_branches=2, rung_abort_rate=0., rung_aborted_probes=0,
                total_probes=2, conflicting_files=["rsi_optim_config.json"] if conflict else [])
            n, delta = e.evolve(step=k,current_workflow=copy.deepcopy(w), telemetry=obs,
                                  eval_metrics={"speedup":speed,"accepted":True},improved=improved)
            probes=[x["resources"]["gpus"] for x in n["nodes"] if x["type"]=="probe"]
            full=[x["resources"]["gpus"] for x in n["nodes"] if x["type"]=="verify"]
            branches=[x["scope_globs"] for x in n["nodes"] if x["type"]=="explore"]
            rules=[m["rule"] for m in delta["mutations"]]
            print(json.dumps(dict(case=tag, version=n["version"],probe=probes,verify=full, scopes=branches,rules=rules)))
            assert full==[8], tag
            return n, probes, branches, rules

        assert seed["evolution_policy"]["gang_wait_probe_threshold"] == .18
        assert step(new("equal"),seed,"at threshold",wait=.18)[1]==[2,2]
        e=new("above")
        n, p, _, _=step(e,seed,"above threshold",wait=.25)
        assert p==[1,1]
        n, p, _, _=step(e,n,"first regression",k=3,speed=.9,improved=False,frag=.4)
        n, p, _, rules=step(e,n,"second regression",k=4,speed=.9,improved=False,frag=.4)
        assert p==[2,2] and "revert_to_best_topology" in rules
        _, _, b, rules=step(new("conflict"),seed,"write conflict",conflict=True)
        assert "partition_mvcc_scopes" in rules and set(b[0]).isdisjoint(b[1])
        assert len(step(new("plateau"),seed,"no improvement",improved=False,frag=.1)[2])==3
        assert len(step(new("fragment"),seed,"high fragmentation",frag=.5)[2])==1
        frozen=copy.deepcopy(seed)
        frozen["evolution_policy"]["enable_self_evolution"]=False
        assert step(new("off"),frozen,"disabled",wait=.25,conflict=True)[0]==frozen
        print("PASS: 8 synthetic workflow transitions. No end-to-end performance measured.")

if __name__ == "__main__":
    main()
```

</details>

<details>
<summary>展开六组日志测试 · 保存为 check_gate.py</summary>

```python
"""Run only against a trusted checkout of RedRSI-RL ad8ba7b. Uses synthetic logs."""
import ast, json, subprocess, sys, tempfile
from pathlib import Path
source = (Path(sys.argv[1])/'core/redrsi_cli.py').read_text(encoding='utf8')
template = next(ast.literal_eval(n.value) for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='AUTO_GATE_TEMPLATE')
parser = template.format(train_cmd_quoted='true',default_tol='0.05').split("<<'PY'\n",1)[1].split('\nPY\n')[0]
def point(step,loss,reward,kl):
    return f'=> step {step}: '+json.dumps(dict(loss=loss,reward=reward,kl=kl))+'\n'
with tempfile.TemporaryDirectory() as t:
    log=Path(t)/'train.log'; base=Path(t)/'base.json'
    def run(text):
        log.write_text(text,encoding='utf8')
        p=subprocess.run([sys.executable,'-',str(log),'0',str(base),'full'],input=parser,text=True,capture_output=True)
        if p.returncode not in (0,1) or 'GATE_METRIC ' not in p.stdout: raise RuntimeError(p.stderr)
        return json.loads(p.stdout.split('GATE_METRIC ')[-1])
    run(point(1,2,.5,.3)+'=> perf 1: {"tokens_per_s":100}')
    for test,logtext,want in [('empty','',True),('kl',point(1,2.03,.37,33),True),('loss',point(1,2.08,.5,.3),False),('reward',point(1,2,.34,.3),False),('different_step',point(2,8,.5,.3),True),('throughput_only','=> perf 1: {"tokens_per_s":150}',True)]:
        result=run(logtext);print(test,result);assert result['accepted']==want
```

</details>

```bash
python -B verify_redrsi.py red
python -B check_gate.py red
```

另在 Windows 环境运行了上游测试 `python -B -m unittest discover -s tests -v`。21 项中 17 项通过，3 项报 WinError 193，1 项报 WinError 2，均发生在子进程启动阶段。上述专项检查覆盖的是流程和解析行为，完整测试套件在该环境尚未全部通过。

[返回 RedRSI-RL 案例](redrsi-rl.md) · [怎样设计有说服力的真机对照](experiment.md)
