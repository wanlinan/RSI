"""Offline campaign around the upstream MFU Riser state machine."""
from __future__ import annotations

import math
import os
from pathlib import Path
import sys

from graph_rsi.backends.simulation.proposal import read_proposal
from graph_rsi.experiment.records import save
from graph_rsi.tools.profiler.profile import analyze
from graph_rsi.backends.cpu import adapter, fx, learning, planner, upstream
from graph_rsi.experiment import source

PHASES = ("precheck", "benchmark", "profile", "validate", "cleanup")
HERE = Path(__file__).resolve().parent


def arguments(sub):
    parser = sub.add_parser("infra", help="使用 HyperInfraRSI 和原生 PassPipeline 进行离线实验")
    actions = parser.add_subparsers(dest="operation", required=True)
    for action, description in (
        ("run", "建立新实验，自动提案、验收和复盘"),
        ("init", "只建立新实验并测基线"),
        ("step", "接收一份 Codex 提案，或根据状态执行独立复测"),
        ("status", "检查证据，刷新下一步上下文"),
        ("resume", "从当前最佳方案继续离线自动循环"),
        ("recover", "用官方控制器清理中断实验并登记失败"),
        ("finalize", "核对全部实验并写回离线经验库"),
    ):
        p = actions.add_parser(action, help=description)
        p.add_argument("--out", type=Path, required=True, help="实验目录")
        p.add_argument("--hp", type=Path, default=os.getenv("HP_ROOT"), help="HyperParallel 检出目录，默认 HP_ROOT")
        if action in ("run", "init", "step", "resume"):
            p.add_argument("--trust-python", action="store_true", help="在本机以当前权限执行可信负载和 Pass 源码")
        if action in ("run", "resume"):
            p.add_argument("--codex", action="store_true", help="调用 Codex CLI 生成并直接运行源码，仅限隔离环境")
        if action in ("run", "init"):
            p.add_argument("--memory", type=Path, help="用于跨任务复用的专用离线目录，默认为实验目录下的 memory")
            p.add_argument("--prof", type=Path, help="单卡 Ascend CSV，仅作为候选选择依据")
            p.add_argument("--graph", type=Path, help="离线特征链 JSON，默认使用内置训练小图")
            p.add_argument("--max-trials", type=int, default=5, help="基线后的总次数，包含失败和复测")
            p.add_argument("--budget-s", type=int, default=900)
            p.add_argument("--target-mfu", type=float, help="模拟 MFU 目标，默认 33%%")
            p.add_argument("--workload-py", type=Path, help="可信训练小模型，启用 Agent Python Pass 模式")
            p.add_argument("--target-speedup", type=float, help="Python Pass 模式下 CPU 加速比目标，默认 1.10")
            p.add_argument("--stress-memory", action="store_true", help="首次尝试较宽的模拟工作区，验证超限反馈")
            p.add_argument("--trainer", action="store_true", help="每轮额外验证并采样 TextTrainer.train_step")
        elif action == "step":
            p.add_argument("--proposal", type=Path, help="当前上下文下的单个 JSON 提案，复测时不填")
            p.add_argument("--pass-py", type=Path, help="本轮 Codex 编写的 Python Pass 源文件")
        elif action == "finalize":
            p.add_argument("--lessons", type=Path, help="可选的 Agent 离线经验 JSON 数组")


def _commands():
    return {stage: [sys.executable, "-B", "-X", "utf8", str(HERE / "adapter.py"), stage] for stage in PHASES}


def _validators(hp):
    local = list(HERE.parents[1].rglob("*.py"))
    return sorted(str(path) for path in [*local, *(hp / name for name in upstream.TRACKED)])


def _initialize(ctl, run, hp, args):
    if run.exists():
        raise ValueError("新实验需要未使用的目录，接续请用 infra resume")
    if args.workload_py:
        if not args.trust_python or (args.operation == "run" and not args.codex):
            raise ValueError("源码实验请用 init --trust-python，自动生成并执行另需 run --codex")
        if args.graph or args.target_mfu is not None or args.stress_memory:
            raise ValueError("Python 源码实验使用 --workload-py 和 --target-speedup，不能混用模拟配置")
        speedup = 1.1 if args.target_speedup is None else args.target_speedup
        if not math.isfinite(speedup) or speedup <= 1:
            raise ValueError("CPU 加速比目标必须大于 1")
        raw = source.read(args.workload_py)
        digest = source.sha(raw)
        args.trainer = True
    else:
        if args.target_speedup is not None or getattr(args, "codex", False) or args.trust_python:
            raise ValueError("源码选项需要 --workload-py")
        digest = None
    if args.target_mfu is None:
        args.target_mfu = 33
    if not math.isfinite(args.target_mfu) or not 0 < args.target_mfu <= 100:
        raise ValueError("模拟 MFU 目标必须在 (0, 100] 内")
    profile = analyze(args.prof) if args.prof else None
    graph = None if digest else fx.validate_graph(read_proposal(args.graph) if args.graph else fx.DEFAULT_GRAPH)
    memory = args.memory.resolve() if args.memory else run / "memory"
    if memory == run or (memory.is_relative_to(run) and memory != run / "memory"):
        raise ValueError("自定义经验目录须与实验输出分开")
    if run.is_relative_to(memory) or memory.is_relative_to(hp) or run.is_relative_to(hp):
        raise ValueError("离线实验与经验目录必须独立于 HyperParallel 检出目录")
    cfg = dict(schema="mfu-riser/v1", simulation=True, hyper_parallel=str(hp), revision=upstream.REVISION,
               rsi_mode="acceptance", learning_repository=str(memory), graph_profile=profile,
               graph_stress=args.stress_memory, graph=graph, trainer=args.trainer,
               workload=adapter.workload(graph, args.trainer, digest), commands=_commands(),
               validator_files=_validators(hp), performance_policy=dict(validation_level="acceptance",
               tunable_workload_fields=[], flops_accounting={"method": "architecture_aware"}),
               noise_fraction=.02, target_mfu_percent=args.target_mfu, max_trials=args.max_trials,
               max_seconds=args.budget_s, command_timeout_seconds=min(args.budget_s, 180))
    if digest:
        cfg.update(workload_sha256=digest, target_speedup=speedup,
                   target_mfu_percent=source.BASE_SCORE * speedup, noise_fraction=.05)
    ctl.validate_config(cfg)
    if args.memory and not memory.is_relative_to(run):
        learning.prepare(memory)
    ctl.initialize(run, cfg)
    if digest:
        (run / "workload.py").write_bytes(raw)
    learning.prepare(memory)


def _check(ctl, run, hp):
    cfg, state = ctl.load_run(run)
    digest = cfg.get("workload_sha256")
    if digest:
        source.read(run / "workload.py", digest)
        if not cfg["trainer"] or cfg["graph"] is not None or cfg["target_mfu_percent"] != source.BASE_SCORE * cfg["target_speedup"]:
            raise ValueError("源码实验配置已改变")
    if (cfg.get("simulation") is not True or cfg.get("hyper_parallel") != str(hp)
            or cfg.get("revision") != upstream.REVISION or cfg["commands"] != _commands()
            or cfg["validator_files"] != _validators(hp) or type(cfg.get("trainer")) is not bool
            or cfg["workload"] != adapter.workload(None if digest else fx.validate_graph(cfg["graph"]), cfg["trainer"], digest)
            or cfg.get("rsi_mode") != "acceptance"):
        raise ValueError("不是当前版本的离线实验，或实验命令、环境已变更")
    return cfg, state


def _refresh(ctl, run):
    ctx = planner.context(ctl, run)
    ctx["suggestion"] = planner.suggestion(ctx)
    save(run / "graph_context.json", ctx)
    print(f"离线实验 · 已记录 {len(ctx['history'])} 次，最佳 {ctx['parent']}，下一步 {ctx['next_action']}",
          flush=True)
    return ctx


def _trial(ctl, run, ctx, proposal=None, raw=None):
    if (run / "rsi/review.json").exists() or (run / "rsi/applied.json").exists():
        raise ValueError("已有复盘记录，不能再发起实验")
    data = planner.plan(ctl, run, ctx, proposal, raw)
    result = ctl.run_trial(run, data)
    print(f"{result['id']} {data['kind']} {result['decision']} {data['actions']}", flush=True)
    updated = _refresh(ctl, run)
    if result["decision"] == "crash":
        rows = updated["history"]
        if ctx.get("workload_sha256") and data["kind"] == "candidate" and not updated["pending"] and rows[-1]["failure"]:
            return updated
        if updated["pending"] or not rows or rows[-1]["failure"] != "memory_limit":
            raise RuntimeError(f"实验中断，检查 {run / 'trials' / result['id']} 和阶段日志。{result['reason']}")
    return updated


def _finish(ctl, run, ctx, drafts=None):
    if ctx["pending"] or not ctx["history"]:
        raise ValueError("实验尚未清理或缺少基线记录")
    cfg, state = ctl.load_run(run)
    report = learning.review(ctl.LEARNING, Path(cfg["learning_repository"]), run, drafts)
    if not report["complete"]:
        raise ValueError(f"经验整合未完成，{report['reason']}")
    # Native report() normally calls synchronize again, potentially re-queueing
    # a deliberately stopped, under-budget run. Supply the sealed review instead.
    original = ctl.learning_checkpoint
    try:
        ctl.learning_checkpoint = lambda *_: report
        path = ctl.report(run)
    finally:
        ctl.learning_checkpoint = original
    warning = "> Offline simulation. MFU, rank timings and memory are synthetic. CPU graph checks are real."
    if cfg.get("workload_sha256"):
        warning = "> CPU only. MFU here is a normalized score, 30 times paired speedup. No hardware MFU, throughput or accelerator memory was measured."
    path.write_text(warning + "\n\n" + path.read_text() + "\n", encoding="utf-8")
    ctx = _refresh(ctl, run)
    decision = "已独立复测达标" if state["target_confirmed"] else "未确认达标"
    if cfg.get("workload_sha256"):
        summary = source.summary(ctx, cfg, decision)
        if (run / "author_stop.json").is_file():
            summary += ["", "Codex 已停止提案。[停止理由](author_stop.json)"]
        if ctx["rules"]:
            save(run / "pass.json", source.export(ctl, run, ctx, cfg))
    else:
        summary = _simulation_report(run, ctx, cfg, decision, state)
    _publish(run, summary, report, decision)


def _simulation_report(run, ctx, cfg, decision, state):
    summary = ["# 静态图离线实验", "", "**CPU 图改写、步时和数值校验为实测。MFU、多卡步时和显存均为模拟。**", "",
               f"模拟目标 {cfg['target_mfu_percent']}%，{decision}。复盘已覆盖 {len(ctx['history'])} 次实验。",
               f"停止原因为 `{ctx['stop_reason'] or 'planner_stopped'}`。", "",
               "原生节点为小模型 GraphCompiler 的调用数。其 CPU 步时包含清梯度、前反向和 SGD，预热 3 步后取 20 步中位数。",
               "CPU 计时仅供诊断，未参与模拟晋级，也无法推断 NPU 收益。", "",
               "| 试验 | 结果 | 规则与工作区 | 原生节点 | TextTrainer 节点 | CPU 步时 μs | 模拟 MFU | 模拟增量 MiB |",
               "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for item in ctx["history"]:
        mfu = item["simulated_mfu"]
        rate = f"{mfu:.2f}%" if mfu is not None else "—"
        peak = (item.get("memory") or {}).get("max_extra_mib", "—")
        name = item["id"]
        native = item["native"] or {}
        trainer = item["trainer"]
        calls = trainer["nodes"][-1] if trainer else "—"
        timing = round(native["cpu_step_median_us"], 2) if native else "—"
        summary.append(f"| [{name}](trials/{name}/result.json) | {item['failure'] or item['decision']} | "
                       f"{', '.join(item['actions']) or '原图'} | {native.get('nodes', '—')} | {calls} | {timing} | {rate} | {peak} |")
    if cfg["trainer"]:
        summary += ["", "TextTrainer 列为 CPU 小模型的训练器联合图，含按 token 加权的损失计算。"
                    "通过验收的候选已与原图和 eager 对照两次更新的损失、梯度及参数。"]
    else:
        summary += ["", "本次只运行编译器小图。加 `--trainer` 可同时验证 TextTrainer。"]
    summary += ["", "## 最佳方案中的等价改写", ""]
    for rule in ctx["rules"]:
        summary.append(f"- `{' → '.join(rule['pattern'])}` 缩短为 `{' → '.join(rule['replacement']) or '输入'}`")
    if ctx["rules"]:
        save(run / "pass.json", dict(schema="graph-rsi/pass/v1", simulation=True, revision=upstream.REVISION,
             trial=ctx["parent"], result_sha256=state["result_hashes"][ctx["parent"]],
             target_confirmed=state["target_confirmed"], rules=ctx["rules"]))
        summary += ["", "[导出的候选规则](pass.json)仅用于重新测试，不能据此部署。"]
    else:
        summary.append("没有通过验收的图改写。")
    return summary


def _publish(run, summary, report, decision):
    summary += ["", "## 经验去向", ""]
    labels = {"new": "写入", "reuse": "复用", "defer": "仅本次保留"}
    for item in report["lessons"]:
        label = labels.get(item["decision"], item["decision"])
        summary.append(f"- {label} `{item['id']}`。{item['reason']}")
    if not report["lessons"]:
        summary.append("没有可积累的经验。")
    summary += ["", "[实验台账](REPORT.md) · [经验回写](RSI_REPORT.md) · [下一步上下文](graph_context.json)"]
    (run / "GRAPH_REPORT.md").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"离线目标{decision}，经验 {report['state']}。{run / 'GRAPH_REPORT.md'}")


def execute(args):
    """One invocation manages either one Agent step or a bounded offline replay."""
    if args.hp is None:
        raise ValueError("请用 --hp 或 HP_ROOT 指定 HyperParallel 工作区")
    hp, run = args.hp.resolve(strict=True), args.out.resolve()
    ctl = upstream.controller(hp)
    op = args.operation
    fresh = op in ("init", "run")
    if fresh:
        _initialize(ctl, run, hp, args)
    cfg, _ = _check(ctl, run, hp)
    code = cfg.get("workload_sha256")
    if code and op in ("step", "resume") and not args.trust_python:
        raise ValueError("执行候选和复测须显式传入 --trust-python")
    if not code and (getattr(args, "codex", False) or getattr(args, "pass_py", None)):
        raise ValueError("当前任务没有启用 Python Pass")
    # Use the same platform lock implementation as the controller, on a
    # separate directory to protect the planner and the final review too.
    guard = run / "rsi"
    with ctl.exclusive(guard):
        ctx = _refresh(ctl, run)
        if op == "status":
            return 0
        if op == "recover":
            if not ctx["pending"]:
                raise ValueError("没有待恢复的实验")
            ctl.recover(run)
            _refresh(ctl, run)
            return 0
        if op == "step":
            proposal = read_proposal(args.proposal) if args.proposal else None
            _trial(ctl, run, ctx, proposal, source.read(args.pass_py) if args.pass_py else None)
            return 0
        if op == "finalize":
            _finish(ctl, run, ctx, read_proposal(args.lessons) if args.lessons else None)
            return 0
        if fresh:
            ctx = _trial(ctl, run, ctx)
            if op == "init":
                return 0
        while ctx["next_action"] in ("baseline", "propose", "confirm_best", "write_pass"):
            if ctx["next_action"] == "write_pass":
                if not args.codex:
                    raise ValueError("需要 Agent 编写源码后用 step 提交，或显式传入 --codex 自动执行")
                from graph_rsi.backends.cpu.author import generate
                proposal, raw = generate(ctx, run)
                if proposal is None:
                    break
                try:
                    planner._candidate(ctx, proposal, raw)
                except ValueError as exc:
                    # A bad proposal is never executed. Allow one bounded repair.
                    latest = _refresh(ctl, run)
                    if latest["next_action"] != "write_pass":
                        ctx = latest
                        continue
                    ctx = latest
                    proposal, raw = generate(ctx, run, str(exc))
                    if proposal is None:
                        break
                latest = planner.context(ctl, run)
                if latest["next_action"] == "finalize":
                    ctx = latest
                    break
                if latest["context_id"] != ctx["context_id"]:
                    raise ValueError("生成提案期间证据发生变化，请刷新上下文")
                ctx = _trial(ctl, run, ctx, proposal, raw)
            else:
                ctx = _trial(ctl, run, ctx, ctx["suggestion"])
        if ctx["next_action"] not in ("no_match", "finalize", "closed", "write_pass"):
            raise ValueError(f"需要检查实验状态 {ctx['next_action']}")
        _finish(ctl, run, ctx)
        return 0
