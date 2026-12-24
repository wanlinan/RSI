"""NPU command validation, session setup and resumption."""
from __future__ import annotations

import argparse
import os
import socket
import sys
import time
from argparse import Namespace
from pathlib import Path
from uuid import uuid4

from graph_rsi.controller import Controller
from graph_rsi.experiment import profiling, session, storage
from graph_rsi.experiment.judge import DEFAULT
from graph_rsi.experiment.records import exclusive, load, save
from graph_rsi.experiment.scheduler import DEFAULT_MIN_GAIN
from graph_rsi.memory import bank

_OPTIONS = {
    "container": (str, "SSH 主机中已启动的训练容器名"),
    "devices": (str, "以逗号分隔的八个设备编号"),
    "recipe": (str, "训练容器中包含 env.sh 和 config.yaml 的绝对路径"),
    "profile_run": (Path, "先分析同一父版的已归档任务，再采集当前任务的性能数据"),
    "measured_trials": (int, "目标有效计时次数，不能超过候选提交上限"),
    "wait_devices_s": (int, "单次等待设备空闲的秒数，计入总预算"),
    "min_gain": (float, f"相对父版的最小稳态步时降幅，默认 {DEFAULT_MIN_GAIN}"),
    "patience": (int, "连续未晋级的候选上限，默认 10"),
    "direction_limit": (int, "未晋级的不同优化方向上限，默认 3"),
}


def arguments(cmd, *, lead=False):
    cmd.add_argument("--out", type=Path, required=True, help="新实验目录，续跑时指向原目录")
    if lead:
        cmd.set_defaults(backend="codex", write_pass=True)
        cmd.add_argument("--continuous", action="store_true", help="新建 Codex 持续优化任务")
        cmd.add_argument("--analyze-prof", action="store_true", help="兼容原命令，持续优化始终分析采样")
        cmd.add_argument("--max-trials", type=int, dest="max_rounds", help="候选提交上限，默认 100")
    else:
        cmd.add_argument("--backend", choices=("openai", "codex"), required=True,
                         help="选择 Responses API 或已登录的 Codex CLI，均会发送证据并消耗模型额度")
        cmd.add_argument("--write-pass", action="store_true", help="允许性能优化 Agent 提交 Python 实现")
        cmd.add_argument("--max-rounds", type=int, help="候选提交上限，默认 4，最多 100")
    cmd.add_argument("--until-deadline", action="store_true", help="按时间预算持续优化，不按轮数、方向数或连续落选数停止")
    cmd.add_argument("--workspace", type=Path, help="本地 Codex 自主开发目录，包含独立的 hyper-parallel 副本")
    cmd.add_argument("--model", help="默认 gpt-6.2-sol，可用各角色的环境变量覆盖")
    cmd.add_argument("--trust-python", action="store_true", help="允许以训练账号的权限执行可信配置与生成的代码")
    cmd.add_argument("--resume", action="store_true", help="沿用原任务的设备、经验库与截止时间")
    cmd.add_argument("--memory", type=Path, help="可信经验库，默认与输出目录同级的 device-memory")
    cmd.add_argument("--budget-s", type=int, help="总时间预算，默认 43200 秒，上限 86400 秒")
    cmd.add_argument("--target-speedup", type=float, help="相对原图的目标加速比，默认 1.02")
    accuracy = cmd.add_argument_group("性能优化 Agent 数值诊断")
    accuracy.add_argument("--investigate-accuracy", action="store_true", help="数值验收失败时由性能优化 Agent 调查原因")
    accuracy.add_argument("--accuracy-skills", type=Path, help="保存和复用经过验证的精度定位方法")
    accuracy.add_argument("--accuracy-steps", type=int, help="每次精度调查操作上限，默认 10，范围 1 至 20")
    group = cmd.add_argument_group("DSV4.1 八卡训练")
    group.add_argument("--executor", choices=("local", "ssh"),
                       help="训练容器内用 local，远端用 ssh 或直接指定 --npu")
    group.add_argument("--scope-host", help="本地匹配经验库的主机标识，默认取本机名")
    group.add_argument("--scope-container", help="本地匹配经验库的容器标识，默认 local")
    group.add_argument("--npu", metavar="SSH_ALIAS", help="已获授权的 SSH 主机别名")
    group.add_argument("--autonomous-pass", dest="autonomous", action="store_true",
                       help="自主阅读 HyperParallel 源码、调用上游 Pass 或独立编写，自动采集候选 Prof")
    group.add_argument("--profile-candidates", action="store_true",
                       help="对合规候选追加独立八卡采样，每轮分析候选与实际父版")
    group.add_argument("--profile-memory", action="store_true", help="在独立采样时跟踪显存")
    for option, (kind, help_text) in _OPTIONS.items():
        group.add_argument("--" + option.replace("_", "-"), type=kind, help=help_text)


def _execution_mode(args):
    """Keep the transport separate from the host/container identity used by the bank."""
    local = args.executor == "local"
    scoped = args.scope_host is not None or args.scope_container is not None
    if not local:
        if scoped:
            raise ValueError("--scope-host 和 --scope-container 仅适用于 --executor local")
        if not args.npu:
            raise ValueError("需要 --executor local 或 --npu SSH_ALIAS")
        return
    if not sys.platform.startswith("linux"):
        raise ValueError("--executor local 需要在 Linux NPU 训练环境内启动")
    if args.npu is not None or args.container is not None:
        raise ValueError("本地执行不接受 SSH 参数 --npu 或 --container")
    if args.resume:
        if scoped:
            raise ValueError("续跑沿用原任务的经验库标识")
        return
    if scoped and not (args.scope_host and args.scope_container):
        raise ValueError("复用旧经验库时请同时指定 --scope-host 和 --scope-container")
    # prepare() and the versioned mission use these two names for both modes.
    args.npu = args.scope_host or socket.gethostname()
    args.container = args.scope_container or "local"


def _check_accuracy(args, memory):
    if not args.investigate_accuracy:
        if args.accuracy_skills or args.accuracy_steps is not None:
            raise ValueError("精度分析选项需要 --investigate-accuracy")
        return
    if args.accuracy_steps is None:
        args.accuracy_steps = 10
    if not 1 <= args.accuracy_steps <= 20:
        raise ValueError("--accuracy-steps 需要在 1 到 20 之间")
    if args.accuracy_skills:
        path = args.accuracy_skills.resolve()
        hp = Path(os.environ["HP_ROOT"]) if os.getenv("HP_ROOT") else None
        for root in (args.out, hp, memory, args.profile_run):
            if root and (path.is_relative_to(root.resolve()) or root.resolve().is_relative_to(path)):
                raise ValueError("精度方法库必须与实验、源码、经验库和历史采样目录分开")


def _check(args, spec):
    if args.cmd == "lead":
        if args.resume:
            if args.continuous or args.analyze_prof:
                raise ValueError("续跑沿用原任务配置")
            if not args.npu and not args.executor:
                device = spec["device"]
                args.executor = device.get("executor", "ssh")
                if args.executor == "ssh":
                    args.npu = device["host"]
        elif not args.continuous:
            raise ValueError("lead 需要 --continuous 或 --resume")
        elif args.max_rounds is None:
            args.max_rounds = 100
    _execution_mode(args)
    if not args.write_pass or not args.trust_python:
        required = "--trust-python" if args.cmd == "lead" else "--write-pass 和 --trust-python"
        raise ValueError(f"须显式指定 {required}")
    if getattr(args, "until_deadline", False) and (args.resume or args.measured_trials is not None):
        raise ValueError("续跑沿用原停止条件，新建任务请选择时间或轮次目标")
    if args.autonomous:
        if args.resume or args.profile_run:
            raise ValueError("自主模式由新任务开启，续跑沿用原任务设置，必须采集当前父版")
        args.profile_candidates = True
    if args.resume:
        frozen = (*_OPTIONS, "memory", "budget_s", "target_speedup", "max_rounds")
        if args.profile_memory or args.profile_candidates or any(getattr(args, k) is not None for k in frozen):
            raise ValueError("续跑只使用原任务的设备、预算与经验库")
        return
    if not args.container:
        raise ValueError("SSH 模式需要 --container")
    if not (args.devices and args.recipe):
        raise ValueError("需要 --devices 和 --recipe")
    memory = args.memory or args.out.resolve().parent / "device-memory"
    if memory.is_symlink() or (memory.exists() and not memory.is_dir()):
        raise ValueError("--memory 需要可信的 NPU 经验库目录")
    _check_accuracy(args, memory)
    bank._file(memory, "0" * 64)
    if args.profile_run:
        path = storage.ledger(args.profile_run)
        if not all((path / f"{name}.json").is_file() for name in ("mission", "campaign", "summary")):
            raise ValueError("--profile-run 需要完整的已关闭设备任务")
        mission, state = load(path / "mission.json"), load(path / "campaign.json")
        device = mission.get("device", {})
        if not state.get("closed") or state.get("pending") or not mission.get("continuous"):
            raise ValueError("--profile-run 只复用已关闭的持续任务")
        if (device.get("host") != args.npu or device.get("container") != args.container
                or device.get("devices") != args.devices):
            raise ValueError("历史任务与设备配置不匹配")
        best = bank.load_best(memory, device["scope"])
        profiling.archive(path, dict(device, recipe=args.recipe.rstrip("/")), best["sha256"] if best else "")


def _exit_status(status):
    if not status["learning_complete"] or not status["measured"] or status["stop_reason"] in (
            "blocked", "profile_failed", "restore_failed", "baseline_failed"):
        return 2
    return 0 if status["target_confirmed"] else 1


def execute(args, defaults):
    out = args.out.resolve()
    spec = load(storage.ledger(out) / "mission.json") if args.resume else None
    _check(args, spec)
    if args.resume:
        device = spec.get("device", {})
        if device.get("executor", "ssh") != (args.executor or "ssh"):
            raise ValueError("续跑必须使用原任务的执行方式")
        if (not spec.get("continuous") or not spec.get("analyze_prof")
                or (args.executor != "local" and device.get("host") != args.npu)):
            raise ValueError("需要相同主机上的持续采样任务")
        _check_accuracy(args, Path(spec["memory"]))
        args.budget_s = max(1, spec["deadline"] - time.time())
    else:
        args.budget_s = 43200 if args.budget_s is None else args.budget_s
    return run_team(args, defaults, out, spec)


def run_team(args, defaults, out, spec):
    """Both NPU entry points run the same three isolated roles."""
    from graph_rsi.agents.team import Team

    directory = storage.ledger(out) if spec is not None else out / storage.PRIVATE
    folder = directory / ("api-" + uuid4().hex)
    team = Team(Namespace(**{**vars(args), "out": folder}))
    if spec is None:
        out, spec = session.prepare(args, out)
    else:
        out = directory
    with exclusive(out, ".lead-session.lock"):
        tools = session.DeviceTools(out, persistent_lead=team.direct_research)
        if tools.spec != spec:
            raise ValueError("设备任务配置已更改")
        if spec.get("autonomous") and spec["continuous"].get("inherited"):
            from graph_rsi.tools import research
            research.check_parent((out / "inherited.py").read_bytes())
        tools.index_rounds()
        if args.resume:
            state = load(out / "campaign.json")
            tools._check_archive(state)
            if state["closed"]:
                path = out / "summary.json"
                status = tools._status(state)
                if path.exists():
                    if load(path)["context_id"] != status["context_id"]:
                        raise ValueError("归档摘要与当前实验不匹配")
                    if spec.get("candidate_analysis") and not (out / "overlap-report.md").exists():
                        from graph_rsi.experiment.overlap_report import export
                        export(tools, state)
                else:
                    tools._summary(state)
                return _exit_status(status)
        folder.mkdir()
        team.deadline = min(team.deadline, time.monotonic() + spec["deadline"] - time.time())
        team.start()
        log = dict(backend=args.backend, status="interrupted", rejections=[])
        try:
            controller = Controller(team, tools, log, defaults)
            if (team.direct_research and spec.get("autonomous") and spec["device"].get("executor") == "local"
                    and not getattr(team, "accuracy", None)):
                from graph_rsi.agents.direct import run
                status = run(controller, getattr(args, "workspace", None))
            elif team.direct_research:
                from graph_rsi.agents.persistent import run
                status = run(controller)
            else:
                status = controller.run()
            log.update({k: status[k] for k in ("stop_reason", "measured", "promotions", "target_confirmed",
                                               "best_sha256", "next_action", "learning_complete")})
            log["status"] = "closed" if status["learning_complete"] else "paused"
        finally:
            save(folder / "summary.json", log)
    report = storage.root(out) / "README.md" if out.name == storage.PRIVATE else folder / "summary.json"
    print(f"设备实验{log['status']}，{status['stop_reason']}，详见 {report}")
    return _exit_status(status)


def parser():
    root = argparse.ArgumentParser(prog="python -m graph_rsi", description="HyperParallel DSV4.1 八卡静态图持续优化")
    commands = root.add_subparsers(dest="cmd", required=True)
    cmd = commands.add_parser("api-multi", help="运行性能优化、Reviewer 和 Lead 三 Agent 优化")
    arguments(cmd)
    lead = commands.add_parser("lead", help="以 Codex 运行同一三 Agent 持续优化流程")
    arguments(lead, lead=True)
    return root


def cli(argv=None):
    return execute(parser().parse_args(argv), DEFAULT)


def main():
    try:
        return cli()
    except KeyboardInterrupt:
        return 130
    except (ImportError, OSError, RuntimeError, ValueError) as err:
        print(f"运行失败，{err}", file=sys.stderr)
        return 2
