"""NPU command validation, session setup and resumption."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import socket
import sys
import time
from uuid import uuid4

from graph_rsi.agents import lead
from graph_rsi.memory import best as npu_bank, experience as npu_memory
from graph_rsi.experiment import session as npu_lead, profiling as prof_lead
from graph_rsi.experiment.records import load, save
from graph_rsi.controller import Controller


_OPTIONS = dict(container=str, devices=str, recipe=str, inherit_run=Path, profile_run=Path,
                measured_trials=int, wait_devices_s=int, min_gain=float, patience=int, direction_limit=int)


def arguments(cmd):
    group = cmd.add_argument_group("DSV4.1 八卡持续优化")
    group.add_argument("--executor", choices=("local", "ssh"),
                       help="训练容器内直接执行选 local，远端执行选 ssh 或沿用 --npu")
    group.add_argument("--scope-host", help="本地模式复用旧经验库时的主机标识，默认取本机名")
    group.add_argument("--scope-container", help="本地模式复用旧经验库时的容器标识，默认 local")
    group.add_argument("--npu", metavar="SSH_ALIAS", help="指定已获授权的 SSH 主机和八卡环境")
    group.add_argument("--resume", action="store_true", help="继续原目录的 NPU 任务，保留原截止时间")
    group.add_argument("--autonomous-pass", dest="autonomous", action="store_true", default=None,
                       help="自主读源码、调用 HyperParallel 上游 Pass 或独立编写，禁止复用 RSI 的 Pass，自动采集候选 Prof")
    group.add_argument("--profile-candidates", action="store_true", default=None,
                       help="每轮分析候选与实际父版，给可验证的计时追加独立八卡采样，保留显存否决")
    group.add_argument("--profile-memory", action="store_true", default=None,
                       help="仅对独立采样启用显存跟踪")
    for option, kind in _OPTIONS.items():
        group.add_argument("--" + option.replace("_", "-"), type=kind)


def requested(args):
    return any((args.executor, args.npu, args.resume, args.profile_memory, getattr(args, "autonomous", None),
                getattr(args, "profile_candidates", None))) or any(
        getattr(args, k) is not None for k in (*_OPTIONS, "scope_host", "scope_container"))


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


def _check(args):
    _execution_mode(args)
    if not args.write_pass or not args.trust_python or args.backend not in ("openai", "codex"):
        raise ValueError("设备模式须显式指定 --write-pass、--trust-python 与 openai 或 codex 后端")
    if args.hp or args.workload_py or args.prof or args.scenario != "normal":
        raise ValueError("设备模式使用固定 DSV4.1 负载，不接受 CPU 或模拟参数")
    if getattr(args, "autonomous", False):
        if args.resume or args.profile_run:
            raise ValueError("自主模式由新任务开启，续跑沿用原任务设置，必须采集当前父版")
        args.profile_candidates = True
    if args.resume:
        frozen = (*_OPTIONS, "memory", "budget_s", "target_speedup", "profile_memory", "profile_candidates")
        if args.max_rounds != 4 or any(getattr(args, k) is not None for k in frozen):
            raise ValueError("续跑只使用原任务的设备、预算与经验库")
        return
    if not args.container:
        raise ValueError("SSH 模式需要 --container")
    if not (args.devices and args.recipe) or not 1 <= args.max_rounds <= 100:
        raise ValueError("需要 --devices、--recipe，且最大候选数为 1 至 100")
    memory = args.memory or args.out.resolve().parent / "device-memory"
    if memory.is_symlink() or (memory.exists() and not memory.is_dir()):
        raise ValueError("--memory 需要可信的 NPU 经验库目录")
    # Check device-only path constraints before deploying; the live scope is bound by lead.prepare.
    npu_memory._file(memory, "0" * 64)
    for path, continuous in ((args.inherit_run, False), (args.profile_run, True)):
        if path is None:
            continue
        if not all((path / f"{name}.json").is_file() for name in ("mission", "campaign", "summary")):
            raise ValueError("继承与采样需要完整的已关闭设备任务")
        mission, state = load(path / "mission.json"), load(path / "campaign.json")
        if (not state.get("closed") or state.get("pending") or not mission.get("device")
                or bool(mission.get("continuous")) != continuous):
            raise ValueError("--inherit-run 只导入旧版单轮结果，--profile-run 只复用已关闭的持续任务")
        device = mission["device"]
        if (device.get("host") != args.npu or device.get("container") != args.container
                or device.get("devices") != args.devices):
            raise ValueError("历史任务与设备配置不匹配")
        if not continuous:
            if not npu_memory.history(memory, device["scope"]):
                raise ValueError("--inherit-run 还需通过 --memory 指向含原验收经验的设备库")
        elif not args.inherit_run:
            best = npu_bank.load_best(memory, device["scope"])
            prof_lead.archive(path, dict(device, recipe=args.recipe.rstrip("/")), best["sha256"] if best else "")


def _exit_status(status):
    if not status["learning_complete"] or not status["measured"] or status["stop_reason"] in (
            "blocked", "profile_failed", "restore_failed", "baseline_failed"):
        return 2
    return 0 if status["target_confirmed"] else 1


def execute(args, defaults):
    _check(args)
    out = args.out.resolve()
    spec = None
    if args.resume:
        _, spec = lead.prepare(Namespace(out=out, resume=True, trust_python=True))
        device = spec.get("device", {})
        if device.get("executor", "ssh") != (args.executor or "ssh"):
            raise ValueError("续跑必须使用原任务的执行方式")
        if (not spec.get("continuous") or not spec.get("analyze_prof")
                or (args.executor != "local" and device.get("host") != args.npu)):
            raise ValueError("需要相同主机上的持续采样任务")
        args.budget_s = max(1, spec["deadline"] - time.time())
    else:
        args.budget_s = args.budget_s or 43200
    return run_pair(args, defaults, out, spec)


def run_pair(args, defaults, out, spec):
    """Both continuous NPU entry points use the same submission and review boundary."""
    from graph_rsi.agents.team import Team

    folder = out / ("api-" + uuid4().hex)
    team = Team(Namespace(**{**vars(args), "out": folder}))
    if spec is None:
        _, spec = lead.prepare(Namespace(**vars(args), continuous=True, analyze_prof=True,
                                         seed_pass=None, max_trials=args.max_rounds,
                                         candidate_analysis=bool(getattr(args, "profile_candidates", False))))
    with npu_lead._exclusive(out, ".lead-session.lock"):
        tools = npu_lead.DeviceTools(out, persistent_lead=team.direct_research)
        if tools.spec != spec:
            raise ValueError("设备任务配置已更改")
        if spec.get("autonomous") and spec["continuous"].get("inherited"):
            from graph_rsi.tools import research
            research.check_parent((out / "inherited.py").read_bytes())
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
            if team.direct_research:
                from graph_rsi.agents.persistent import run
                status = run(controller)
            else:
                status = controller.run()
            log.update({k: status[k] for k in ("stop_reason", "measured", "promotions", "target_confirmed",
                                               "best_sha256", "next_action", "learning_complete")})
            log["status"] = "closed" if status["learning_complete"] else "paused"
        finally:
            save(folder / "summary.json", log)
    print(f"设备实验{log['status']}，{status['stop_reason']}，详见 {folder / 'summary.json'}")
    return _exit_status(status)
