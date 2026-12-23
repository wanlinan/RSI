"""NPU command validation, session setup and resumption."""
from __future__ import annotations

from argparse import Namespace
from pathlib import Path
import socket
import sys
import time
from uuid import uuid4

from graph_rsi.memory import best as npu_bank, experience as npu_memory
from graph_rsi.experiment import session, profiling
from graph_rsi.experiment.records import load, save
from graph_rsi.controller import Controller


_OPTIONS = {
    "container": (str, "SSH 主机中已启动的训练容器名"),
    "devices": (str, "以逗号分隔的八个设备编号"),
    "recipe": (str, "训练容器中包含 env.sh 和 config.yaml 的绝对路径"),
    "profile_run": (Path, "先分析同一父版的已归档任务，再采集当前任务的性能数据"),
    "measured_trials": (int, "目标有效计时次数，不能超过 --max-rounds"),
    "wait_devices_s": (int, "单次等待设备空闲的秒数，计入总预算"),
    "min_gain": (float, "相对父版的最小步时降幅，默认 0.005"),
    "patience": (int, "连续未晋级的候选上限，默认 10"),
    "direction_limit": (int, "未晋级的不同优化方向上限，默认 3"),
}


def arguments(cmd):
    cmd.add_argument("--out", type=Path, required=True, help="新实验目录，续跑时指向原目录")
    cmd.add_argument("--backend", choices=("openai", "codex"), required=True,
                     help="角色使用 Responses API 或已登录的 Codex CLI，会发送证据并消耗模型额度")
    cmd.add_argument("--model", help="默认模型，可用各角色的环境变量覆盖")
    cmd.add_argument("--write-pass", action="store_true", help="允许模型编写 Python Pass")
    cmd.add_argument("--trust-python", action="store_true", help="允许以训练账号的权限执行可信配置与生成的代码")
    cmd.add_argument("--resume", action="store_true", help="沿用原任务的设备、经验库与截止时间")
    cmd.add_argument("--memory", type=Path, help="可信经验库，默认与输出目录同级的 device-memory")
    cmd.add_argument("--max-rounds", type=int, help="候选提交上限，默认 4，最多 100")
    cmd.add_argument("--budget-s", type=int, help="总时间预算，默认 43200 秒，上限 86400 秒")
    cmd.add_argument("--target-speedup", type=float, help="相对原图的目标加速比，默认 1.02")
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


def _check(args):
    _execution_mode(args)
    if not args.write_pass or not args.trust_python:
        raise ValueError("须显式指定 --write-pass 和 --trust-python")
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
    npu_memory._file(memory, "0" * 64)
    if args.profile_run:
        path = args.profile_run
        if not all((path / f"{name}.json").is_file() for name in ("mission", "campaign", "summary")):
            raise ValueError("--profile-run 需要完整的已关闭设备任务")
        mission, state = load(path / "mission.json"), load(path / "campaign.json")
        device = mission.get("device", {})
        if not state.get("closed") or state.get("pending") or not mission.get("continuous"):
            raise ValueError("--profile-run 只复用已关闭的持续任务")
        if (device.get("host") != args.npu or device.get("container") != args.container
                or device.get("devices") != args.devices):
            raise ValueError("历史任务与设备配置不匹配")
        best = npu_bank.load_best(memory, device["scope"])
        profiling.archive(path, dict(device, recipe=args.recipe.rstrip("/")), best["sha256"] if best else "")


def _exit_status(status):
    if not status["learning_complete"] or not status["measured"] or status["stop_reason"] in (
            "blocked", "profile_failed", "restore_failed", "baseline_failed"):
        return 2
    return 0 if status["target_confirmed"] else 1


def execute(args, defaults):
    from graph_rsi.agents.team import Team

    _check(args)
    out = args.out.resolve()
    if args.resume:
        spec = load(out / "mission.json")
        device = spec.get("device", {})
        if device.get("executor", "ssh") != (args.executor or "ssh"):
            raise ValueError("续跑必须使用原任务的执行方式")
        if (not spec.get("continuous") or not spec.get("analyze_prof")
                or (args.executor != "local" and device.get("host") != args.npu)):
            raise ValueError("需要相同主机上的持续采样任务")
        args.budget_s = max(1, spec["deadline"] - time.time())
    else:
        args.budget_s = 43200 if args.budget_s is None else args.budget_s
    folder = out / ("api-" + uuid4().hex)
    team = Team(Namespace(**{**vars(args), "out": folder}))
    if not args.resume:
        _, spec = session.prepare(args, out)
    with session._exclusive(out, ".lead-session.lock"):
        tools = session.DeviceTools(out)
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
            status = Controller(team, tools, log, defaults).run()
            log.update({k: status[k] for k in ("stop_reason", "measured", "promotions", "target_confirmed",
                                               "best_sha256", "next_action", "learning_complete")})
            log["status"] = "closed" if status["learning_complete"] else "paused"
        finally:
            save(folder / "summary.json", log)
    print(f"设备实验{log['status']}，{status['stop_reason']}，详见 {folder / 'summary.json'}")
    return _exit_status(status)
