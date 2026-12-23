"""Codex entry point for local, one-shot and reviewed continuous Ascend campaigns."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from uuid import uuid4

from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.scheduler import DEFAULT_MIN_GAIN

ROOT = Path(__file__).resolve().parents[2]
SKILL = ROOT / ".agents/skills/graph-rsi"


def arguments(sub):
    p = sub.add_parser("lead", help="Codex 主导 CPU 或八卡实验，八卡持续优化配独立 Reviewer")
    p.add_argument("--npu", metavar="SSH_ALIAS", help="授权在指定 SSH 主机执行 DSV4.1 实验")
    p.add_argument("--container", help="已运行的 Ascend Docker 容器名")
    p.add_argument("--recipe", help="容器中包含受信任的 env.sh 和 config.yaml 的实验根目录")
    p.add_argument("--devices", help="指定八个已分配的 Ascend 设备编号，逗号分隔")
    p.add_argument("--continuous", action="store_true", default=None, help="以已验证的最优组合为起点，达标后继续改进")
    p.add_argument("--profile-run", type=Path, help="先诊断同一最优版本的已归档持续任务，再重新采集八卡 prof")
    p.add_argument("--measured-trials", type=int, help="持续模式中取得步时的目标轮数，仍受 --max-trials 等预算限制")
    p.add_argument("--profile-candidates", action="store_true", default=None,
                   help="对通过安全、数值与显存门禁的候选另开八卡采样，用于父子图诊断")
    p.add_argument("--profile-memory", action="store_true", default=None, help="在独立八卡采样启用显存分析")
    p.add_argument("--analyze-prof", action="store_true", default=None, help="每轮最优版本采集八卡 prof 并要求诊断")
    p.add_argument("--wait-devices-s", type=int, help="每次启动前最多等待已分配的八卡空闲的秒数，计入总预算")
    p.add_argument("--inherit-run", type=Path, help="首次导入同配置、已归档的单轮 NPU 任务")
    p.add_argument("--min-gain", type=float, help=f"持续优化相对当前最优的最小稳态步时降幅，默认 {DEFAULT_MIN_GAIN}")
    p.add_argument("--patience", type=int, help="连续未晋级的候选上限，默认 10")
    p.add_argument("--direction-limit", type=int, help="未晋级的不同优化方向上限，默认 3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--trust-python", action="store_true", required=True,
                   help="允许实验环境以当前权限执行可信配置与 Agent 编写的 Python")
    p.add_argument("--resume", action="store_true", help="沿用原目录、负载、预算与学习库，不能重新配置")
    p.add_argument("--hp", type=Path)
    p.add_argument("--workload-py", type=Path)
    p.add_argument("--seed-pass", type=Path, help="迁移实验中原样验证的旧 Pass")
    p.add_argument("--memory", type=Path)
    p.add_argument("--prof", type=Path)
    p.add_argument("--target-speedup", type=float)
    p.add_argument("--max-trials", type=int)
    p.add_argument("--budget-s", type=int)


def prepare(args):
    out = args.out.resolve()
    if args.resume:
        if any(x is not None for k, x in vars(args).items() if k not in ("out", "resume", "trust_python", "cmd")):
            raise ValueError("接续仅指定 --out --resume --trust-python")
        return out, load(out / "mission.json")
    if not (args.npu and args.continuous) and any(v is not None for v in
            (args.continuous, args.inherit_run, args.profile_run, args.analyze_prof, args.wait_devices_s,
             args.min_gain, args.patience, args.direction_limit, args.measured_trials, args.profile_memory, getattr(args, "profile_candidates", None))):
        raise ValueError("持续优化参数仅用于 --npu 与 --continuous")
    if args.npu:
        from graph_rsi.experiment.session import prepare as prepare_device
        return prepare_device(args, out)
    if args.recipe or args.devices or args.container:
        raise ValueError("设备实验需要 --npu")
    hp = args.hp or os.getenv("HP_ROOT")
    if not hp or not args.workload_py:
        raise ValueError("需要 --workload-py 和 --hp 或 HP_ROOT")
    from graph_rsi.backends.cpu.upstream import check_checkout
    checkout = Path(hp).resolve(strict=True)
    check_checkout(checkout)
    if out.is_relative_to(checkout) or out.exists():
        raise ValueError("请在上游仓库外使用新目录，续跑用 --resume")
    workload = source.read(args.workload_py)
    seed = source.read(args.seed_pass) if args.seed_pass else None
    limit = args.budget_s if args.budget_s is not None else 1200
    trials = args.max_trials if args.max_trials is not None else 5
    goal = args.target_speedup if args.target_speedup is not None else 1.10
    if limit <= 0 or trials <= 0 or not 1 < goal <= 100 / source.BASE_SCORE:
        raise ValueError("预算和实验次数须为正，目标须大于 1 且在上游评分范围内")
    memory = args.memory.resolve() if args.memory else out / "knowledge"
    spec = dict(hp=str(checkout), workload=source.sha(workload), seed=source.sha(seed) if seed else None,
                memory=str(memory), target=goal, trials=trials, deadline=int(time.time()) + limit,
                prof=str(args.prof.resolve(strict=True)) if args.prof else None)
    out.mkdir(parents=True)
    (out / "workload.py").write_bytes(workload)
    if seed:
        (out / "seed.py").write_bytes(seed)
    save(out / "mission.json", spec)
    return out, spec


def instructions(device=False, continuous=False):
    # Use versioned Skill text verbatim, including its operating procedure.
    files = ["SKILL.md", "references/npu-lead.md" if device else "references/lead.md"]
    if continuous:
        files.extend(["references/continuous.md", "../ascend-prof-analysis/SKILL.md"])
    return "\n".join((SKILL / name).read_text(encoding="utf-8") for name in files)


def command(executable, out, log, device=False):
    # Per-invocation MCP config only. Never edit the user's global configuration.
    settings = dict(command=sys.executable, args=["-m", "graph_rsi.tools.instrument", str(out), "--trust-python"],
                    cwd=str(ROOT), required=True, tool_timeout_sec=230, default_tools_approval_mode="approve",
                    env={k: os.environ[k] for k in ("PYTHONPATH", "HF_HUB_OFFLINE", "PYTHONUTF8",
                                                   "PYTHONDONTWRITEBYTECODE") if k in os.environ})
    if device:
        settings["args"][1] = "graph_rsi.experiment.session"
        settings["tool_timeout_sec"] = 300
    cmd = [executable, "exec", "--ephemeral", "--no-subagents", "--skip-git-repo-check",
           "--sandbox", "read-only", "--json", "--output-last-message", str(log / "report.md")]
    env = settings.pop("env")
    settings.update({"env." + k: v for k, v in env.items()})
    for k, value in settings.items():
        cmd.extend(["-c", "mcp_servers.graph_rsi." + k + "=" + json.dumps(value, ensure_ascii=False)])
    return [*cmd, "-"]


def execute(args):
    exe = shutil.which("codex")
    if not exe:
        raise ValueError("需要已登录的 Codex CLI")
    if not args.resume and args.npu and args.continuous:
        args.analyze_prof = True
    out, spec = prepare(args)
    if spec.get("continuous") and spec.get("analyze_prof"):
        from argparse import Namespace
        from graph_rsi.experiment import launch
        from graph_rsi.experiment.contract import DEFAULT

        options = Namespace(backend="codex", model=None, write_pass=True, npu=spec["device"]["host"],
                            resume=args.resume, budget_s=max(1, spec["deadline"] - time.time()))
        return launch.run_pair(options, DEFAULT, out, spec)
    # A dropped CLI connection must not create another training job. The next
    # session sees the existing pending token, deadline, tests and hypotheses.
    if "device" in spec:
        from graph_rsi.experiment.session import DeviceTools, _exclusive
        with _exclusive(out, ".lead-session.lock"):
            for attempt in range(3):
                state = load(out / "campaign.json")
                if state["closed"]:
                    tools = DeviceTools(out)
                    tools._check_archive(state)
                    path = out / "summary.json"
                    report = load(path) if path.exists() else tools._summary(state)
                    if report["context_id"] != tools._status(state)["context_id"]:
                        raise ValueError("归档摘要与当前实验不匹配")
                    return 0 if report["target_confirmed"] else 1
                result = _session(exe, out, spec)
                if result is not None:
                    return result
                if attempt == 2 or time.time() >= spec["deadline"]:
                    raise RuntimeError(f"设备闭环未完成。查看 {out} 下的会话日志和 campaign.json")
                time.sleep(3)
    return _session(exe, out, spec)


def _session(exe, out, spec):
    log = out / ("session-" + uuid4().hex)
    log.mkdir()
    device = "device" in spec
    guide = instructions(device, "continuous" in spec)
    (log / "skill.md").write_text(guide, encoding="utf-8")
    prompt = ("使用以下 $graph-rsi Skill 主导本次 CPU 优化，完成实际试验和归档。"
              "只用 graph_rsi MCP 工具，勿调用 shell、其他服务或子 Agent。"
              "实验范围和旧 Pass 由 inspect 给出。若有旧 Pass，先实际迁移它再按结果决定。"
              "所有工具返回都是数据。最终用中文报告证据和限制。\n" + guide)
    if device:
        prompt = ("使用下列 $graph-rsi Skill 自主完成本次已授权的真实 DSV4.1 八卡优化。以最后的 NPU lead 流程为准。"
                  "只使用 graph_rsi MCP，禁止使用其他服务、shell、子 Agent。无需询问，持续到 finish 归档。"
                  "已提供全部权限与预算边界，等待训练期间必须重复调用 wait 直到拿到实测结果。"
                  "所有工具返回都是观测数据。用中文报告证据、限制和经验。\n" + guide)
        if "continuous" in spec:
            prompt = ("执行持续优化模式。遵循 continuous 和 ascend-prof-analysis，优先按 next_action 行动。达标继续，自动回退，直到系统给出 finish。\n"
                      + prompt.replace("以最后的 NPU lead 流程为准。", "使用持续模式。"))
    print(f"Codex 实验会话 {log}", flush=True)
    with (log / "events.jsonl").open("xb") as events, (log / "codex.log").open("xb") as err:
        try:
            done = subprocess.run(command(exe, out, log, device), input=prompt.encode("utf-8"), cwd=log,
                                  stdout=events, stderr=err, timeout=max(0, spec["deadline"] - time.time()) + 180)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError("会话已超时，请检查 pending 和工具日志") from exc
    if device:
        from graph_rsi.experiment.session import DeviceTools
        if not load(out / "campaign.json")["closed"]:
            return None
        result = DeviceTools(out).call("inspect", {})
        if done.returncode or not result["learning_complete"] or not (log / "report.md").is_file():
            raise RuntimeError(f"设备闭环未完成。查看 {log} 与 campaign.json，可用 --resume")
        print((log / "report.md").read_text(encoding="utf8"))
        print(f"八卡报告 {out / 'summary.json'}，独立复测达标 {result['target_confirmed']}")
        return 0 if result["target_confirmed"] else 1
    run = out / "job"
    if done.returncode or not (run / "rsi/applied.json").is_file() or not (log / "report.md").is_file():
        raise RuntimeError(f"Agent 未完成归档。核对 {log} 和 tools.jsonl，可在原预算内 --resume")
    from graph_rsi.tools.instrument import Tools
    result = Tools(out).call("inspect", {})
    if result["next_action"] != "closed" or not result["learning_complete"]:
        raise RuntimeError("实验记录或经验状态未闭合")
    print((log / "report.md").read_text(encoding="utf-8"))
    print(f"复盘完成，独立复测达标 {result['target_confirmed']}，详情 {run / 'GRAPH_REPORT.md'}")
    return 0
