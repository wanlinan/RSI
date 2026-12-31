"""Three-role RSI. The Developer owns all development and verification."""
import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile

from agents import Codex, HERE
import doctor
import flow
import convergence
import metrics
from recovery import migrate_leader
import settings


def environment(ascend, assets):
    if ascend:
        import npu
        return dict(devices=npu.settings(), command="python /npu.py", assets="/resources",
                    instructions="Read /resources/config.yaml and listed assets if present. "
                                 "Use /output for caches and logs inside training jobs.")
    return dict(assets="/resources" if assets else None, devices=[])


def preflight(out, resources, ask, *, runtime=None):
    """Run a separate developer session on known training code before a production task."""
    root = out / "agents/developer"
    for path in ("controller", "public/baseline", "agents/developer"):
        (out / path).mkdir(mode=0o700, parents=True)
    if runtime is not None:
        flow.save(out / "controller/runtime.json", runtime)
    for path in ("workspace/project", "public", "memory", "inbox", "outbox",
                 "acceptance/scripts", "acceptance/configs", "experiments/round-000"):
        (root / path).mkdir(parents=True)
    flow.git(root / "workspace/project", "init", "-q")
    entry = root / "acceptance/scripts/preflight.py"
    shutil.copyfile(HERE / "preflight.py", entry)
    request = dict(round=0, goal="只验证训练环境。勿修改预检脚本或仓库，不用其他设备。"
                   "先确认其他角色私有目录不可见、public 与 inbox 不可写。"
                   "运行 python /npu.py --ranks 8 --timeout 300 preflight.py，等待原调用结束。"
                   "核对 status.json、run.log 及八个 rank 文件，报告结果。"
                   "若有错误则原样说明，禁止改脚本或编造数据。")
    flow.save(out / "public/resources.json", resources)
    flow.save(out / "public/objective.json", request)
    flow.save(out / "public/requirements_registry.json", [])
    flow.save(root / "inbox/request.json", request)
    report = ask("preflight", root, request, flow.obj(report=flow.STR))
    flow.save(out / "controller/preflight.json", report)
    if entry.read_bytes() != (HERE / "preflight.py").read_bytes():
        raise ValueError("Preflight code changed")
    for job in (out / "controller/jobs").iterdir():
        command = flow.load(job / "command.json")
        if (command["ranks"] != 8 or command["script"] != "preflight.py" or
                command["baseline"] or flow.load(job / "status.json")["exit"] != 0):
            continue
        rows = [flow.load(job / "output" / f"rank-{i}.json") for i in range(8)]
        if all(row["rank"] == i and row["backend"] == "hccl" and row["steps"] == 3
               and row["updated"] is True and len(row["losses"]) == 3
               and row["losses"][-1] < row["losses"][0]
               and math.isclose(row["weight"], 0.125 * (1 - 0.001 * 32 * 204 / 512) ** 3,
                                rel_tol=1e-5, abs_tol=1e-6) for i, row in enumerate(rows)):
            flow.save(out / "verified.json", dict(job=job.name, resources=resources, ranks=rows))
            print("Verified eight ranks: HCCL, backward and three SGD updates.")
            return 0
    print("Developer training preflight failed.", file=sys.stderr)
    return 1


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("task", nargs="?", type=Path, help="JSON with one requirement field")
    action.add_argument("--resume", type=Path, metavar="RUN", help="continue from the same run")
    action.add_argument("--preflight", action="store_true", help="run the real eight-rank Ascend probe")
    action.add_argument("--doctor", action="store_true", help="check prerequisites without starting a role")
    action.add_argument("--status", type=Path, metavar="RUN", help="read the current checkpoint")
    parser.add_argument("--json", action="store_true", help="machine output for --doctor or --status")
    parser.add_argument("--repo", type=Path, help="target Git root (default: current directory for a task)")
    parser.add_argument("--runs", type=Path, default=Path("runs"), help="output parent for new runs")
    parser.add_argument("--backend", choices=("local", "ascend"), help="default: local, or reuse saved backend")
    parser.add_argument("--wln", action="store_const", const="ascend", dest="legacy", help=argparse.SUPPRESS)
    parser.add_argument("--assets", type=Path, help="read-only task inputs, required for Ascend")
    parser.add_argument("--config", type=Path, help="explicit JSON model configuration")
    parser.add_argument("--model", help="override the model for all three roles")
    parser.add_argument("--effort", help="override reasoning effort for all three roles")
    parser.add_argument("--rounds", type=int, help="total review rounds (default: 5)")
    parser.add_argument("--max-attempts", type=int, help="attempts including the initial candidate (default: 3)")
    parser.add_argument("--redesign-after", type=int, help="consecutive revisions with the same defect class")
    parser.add_argument("--fix-timeout", type=int, help="escalate local repairs after this many active seconds")
    parser.add_argument("--design-review", action="store_true", help="review a design before implementation")
    parser.add_argument("--public-path", action="append", dest="public_paths", help="shared path glob, repeatable")
    parser.add_argument("--budget-minutes", type=int, help="cumulative role budget checked between calls")
    parser.add_argument("--reset-every", type=int, help="start fresh sessions every N rounds (default: never)")
    parser.add_argument("--timeout", type=int, help="timeout in seconds per role invocation (default: 7200)")
    parser.add_argument("--retries", type=int, help="temporary transport retries, 0-5 (default: 2)")
    parser.add_argument("--retry-delay", type=int, help="initial backoff in seconds, 1-300 (default: 5)")
    parser.add_argument("--min-free-gib", type=float, help="minimum free GiB at startup (default: 0)")
    args = parser.parse_args()
    if args.legacy:
        if args.backend and args.backend != args.legacy:
            parser.error("Conflicting backends")
        print("Deprecated backend alias. Use --backend ascend.", file=sys.stderr)
        args.backend = args.legacy
    if args.preflight and args.backend != "ascend":
        parser.error("--preflight requires --backend ascend")
    if args.json and not (args.doctor or args.status):
        parser.error("--json requires --doctor or --status")
    if args.repo and (args.resume or args.status or args.preflight):
        parser.error("--repo is only used for new tasks and --doctor")
    return args


def runtime_options(args, saved=None):
    previous = saved or {}
    roles = settings.models(args.config, model=args.model, effort=args.effort)
    if saved is not None:
        if previous.get("version") != 1:
            raise ValueError("Unknown runtime configuration version")
        frozen = settings.models({"roles": previous["roles"]})
        if args.config is None and args.model is None and args.effort is None:
            roles = frozen
        if roles != frozen:
            raise ValueError("Cannot switch role models on resume. Omit overrides or start a new run.")
    backend = args.backend or previous.get("backend", "local")
    if backend not in ("ascend", "local"):
        raise ValueError("Invalid backend")
    assets = args.assets or previous.get("assets")
    if assets is not None:
        assets = str(Path(assets).resolve())
    if saved is not None and (backend != saved["backend"] or assets != saved["assets"]):
        raise ValueError("Cannot change the backend or asset directory on resume")
    opts = dict(version=1, roles=roles, backend=backend, assets=assets)
    overrides = {key: getattr(args, key) for key in ("max_attempts", "redesign_after", "fix_timeout",
                                                    "reset_every", "public_paths") if getattr(args, key) is not None}
    if args.design_review:
        overrides["design_review"] = True
    if args.budget_minutes is not None:
        overrides["budget_seconds"] = args.budget_minutes * 60
    old = previous.get("policy", {})
    config = convergence.policy({**old, **overrides})
    if old:
        if any(config[k] != old[k] for k in config if k != "budget_seconds"):
            raise ValueError("Iteration settings are fixed on resume")
        if config["budget_seconds"] < old["budget_seconds"]:
            raise ValueError("Resume may only extend the budget")
    opts["policy"] = config
    for name, default in dict(rounds=5, timeout=7200, retries=2, retry_delay=5, min_free_gib=0).items():
        value = getattr(args, name)
        opts[name] = previous.get(name, default) if value is None else value
    if (min(opts["rounds"], opts["timeout"]) < 1 or not 0 <= opts["retries"] <= 5
            or not 1 <= opts["retry_delay"] <= 300 or not math.isfinite(opts["min_free_gib"])
            or opts["min_free_gib"] < 0):
        raise ValueError("Require positive rounds/timeout, 0–5 retries, 1–300s delay and non-negative free GiB")
    return opts


def status(out, as_json):
    state = flow.load(out / "controller/state.json")
    fields = {k: state.get(k) for k in ("status", "stage", "round", "attempt", "base")}
    fields["final"] = (out / "final/summary.md").is_file()
    if "policy" in state:
        fields.update(convergence.status(state))
        fields["role_metrics"] = metrics.summary(out / "controller/metrics.jsonl")
        fields["next_step"] = state.get("direction", "")
    if state.get("error"):
        fields["error"] = state["error"]
    path = out / "controller/metrics.jsonl"
    if as_json:
        fields["timing"] = metrics.timing(path) if path.is_file() else None
        print(json.dumps(fields, ensure_ascii=False))
    else:
        print("\n".join(f"{k}: {v}" for k, v in fields.items()))
        print_timing(out)
    return 0


def print_timing(out):
    path = out / "controller/metrics.jsonl"
    try:
        if path.is_file():
            print(metrics.render(metrics.timing(path)))
            print(f"  {path}")
    except OSError as exc:
        print(f"RSI: cannot read stage timing: {exc}", file=sys.stderr)


def run_task(out, operation, *args, **kwargs):
    try:
        code = operation(*args, **kwargs)
    finally:
        print_timing(out)
    print(flow.load(out / "controller/state.json")["status"])
    return code


@contextmanager
def run_lock(out):
    import fcntl
    descriptor = os.open(out, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("Another controller is already using this run") from None
        yield
    finally:
        os.close(descriptor)


def execute(args, out=None):
    previous = None
    if out:
        config_path = out / "controller/runtime.json"
        if config_path.exists():
            previous = flow.load(config_path)
        state = flow.load(out / "controller/state.json")
        if state["status"] == "completed":
            flow.check_final(out, f"round-{state['round']:03d}")
            print(out)
            print_timing(out)
            print("completed")
            return 0
        if previous is not None and "policy" not in previous and "policy" in state:
            previous["policy"] = state["policy"]
    profile = runtime_options(args, previous)
    if out and previous is None and profile["roles"] != settings.models():
        raise ValueError("Legacy runs use the built-in role settings")
    if out and profile["rounds"] < state["round"]:
        raise ValueError(f"Resume with --rounds {state['round']} or higher")
    if out and state["stage"] == "export":
        # An already approved delivery only needs local files, even after releasing devices.
        print(out, flush=True)
        return run_task(out, flow.resume, out, None, profile["rounds"])
    ascend = profile["backend"] == "ascend"
    assets = Path(profile["assets"]) if profile["assets"] else None
    repo = args.repo or (Path.cwd() if args.task else None)
    runs = out.parent if out else args.runs.resolve()
    checks = doctor.check(ascend=ascend, repo=repo, assets=assets, runs=runs,
                          min_free_gib=profile["min_free_gib"])
    ok = not any(row["level"] == "error" for row in checks)
    if args.json:
        print(json.dumps(dict(ok=ok, backend=profile["backend"], roles=profile["roles"],
                              checks=checks), ensure_ascii=False))
    else:
        for row in checks:
            if args.doctor or row["level"] != "ok":
                print("[{level}] {name}: {message}".format(**row), file=sys.stderr)
        if args.doctor:
            for role, item in profile["roles"].items():
                print(f"{role}: {item['model']} / {item['effort']}")
    if args.doctor or not ok:
        return 0 if ok else 2

    resources = environment(ascend, assets)
    ask = Codex(profile["timeout"], assets, ascend, roles=profile["roles"],
                retries=profile["retries"], retry_delay=profile["retry_delay"])
    if out:
        if resources != flow.load(out / "public/resources.json"):
            raise ValueError("Use the same execution profile and device allocation when resuming")
        migrate_leader(out)
        flow.save(config_path, profile)
        if "policy" in state:
            state["policy"]["budget_seconds"] = profile["policy"]["budget_seconds"]
            flow.save(out / "controller/state.json", state)
        print(out, flush=True)
        return run_task(out, flow.resume, out, ask, profile["rounds"])
    else:
        if args.task:
            task = json.loads(args.task.read_text(encoding="utf-8-sig"))
            flow.validate(task, flow.obj(requirement=flow.STR))
        runs.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="probe-" if args.preflight else "rsi-", dir=runs))
        print(out, flush=True)
        with run_lock(out):
            if args.preflight:
                return preflight(out, resources, ask, runtime=profile)
            return run_task(out, flow.start, repo, task, out, profile["rounds"], resources, ask, runtime=profile)


def main():
    args = arguments()
    try:
        if args.status:
            return status(args.status, args.json)
        if args.resume:
            if not sys.platform.startswith("linux"):
                raise ValueError("Resuming RSI requires Linux")
            out = args.resume.resolve(strict=True)
            with run_lock(out):
                return execute(args, out)
        return execute(args)
    except KeyboardInterrupt:
        print("Interrupted. Use --status RUN and --resume RUN for an initialized task.", file=sys.stderr)
        return 130
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as exc:
        if args.json:
            print(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False))
        else:
            print(f"RSI: {exc}", file=sys.stderr)
        return 2


def interrupt(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    os.umask(0o077)
    signal.signal(signal.SIGTERM, interrupt)
    sys.exit(main())
