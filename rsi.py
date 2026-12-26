"""Three-role RSI. The Developer owns all development and verification."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile

from agents import Codex, HERE
import flow
import npu


def environment(args):
    if args.wln:
        if not args.assets or not args.assets.is_dir():
            raise ValueError("Specify a dedicated read-only --assets directory for wln")
        return dict(devices=npu.settings(), command="python /npu.py", assets="/resources",
                    instructions="Read /resources/config.yaml and listed assets if present. "
                                 "Use /output for caches and logs inside training jobs.")
    return dict(assets="/resources" if args.assets else None, devices=[])


def preflight(out, resources, ask):
    """Run a separate developer session on known training code before a production task."""
    root = out / "agents/developer"
    for path in ("controller", "public/baseline", "agents/developer"):
        (out / path).mkdir(mode=0o700, parents=True)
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", type=Path)
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--wln", action="store_true", help="Enable the Developer wln command")
    parser.add_argument("--preflight", action="store_true", help="Run only the eight-rank Developer probe")
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    args = parser.parse_args()
    if min(args.rounds, args.timeout) < 1 or sum(map(bool, (args.task, args.resume, args.preflight))) != 1:
        parser.error("Specify task.json, --resume DIR or --preflight, and positive limits")
    if args.preflight and not args.wln:
        parser.error("Preflight requires --wln")
    if args.assets:
        args.assets = args.assets.resolve(strict=True)
    resources = environment(args)
    ask = Codex(args.timeout, args.assets, args.wln)
    if args.resume:
        out = args.resume.resolve(strict=True)
        if resources != flow.load(out / "public/resources.json"):
            parser.error("Use the same execution profile and allocation when resuming")
    else:
        runs = args.runs.resolve()
        runs.mkdir(parents=True, exist_ok=True)
        out = Path(tempfile.mkdtemp(prefix="probe-" if args.preflight else "rsi-", dir=runs))
    if args.assets and (out.is_relative_to(args.assets) or args.assets.is_relative_to(out)):
        parser.error("Run directories and assets must be disjoint")
    print(out, flush=True)
    lock = os.open(out, os.O_RDONLY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.preflight:
            return preflight(out, resources, ask)
        if args.resume:
            code = flow.resume(out, ask, args.rounds)
        else:
            task = json.loads(args.task.read_text(encoding="utf-8-sig"))
            code = flow.start(args.repo, task, out, args.rounds, resources, ask)
        print(flow.load(out / "controller/state.json")["status"], flush=True)
        return code
    finally:
        os.close(lock)


if __name__ == "__main__":
    os.umask(0o077)
    sys.exit(main())
