"""Role-local verification runner, plus pure evidence readers for the controller.

No task module is imported. Only the Developer invokes run() in its own sandbox.
Plans are JSON so the stand-alone script has no runtime dependencies.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import math
import operator
import os
from pathlib import Path, PurePosixPath
import re
import signal
import subprocess
import sys
import time
from uuid import uuid4


OPS = {"eq": operator.eq, "le": operator.le, "ge": operator.ge}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    tmp = path.with_name("." + uuid4().hex)
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as data:
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def fingerprint(root):
    """Bind every result to the project, scripts, configuration and exact handoff."""
    h = hashlib.sha256()
    for prefix in ("workspace/project", "acceptance", "inbox/request.json"):
        here = root / prefix
        if here.is_file():
            paths = [here]
        else:
            paths = []
            for directory, dirs, names in os.walk(here, onerror=raise_walk_error):
                if Path(directory) == here and prefix == "workspace/project" and ".git" in dirs:
                    dirs.remove(".git")
                paths.extend(Path(directory) / name for name in names)
        for path in sorted(paths, key=lambda p: p.relative_to(root).as_posix()):
            require(not path.is_symlink() and path.is_file(), f"Invalid input: {path}")
            h.update(path.relative_to(root).as_posix().encode() + b"\0" + digest(path).encode())
    return h.hexdigest()


def raise_walk_error(error):
    raise error


def output_dir(root, request):
    return root / "experiments" / f"round-{request['round']:03d}" / f"attempt-{request['attempt']:03d}"


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_plan(root, active):
    plan = read(root / "acceptance/plan.json")
    require(isinstance(plan, dict) and plan.get("version") == 1 and isinstance(plan.get("checks"), list),
            "Expected a version 1 plan with checks")
    checks, covered = {}, set()
    for check in plan["checks"]:
        require(isinstance(check, dict) and not set(check) - {
            "id", "script", "args", "type", "depends_on", "timeout", "exclusive", "assertions"
        }, "Invalid check fields")
        key = check.get("id")
        require(type(key) is str and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", key)
                and key.casefold() not in {k.casefold() for k in checks}, "Duplicate or invalid check ID")
        script = check.get("script")
        require(type(script) is str and not any(c in script for c in "\\:\0")
                and not PurePosixPath(script).is_absolute() and ".." not in PurePosixPath(script).parts
                and script.endswith(".py") and (root / "acceptance/scripts" / script).is_file()
                and (root / "acceptance/scripts" / script).stat().st_size > 0,
                f"Expected a relative Python script under acceptance/scripts for {key}")
        for field in ("args", "depends_on"):
            values = check.get(field, [])
            require(type(values) is list and all(type(a) is str and "\0" not in a for a in values),
                    f"Invalid {field} for {key}")
        timeout = check.get("timeout", 600)
        require(type(timeout) is int and 1 <= timeout <= 86400
                and type(check.get("exclusive", False)) is bool and check.get("type", "python") in ("python", "pytest"),
                f"Invalid execution options for {key}")
        assertions = check.get("assertions")
        require(type(assertions) is list and assertions, f"No assertions for {key}")
        for rule in assertions:
            require(isinstance(rule, dict) and type(rule.get("requirement")) is str, "Invalid assertion")
            req = rule["requirement"]
            require(req in active, f"Unknown requirement {req}")
            covered.add(req)
            if "line" in rule:
                require(set(rule) == {"requirement", "line"} and type(rule["line"]) is str
                        and rule["line"].strip() and len(rule["line"].splitlines()) == 1, "Expected an exact line")
            else:
                require(set(rule) == {"requirement", "metric", "op", "value"}
                        and type(rule["metric"]) is str and rule["metric"].strip()
                        and type(rule["op"]) is str and rule["op"] in OPS and number(rule["value"]),
                        "Expected a metric, comparison and finite threshold")
        checks[key] = check
    require(checks and covered == set(active), f"Uncovered requirements: {sorted(set(active)-covered)}")
    pending, done = set(checks), set()
    while pending:
        ready = {k for k in pending if set(checks[k].get("depends_on", [])) <= done}
        require(ready, "Unknown dependency or cycle in plan")
        done.update(ready)
        pending.difference_update(ready)
    return checks


def assertions(check, log):
    """Replay a check from its actual output, never from the submitted pass flag."""
    expected = {a["line"] for a in check["assertions"] if "line" in a}
    matched, metrics = set(), {}
    with log.open(encoding="utf-8", errors="replace") as data:
        for raw in data:
            line = raw.rstrip("\r\n")
            if line in expected:
                matched.add(line)
            if line.startswith("RSI_METRICS "):
                row = json.loads(line[len("RSI_METRICS "):])
                require(isinstance(row, dict) and not set(metrics).intersection(row)
                        and all(number(v) for v in row.values()), "Invalid or duplicate metric")
                metrics.update(row)
    results = []
    for rule in check["assertions"]:
        if "line" in rule:
            ok = rule["line"] in matched
            detail = rule["line"]
        else:
            name = rule["metric"]
            value = metrics.get(name)
            ok = value is not None and OPS[rule["op"]](value, rule["value"])
            detail = f"{name}={value} {rule['op']} {rule['value']}"
        results.append(dict(id=rule["requirement"], passed=ok, detail=detail))
    return results


def command(check, root):
    script = root / "acceptance/scripts" / check["script"]
    mode = ["-m", "pytest", "-s", "-p", "no:cacheprovider"] if check.get("type") == "pytest" else []
    return [sys.executable, "-B", "-X", "utf8", *mode, str(script), *check.get("args", [])]


def execute(root, out, check):
    cmd = command(check, root)
    key = check["id"]
    log = out / (key + ".log")
    start, started_at = time.perf_counter(), time.time()
    timed_out = False
    with log.open("wb") as stream:
        with subprocess.Popen(cmd, cwd=root / "workspace/project", stdin=subprocess.DEVNULL,
                              stdout=stream, stderr=subprocess.STDOUT, start_new_session=os.name == "posix",
                              env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", RSI_OUTPUT=str(out),
                                       RSI_CHECK_ID=key)) as proc:
            try:
                proc.wait(timeout=check.get("timeout", 600))
            except BaseException as exc:
                if os.name == "posix":
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    proc.kill()
                proc.wait()
                if not isinstance(exc, subprocess.TimeoutExpired):
                    raise
                timed_out = True
    tests = assertions(check, log)
    return dict(exit_code=proc.returncode, timeout=timed_out, command=cmd, started_at=started_at,
                seconds=round(time.perf_counter() - start, 6), sha256=digest(log), assertions=tests,
                passed=not timed_out and proc.returncode == 0 and all(a["passed"] for a in tests))

def verify_record(check, row, out):
    log = out / (check["id"] + ".log")
    require(row.get("passed") is True and number(row.get("seconds")) and row["seconds"] >= 0
            and type(row.get("exit_code")) is int and row["exit_code"] == 0
            and row.get("timeout") is False and log.is_file() and log.stat().st_size
            and row.get("sha256") == digest(log), f"Missing or failed evidence: {check['id']}")
    actual = assertions(check, log)
    require(actual == row.get("assertions") and all(a["passed"] for a in actual),
            f"Unverified assertions: {check['id']}")
    return actual


def run(root, jobs=1, only=(), resume=False):
    root = root.resolve()
    request = read(root / "inbox/request.json")
    rows, reused = {}, set()
    start, started_at = time.perf_counter(), time.time()
    status = "error"
    try:
        code = _run(root, request, jobs, only, resume, rows, reused)
        status = "failed" if code else "passed"
        return code
    finally:
        # Keep all invocations, including --only and retries overwritten in results.json.
        # This private file sits outside the evidence directory sent to the Leader.
        checks = {}
        for key, row in rows.items():
            result = ("cached" if key in reused else "skipped" if "skipped" in row else
                      "timeout" if row["timeout"] else "passed" if row["passed"] else "failed")
            if result in ("cached", "skipped"):
                checks[key] = dict(status=result, seconds=0)
            else:
                checks[key] = dict(status=result, seconds=row["seconds"], started_at=row["started_at"])
        record = dict(round=request["round"], attempt=request["attempt"], started_at=started_at,
                      seconds=round(time.perf_counter() - start, 6), status=status, checks=checks)
        try:
            with (root / "experiments/metrics.jsonl").open("a", encoding="utf-8") as stream:
                print(json.dumps(record), file=stream)
        except OSError as exc:
            print(f"RSI: cannot record verification timing: {exc}", file=sys.stderr)


def _run(root, request, jobs, only, resume, rows, reused):
    active = {r["id"] for r in request["requirements"]} | set(request["regression_requirements"])
    checks = validate_plan(root, active)
    out = output_dir(root, request)
    out.mkdir(exist_ok=True, parents=True)
    target = out / "results.json"
    revision = fingerprint(root)
    selected = set(only or checks)
    require(selected <= checks.keys() and 1 <= jobs <= 16, "Unknown check or invalid job count")
    while True:
        deps = {dep for k in selected for dep in checks[k].get("depends_on", [])}
        if deps <= selected:
            break
        selected.update(deps)
    previous = read(target) if resume and target.exists() else {}
    reusable = previous.get("checks", {}) if previous.get("revision") == revision else {}
    pending = selected.copy()

    def persist(final=False):
        write(target, dict(revision=revision, checks=rows, complete=final and rows.keys() == checks.keys()))

    persist()
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        while pending:
            batch = []
            for key, spec in checks.items():
                deps = set(spec.get("depends_on", []))
                if key not in pending or not deps <= rows.keys():
                    continue
                if any(not rows[k]["passed"] for k in deps):
                    rows[key] = dict(passed=False, skipped="failed dependency")
                    pending.remove(key)
                    continue
                if key in reusable and deps <= reused:
                    try:
                        verify_record(spec, reusable[key], out)
                    except (ValueError, OSError):
                        pass
                    else:
                        rows[key] = reusable[key]
                        reused.add(key)
                        pending.remove(key)
                        continue
                if spec.get("exclusive") and batch:
                    break
                batch.append(key)
                if spec.get("exclusive") or len(batch) == jobs:
                    break
            futures = {pool.submit(execute, root, out, checks[k]): k for k in batch}
            for future in as_completed(futures):
                key = futures[future]
                rows[key] = future.result()
                pending.remove(key)
                persist()
    require(fingerprint(root) == revision, "Project or plan changed during verification")
    persist(final=True)
    for key, row in rows.items():
        print(key, "cached" if key in reused else "passed" if row["passed"] else "FAILED",
              0 if key in reused else row.get("seconds", "-"), row.get("skipped", ""), key + ".log")
        if not row["passed"]:
            print("exit", row.get("exit_code"), "timeout", row.get("timeout"),
                  [v["detail"] for v in row.get("assertions", []) if not v["passed"]])
    return 0 if all(row["passed"] for row in rows.values()) else 1


def collect(root, request, active):
    """Controller side: read and re-check records, never execute a plan."""
    checks = validate_plan(root, active)
    out = output_dir(root, request)
    results = read(out / "results.json")
    require(results.get("revision") == fingerprint(root) and results.get("complete") is True
            and results["checks"].keys() == checks.keys(), "Partial or stale verification")
    grouped = {}
    for key, spec in checks.items():
        tests = verify_record(spec, results["checks"][key], out)
        for test in tests:
            grouped.setdefault(test["id"], []).append((key, test["detail"]))
    return [dict(id=req, passed=True, script="acceptance/scripts/" + checks[entries[0][0]]["script"],
                 evidence=(out / (entries[0][0] + ".log")).relative_to(root).as_posix(),
                 detail=" | ".join(k + ".log " + detail for k, detail in entries))
            for req, entries in sorted(grouped.items())]


def report(folder, request, answer):
    evidence = output_dir(folder, request).name
    results = read(folder / "evidence" / evidence / "results.json")
    lines = ["# 验收记录", ""]
    if answer.get("report"):
        lines.extend([answer["report"], ""])
    lines.extend(["版本 " + results["revision"], "",
                  "| 检查 | 耗时（秒） | 日志 |", "| --- | ---: | --- |"])
    for key, row in results["checks"].items():
        lines.append(f"| {key} | {row['seconds']} | [原始输出]({evidence}/{key}.log) |")
    lines.extend(["", "## 逐项结果", ""])
    for check in answer["checks"]:
        lines.append("- " + check["id"] + "　" + check["detail"])
    (folder / "evidence/self-test.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        return run(Path.cwd(), args.jobs, args.only, args.resume)
    except (ValueError, KeyError, OSError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
