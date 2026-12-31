"""Small, content-free timing records. Never log prompts or command output here."""
import json
from pathlib import Path
import re
import shutil
import sys
import time
from uuid import uuid4


def usage(path):
    with path.open(encoding="utf-8", errors="replace") as stream:
        return parse(stream)


def parse(stream):
    counts = dict(commands=0, edits=0, tools=0)
    tokens = {}
    for line in stream:
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "item.completed":
            field = {"command_execution": "commands", "file_change": "edits",
                     "tool_call": "tools"}.get(event.get("item", {}).get("type"))
            if field:
                counts[field] += 1
        if event.get("type") == "turn.completed":
            tokens = {k: v for k, v in (event.get("usage") or {}).items()
                      if k.endswith("_tokens") and type(v) is int}
    return dict(counts, session_cumulative_tokens=tokens)


def log(folder, event):
    with (Path(folder) / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(event, ensure_ascii=False) + "\n")


def events(path, offset=0):
    """Read only complete events. An active writer may have a partial last line."""
    if path.is_file():
        with path.open("rb") as stream:
            stream.seek(offset)
            for line in stream:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if isinstance(event, dict):
                    yield event


def valid_seconds(value):
    return type(value) in (int, float) and 0 <= value < float("inf")


def verification_runs(path, offset, record):
    # The Developer owns this file. Never copy command lines, output or arbitrary fields.
    if (not path.is_file() or path.is_symlink() or path.parent.is_symlink()
            or path.stat().st_nlink != 1):
        return
    for row in events(path, offset):
        if (row.get("round") != record["round"] or row.get("attempt") != record["attempt"]
                or row.get("status") not in ("passed", "failed", "error")
                or not valid_seconds(row.get("seconds")) or not valid_seconds(row.get("started_at"))
                or not isinstance(row.get("checks"), dict)):
            continue
        checks = {}
        for key, item in row["checks"].items():
            if (re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", key) and isinstance(item, dict)
                    and item.get("status") in ("passed", "failed", "timeout", "cached", "skipped")
                    and valid_seconds(item.get("seconds"))):
                checks[key] = dict(status=item["status"], seconds=item["seconds"])
                if valid_seconds(item.get("started_at")):
                    checks[key]["started_at"] = item["started_at"]
        yield dict(started_at=row["started_at"], seconds=row["seconds"], status=row["status"], checks=checks)


class Stage:
    """One controller step, including input preparation, an optional role call and handoff."""

    def __init__(self, out, stage, round_number=0, attempt=0):
        self.out = out
        self.start = time.perf_counter()
        self.record = dict(stage=stage, round=round_number, attempt=attempt, started_at=time.time(),
                           role="controller", seconds=0, status="ok")

    def invoke(self, ask, root, request, schema, state):
        row = self.record
        row.update(role=root.name, returned=False)
        if "mode" in request:
            row["mode"] = request["mode"]
        plans = root / "experiments/metrics.jsonl"
        offset = 0
        if row["stage"] == "develop" and plans.is_file():
            offset = plans.stat().st_size
        started = time.perf_counter()
        row["prepare_seconds"] = round(started - self.start, 6)
        try:
            answer = ask(row["stage"], root, request, schema)
            row["returned"] = True
            return answer
        finally:
            elapsed = round(time.perf_counter() - started, 6)
            row["seconds"] = elapsed
            state["spent"] += elapsed
            if state["dispatch"] == "repair":
                state["attempt_seconds"] = state.get("attempt_seconds", 0) + elapsed
            if getattr(ask, "last_usage", None):
                row.update(ask.last_usage)
            if getattr(ask, "log_ids", None):
                row["logs"] = ask.log_ids
            if row["stage"] == "develop":
                try:
                    row["verification"] = list(verification_runs(plans, offset, row))
                except OSError as exc:
                    print(f"RSI: cannot read verification timing: {exc}", file=sys.stderr)

    def finish(self):
        row = self.record
        row["stage_seconds"] = round(time.perf_counter() - self.start, 6)
        if "prepare_seconds" in row:
            other = row["stage_seconds"] - row["prepare_seconds"] - row["seconds"]
            row["handoff_seconds"] = max(0, round(other, 6))
        try:
            log(self.out / "controller", row)
            if row["stage"] == "export" and row["status"] == "ok":
                # Include the completed export itself, also after an offline retry.
                target = self.out / "final/metrics.jsonl"
                tmp = self.out / "controller" / (".metrics-" + uuid4().hex)
                shutil.copyfile(self.out / "controller/metrics.jsonl", tmp)
                tmp.replace(target)
        except OSError as exc:
            print(f"RSI: cannot save stage timing: {exc}", file=sys.stderr)


def summary(path):
    """Summarize role calls without summing cumulative session token counters."""
    roles = {}
    for event in events(path):
        role = event.get("role")
        if not role or role == "controller":
            continue
        row = roles.setdefault(role, dict(calls=0, seconds=0, commands=0, edits=0, tools=0))
        row["calls"] += 1
        for key in ("seconds", "commands", "edits", "tools"):
            row[key] += event.get(key, 0)
        if event.get("session_cumulative_tokens"):
            row["latest_session_tokens"] = event["session_cumulative_tokens"]
    return roles


def timing(path):
    """Use non-overlapping stage intervals. Nested verifications are diagnostic only."""
    rounds, roles = {}, {}
    setup = export = 0
    initialized = partial = False
    for row in events(path):
        stage = row.get("stage")
        elapsed = row.get("stage_seconds", row.get("seconds"))
        if not stage or not valid_seconds(elapsed):
            continue
        if stage == "setup":
            initialized = True
            setup += elapsed
            continue
        if stage == "export":
            export += elapsed
            continue
        n, a = row.get("round"), row.get("attempt", 1)
        if type(n) is not int or type(a) is not int:
            continue
        partial |= "stage_seconds" not in row
        role = row.get("role")
        if role and role != "controller":
            roles[role] = roles.get(role, 0) + row["seconds"]
        attempts = rounds.setdefault(n, {})
        steps = attempts.setdefault(a, [])
        detail = {k: row[k] for k in ("stage", "mode", "status", "role", "started_at", "reused_reply",
                                      "prepare_seconds", "handoff_seconds", "verification", "logs") if k in row}
        steps.append(dict(detail, seconds=elapsed, call_seconds=row.get("seconds", 0)))

    def total(items):
        return round(sum(item["seconds"] for item in items), 6)

    rows = []
    for n, attempts in rounds.items():
        items = [dict(attempt=a, seconds=total(stages), stages=stages) for a, stages in attempts.items()]
        rows.append(dict(round=n, seconds=total(items), attempts=items))
    active = round(setup + total(rows) + export, 6)
    return dict(active_seconds=active, setup_seconds=round(setup, 6), export_seconds=round(export, 6),
                controller_seconds=round(active - sum(roles.values()), 6), partial=partial or not initialized,
                roles={k: round(v, 6) for k, v in roles.items()}, rounds=rows)


def duration(value):
    if 0 < value < 0.001:
        return "<0.001s"
    if value < 60:
        return f"{value:.3f}s"
    minutes, secs = divmod(round(value, 3), 60)
    hours, minutes = divmod(int(minutes), 60)
    return (f"{hours}h " if hours else "") + f"{minutes}m {secs:06.3f}s"


def render(data):
    labels = dict(analyze="需求分析", design="方案设计", design_review="方案审查", plan="方案裁决",
                  develop="开发", triage="阻塞裁决", review="审查", decide="验收裁决")
    lines = ["RSI 计时（阶段含准备和交接，累计执行不含暂停）"]
    if data["partial"]:
        lines.append("  旧记录或部分阶段缺少计时，合计不完整。")
    for row in data["rounds"]:
        lines.append(f"  第 {row['round']} 轮  {duration(row['seconds'])}")
        for attempt in row["attempts"]:
            steps = []
            for item in attempt["stages"]:
                name = labels.get(item["stage"], item["stage"])
                if item.get("mode"):
                    name += "/" + item["mode"]
                if item.get("reused_reply"):
                    name += "/复用答复"
                if item.get("status", "ok") not in ("ok", "passed"):
                    name += "/" + item["status"]
                steps.append(f"{name} {duration(item['seconds'])}")
            lines.append(f"    尝试 {attempt['attempt']}  {duration(attempt['seconds'])}  | " + " · ".join(steps))
            runs = [run for step in attempt["stages"] for run in step.get("verification", [])]
            for i, run in enumerate(runs, 1):
                checks = [f"{key} {duration(v['seconds'])}" + ("" if v["status"] == "passed" else f" ({v['status']})")
                          for key, v in run["checks"].items()]
                lines.append(f"      验收 #{i} {run['status']}  {duration(run['seconds'])}  | " + " · ".join(checks))
    if data["roles"]:
        lines.append("  角色调用  " + " · ".join(f"{r.title()} {duration(v)}" for r, v in data["roles"].items()))
    lines.append(f"  控制器 {duration(data['controller_seconds'])}（含初始化 {duration(data['setup_seconds'])}"
                 f"、导出 {duration(data['export_seconds'])}）")
    lines.append(f"  累计执行 {duration(data['active_seconds'])}（验收已计入开发）")
    return "\n".join(lines)
