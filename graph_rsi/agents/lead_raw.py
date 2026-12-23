"""Bounded, read-only queries on one rank of a recorded local Ascend capture."""
from __future__ import annotations

import csv
import heapq
import json
from pathlib import Path
import re
import stat

from graph_rsi.backends.npu import transport
from graph_rsi.experiment.records import load
from graph_rsi.tools.instrument import tool
from graph_rsi.tools.profiler import profile, query as dsl


def _plain(path):
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Expected an unlinked path")
    return path


def _captures(out, trial_id):
    """Map trusted receipts to the same job layout used by npu.remote."""
    if not (out / "mission.json").is_file():
        return {}
    spec = load(_plain(out / "mission.json"))
    device = spec.get("device", {})
    if device.get("executor") != "local":
        return {}
    state = load(_plain(out / "campaign.json"))
    if state.get("pending"):
        return {}
    events = state["events"]

    def check(event):
        key = event["id"]
        if not re.fullmatch(r"t[0-9]+-[a-f0-9]{8}", key) or load(_plain(out / (key + ".json"))) != event:
            raise ValueError("Changed profile receipt")
        return event

    def digest(value):
        if not re.fullmatch("[a-f0-9]{64}", value):
            raise ValueError("Invalid profile digest")
        return value

    trial = None
    if trial_id is not None:
        trial = next((e for e in events if e["id"] == trial_id), None)
        if trial and check(trial)["stage"] == "verify":
            trial = next((e for e in events[:events.index(trial)] if e["stage"] == "preflight"
                          and e["sha256"] == trial["sha256"]), None)
        if not trial or check(trial)["stage"] != "preflight" or trial.get("restore"):
            raise ValueError("Expected a bound trial")
        events = events[:events.index(trial)]
    parent = next((e for e in reversed(events) if e["stage"] in ("profile", "profile-pass")
                   and e["decision"] == "ok"), None)
    if not parent:
        return {}
    winner = check(parent)["sha256"]
    if (parent["stage"] == "profile") != (winner == "") or (trial and trial["parent"] != winner):
        raise ValueError("Mismatched profile parent")
    job = Path(transport._validate(device)) / "job"
    root = job / "profiles" / digest(winner) / "profile-pass" if winner else job / "profile"
    captures = {"parent": (parent["id"], root)}
    sample = trial["metrics"].get("candidate_profile", {}) if trial else {}
    if sample.get("available") is True:
        if (not spec.get("profile_candidates") or sample["sha256"] != trial["sha256"]
                or sample["parent_sha256"] != winner
                or sample["profile_memory"] is not bool(spec.get("profile_memory"))):
            raise ValueError("Mismatched candidate profile")
        path = job / "candidate-profiles" / digest(trial["sha256"]) / "profile-pass"
        captures["candidate"] = ("candidate-" + trial["id"], path)
    return captures


def catalog(out, trial_id=None):
    return descriptors(list(_captures(out, trial_id)))


def descriptors(samples):
    """Static schemas for a long-lived client. Every call rechecks its active binding."""
    if not samples:
        return []
    target = dict(sample=dict(type="string", enum=samples), rank=dict(type="integer", minimum=0, maximum=7))
    query_args = dict(**target, file=dict(type="string"), script=dict(type="string", maxLength=2048))
    return [
        tool("prof_csv_files", "List local Ascend CSV basenames and exact columns for one rank.", target, target),
        tool("prof_csv_query", "Read one listed CSV. JSON script: where (equality or gt/ge/lt/le), select, "
             "numeric sort (- descending), limit 1..20. Or aggregate with sum/mean/min/max/count. "
             'Example: {"group_by":"Type","agg":"sum","field":"Duration(us)","sort":"-value","limit":10}. '
             "Summed durations may overlap. Diagnostic only.", query_args, query_args),
    ]


def _files(root, rank, *, include_json=False):
    base = _plain(root / "sampling" / "profile" / f"rank_{rank}")
    # Only direct or single-capture ASCEND_PROFILER_OUTPUT, never a recursive search.
    exports = [p for p in (base / "ASCEND_PROFILER_OUTPUT", *base.glob("*/ASCEND_PROFILER_OUTPUT"))
               if p.is_dir()]
    if len(exports) != 1:
        raise ValueError("Missing or ambiguous Ascend export")
    files = {}
    for path in _plain(exports[0]).iterdir():
        extra = include_json and path.name in ("trace_view.json", "communication.json", "communication_matrix.json")
        if not extra and not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,95}\.csv", path.name):
            continue
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or len(files) >= 64:
            raise ValueError("Expected at most 64 regular unlinked Prof exports")
        files[path.name] = path
    return files


def _columns(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first = stream.readline(16385)
    if len(first) > 16384:
        raise ValueError("CSV header too large")
    fields = [s.strip() for s in next(csv.reader([first], strict=True))]
    if not 1 <= len(fields) <= 256 or len(set(fields)) != len(fields) or not all(fields):
        raise ValueError("Missing or duplicate CSV columns")
    return fields


def _numeric(raw):
    try:
        value = float(raw)
    except ValueError:
        raise ValueError("Expected a numeric CSV field") from None
    if not dsl._number(value):
        raise ValueError("Expected a finite CSV metric")
    return value


def _run(path, script):
    if not isinstance(script, str) or len(script) > 2048:
        raise ValueError("Expected a short JSON query")
    q = json.loads(script, object_pairs_hook=dsl._object)
    if not isinstance(q, dict) or set(q) - {"where", "select", "sort", "limit", "agg", "group_by", "field"}:
        raise ValueError("Unknown CSV query fields")
    columns = _columns(path)
    limit, where, select = q.get("limit", 10), q.get("where", {}), q.get("select", columns[:12])
    agg, group, field, sort = q.get("agg"), q.get("group_by"), q.get("field"), q.get("sort", "")
    if (type(limit) is not int or not 1 <= limit <= 20 or not isinstance(where, dict) or len(where) > 8
            or not isinstance(select, list) or not 1 <= len(select) <= 12 or not isinstance(sort, str) or sort == "-"
            or any(k not in columns for k in [*select, *where])):
        raise ValueError("Check columns, use limit 1..20, up to 8 conditions and 12 selected fields")
    key = sort.removeprefix("-")
    if "agg" in q:
        if (agg not in ("count", "sum", "mean", "min", "max") or "select" in q
                or ("group_by" in q and (group not in columns or group in ("value", "samples")))
                or ("field" in q if agg == "count" else field not in columns)
                or key not in ("", "samples", "value")):
            raise ValueError("Use count without field, otherwise give a numeric field. Sort by value or samples")
    elif "field" in q or "group_by" in q or (sort and key not in columns):
        raise ValueError("Check sort column or supply an aggregation")
    tests = [(k, dsl._condition(v), not isinstance(v, str)) for k, v in where.items()]
    if path.stat().st_size > 1 << 30:
        raise ValueError("CSV exceeds 1 GiB scan limit")

    def matches():
        for i, row in enumerate(profile._rows(path, columns, set())):
            if i >= 2_000_000:
                raise ValueError("CSV exceeds row scan limit")
            if all(test(_numeric(row[k]) if numeric else row[k].strip()) for k, test, numeric in tests):
                yield row

    def aggregate():
        groups = {}
        for row in matches():
            label = row[group].strip() if group else None
            if (label and len(label) > 512) or (len(groups) >= 8192 and label not in groups):
                raise ValueError("Too many or oversized CSV groups, refine where")
            x = 1 if agg == "count" else _numeric(row[field])
            count, total = groups.get(label, (0, 0))
            if count and agg in ("min", "max"):
                x = (min if agg == "min" else max)(total, x)
            else:
                x += total
            groups[label] = count + 1, x
        for label, (count, total) in groups.items():
            yield dict({group: label} if group else {}, samples=count, value=total / count if agg == "mean" else total)

    # Keep only projected cells and the sort key in the heap, never entire wide rows.
    keep = [*select, *([key] if sort else [])]
    rows = aggregate() if agg else ({k: row[k] for k in keep} for row in matches())
    if sort:
        top = heapq.nlargest if sort.startswith("-") else heapq.nsmallest
        rows = top(limit + 1, rows, key=lambda row: _numeric(row[key]))
    else:
        rows = [row for _, row in zip(range(limit + 1), rows)]
    result = rows[:limit] if agg else [{k: row[k] for k in select} for row in rows[:limit]]
    return dict(rows=result, has_more=len(rows) > limit)


def query(out, name, args, *, trial_id=None):
    detail = name == "prof_csv_query"
    fields = {"sample", "rank", "file", "script"} if detail else {"sample", "rank"}
    if (name not in ("prof_csv_files", "prof_csv_query") or not isinstance(args, dict) or set(args) != fields
            or type(args["rank"]) is not int or not 0 <= args["rank"] <= 7 or not isinstance(args["sample"], str)):
        raise ValueError("Invalid CSV tool or arguments")
    sample, rank = args["sample"], args["rank"]
    capture = _captures(out, trial_id).get(sample)
    if not capture:
        raise ValueError("No bound local profile")
    result = dict(sample=sample, rank=rank, analysis_id=capture[0], diagnostic_only=True)
    try:
        files = _files(capture[1], rank)
        if detail:
            file = args["file"]
            if not isinstance(file, str) or file not in files:
                raise ValueError("Use an exact listed CSV basename")
            result.update(file=file, **_run(files[file], args["script"]))
        else:
            result["files"] = {}
            for file in sorted(files):
                try:
                    result["files"][file] = _columns(files[file])
                except (ValueError, csv.Error):
                    # An unrelated empty or malformed export must not hide the other tables.
                    result.setdefault("invalid_headers", []).append(file)
    except (OSError, csv.Error, UnicodeError, RecursionError) as exc:
        raise ValueError("Unreadable local CSV export or query") from exc
    if len(json.dumps(result, allow_nan=False).encode()) > 16384:
        raise ValueError("CSV result exceeds 16 KiB, reduce limit or select fewer columns")
    return result

def wait_chain(out, trial, args):
    """Resolve all paths and steps from authenticated receipts, never MCP arguments."""
    from graph_rsi.experiment.source import sha
    from graph_rsi.tools.profiler.wait_chain import trace
    capture = _captures(out, trial).get(args["sample"])
    if not capture:
        raise ValueError("No such measured profile in this research context")
    key, folder = capture
    report = _plain(out / ("prof-" + key + ".json"))
    if sha(report.read_bytes()) != load(out / "campaign.json")["report_sha256"].get(key):
        raise ValueError("Changed profiling report")
    steps = load(report).get("collective_wait", {}).get("common_steps", [])
    exports = {}
    for rank in range(8):
        path = _files(folder, rank, include_json=True).get("communication.json")
        if not path:
            return dict(available=False, profile_id=key, missing_rank=rank)
        for db in path.parent.glob("ascend_pytorch_profiler_*.db"):
            if not _plain(db).is_file() or db.stat().st_nlink != 1:
                raise ValueError("Expected a single regular Prof database")
        exports[rank] = path.parent
    return dict(profile_id=key, **trace(exports, steps, step=args["step"], rank=args["rank"],
                                        query=args["query"], depth=args["depth"]))
