"""Optimizer access to profile summaries and to explicitly bound local Ascend exports."""
from __future__ import annotations

import csv
import heapq
import json
import os
import re
import stat
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryFile

from graph_rsi.agents.client import python_env
from graph_rsi.backends.npu import transport
from graph_rsi.experiment import profiling, storage
from graph_rsi.experiment.records import load, save, sha
from graph_rsi.tools.instrument import tool
from graph_rsi.tools.profiler import profile
from graph_rsi.tools.profiler import query as dsl

_VIEWS = (*profiling.VIEWS, "wait_causes", "upstream")
_PAGES = {"prof_graph": "graph", "prof_profile": "profile"}
_TRIAL = {"prof_candidate": "compare_candidate_profiles", "prof_pressure": "inspect_trial_pressure"}


def catalog(*, trial_id=None):
    """Only advertise candidate evidence when the controller has bound a trial."""
    search = dict(type="string", maxLength=128)
    page = dict(query=search, offset=dict(type="integer", minimum=0))
    tools = [
        tool("prof_view", "Inspect one current profile summary. Critical path is an FX proxy. "
             "Use wait_causes for delayed collectives and upstream for work by rank before them.",
             dict(view=dict(type="string", enum=list(_VIEWS))), ["view"]),
        tool("prof_graph", "Rank-zero FX nodes and dependencies. Start with query='' and offset=0, "
             "or filter by substring. Follow next_offset within the same query.", page, page),
        tool("prof_profile", "Rank-zero op summary and kernel shapes, counts and durations in us. "
             "Filter kernels by substring or ''. Start at offset=0 and follow next_offset.", page, page),
        tool("prof_windows", "Use query='' for communication windows or an exact compute/launch FX node name for its neighborhood.",
             dict(query=search), ["query"]),
        tool("prof_query", "JSON query on visible summary rows. Use path, where (equality or gt/ge/lt/le), "
             "sort, select, limit (1..20) or group_by, agg (sum/mean/min/max/count), field. "
             'Example: {"path":"communication.by_op","sort":"-exposed_us","limit":5}. No code.',
             dict(script=dict(type="string", maxLength=2048)), ["script"]),
        tool("prof_compare", "Current minus preceding profile on matched steps. Diagnostic only.", {}),
    ]
    if trial_id:
        tools.extend([
            tool("prof_candidate", "Bound candidate minus its actual parent on common ranks and steps. Diagnostic only.", {}),
            tool("prof_pressure", "Bound preflight's per-rank memory peaks and slowest rank counts.", {}),
        ])
    return tools


def query(call, name, args, *, trial_id=None, out=None):
    """Dispatch one observation. The controller owns the call budget and trial ID."""
    if out is not None and name in ("prof_csv_query", "prof_csv_files"):
        return csv_query(out, name, args, trial_id=trial_id)
    item = next((t for t in catalog(trial_id=trial_id) if t["name"] == name), None)
    if not item or not isinstance(args, dict) or set(args) != set(item["inputSchema"]["required"]):
        raise ValueError("Unknown or unavailable profile tool, or invalid arguments")
    if name == "prof_view":
        if args["view"] not in _VIEWS:
            raise ValueError("Unknown profile view")
        return call("inspect_" + args["view"], {})
    if name in _PAGES or name == "prof_windows":
        if not isinstance(args["query"], str) or len(args["query"]) > 128:
            raise ValueError("Expected a search string of at most 128 characters")
        if name == "prof_windows":
            return call("inspect_communication_windows", args)
        if type(args["offset"]) is not int or args["offset"] < 0:
            raise ValueError("Expected a nonnegative integer offset")
        return call("inspect", dict(view=_PAGES[name], **args))
    if name == "prof_query":
        # Validate with the device's data-only DSL before crossing the transport.
        dsl._query(args["script"])
        return call("run_profile_analysis", args)
    if name == "prof_compare":
        return call("compare_profiles", {})
    return call(_TRIAL[name], dict(trial_id=trial_id))


def _plain(path):
    if path.resolve() != path or path.is_symlink():
        raise ValueError("Expected an unlinked path")
    return path


def _captures(out, trial_id):
    """Map trusted receipts to the same job layout used by npu.remote."""
    out = storage.ledger(out)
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


def csv_catalog(out, trial_id=None):
    samples = list(_captures(out, trial_id))
    return _csv_tools(_target(samples)) if samples else []


def _target(samples):
    return dict(sample=dict(type="string", enum=samples), rank=dict(type="integer", minimum=0, maximum=7))


def _csv_tools(target):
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


def _bound_files(captures, args, *, include_json=False):
    """Resolve the same receipt, rank and export for listings, CSV queries and Python analysis."""
    sample, rank = args["sample"], args["rank"]
    if type(rank) is not int or not 0 <= rank <= 7 or not isinstance(sample, str) or sample not in captures:
        raise ValueError("Unavailable sample or rank")
    key, folder = captures[sample]
    return key, _files(folder, rank, include_json=include_json)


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


def csv_query(out, name, args, *, trial_id=None):
    detail = name == "prof_csv_query"
    fields = {"sample", "rank", "file", "script"} if detail else {"sample", "rank"}
    if name not in ("prof_csv_files", "prof_csv_query") or not isinstance(args, dict) or set(args) != fields:
        raise ValueError("Invalid CSV tool or arguments")
    try:
        key, files = _bound_files(_captures(out, trial_id), args)
        result = dict(sample=args["sample"], rank=args["rank"], analysis_id=key, diagnostic_only=True)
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


def list_exports(out, trial, args):
    key, files = _bound_files(_captures(out, trial), args, include_json=True)
    return dict(profile_id=key, files={k: path.stat().st_size for k, path in files.items()})


def wait_chain(out, trial, args):
    """Resolve all paths and steps from authenticated receipts, never MCP arguments."""
    from graph_rsi.tools.profiler.collective import trace
    out = storage.ledger(out)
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


def local_tools():
    target = _target(["parent", "candidate"])
    return [
        *_csv_tools(target),
        tool("prof_files", "List bound CSV and trace/communication JSON files and sizes for lead_prof.",
             target, target),
        _python_tool(target),
        tool("wait_chain", "Trace possible waiting peers and prior collectives on different "
             "groups in the same step. query='' uses the largest local wait gap or specify an "
             "exact HCCL name, optionally with @group. Hypotheses only, no clock alignment.",
             dict(**target, step=dict(type="integer", minimum=0), query=dict(type="string", maxLength=128),
                  depth=dict(type="integer", minimum=1, maximum=6)),
             ["sample", "step", "rank", "query", "depth"]),
    ]


def _python_tool(target):
    entry = dict(type="object", additionalProperties=False, required=["sample", "rank", "file"],
                 properties=dict(**target, file=dict(type="string")))
    return tool("prof_python", "Write and run Python on 1..32 files listed by prof_files, including multiple ranks. "
                "inputs is a list of {sample,rank,file}. For zero-based input i use rows(i) for CSV dicts of strings, "
                "events(i) for streaming trace_view.json, or json.load(stream(i)) for smaller JSONs. "
                "Use print for results. csv, math, statistics, collections, itertools, heapq, json, re and bisect "
                "are preloaded. No filesystem paths, network or subprocesses. 45 CPU seconds, 512 MiB, 32 KiB output. "
                "Example: print(sum(float(r['Duration(us)']) for r in rows(0)))",
                dict(inputs=dict(type="array", minItems=1, maxItems=32, items=entry),
                     source=dict(type="string", maxLength=32768)), ["inputs", "source"])


def _select(out, inputs, trial_id):
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= 32:
        raise ValueError("Select 1..32 Prof files")
    captures = _captures(out, trial_id)
    for item in inputs:
        if not isinstance(item, dict) or set(item) != {"sample", "rank", "file"}:
            raise ValueError("Use sample, rank and file")
        key, files = _bound_files(captures, item, include_json=True)
        name = item["file"]
        if not isinstance(name, str) or name not in files:
            raise ValueError("Expected exact basename from prof_files")
        yield item, key, files[name]


def _execute(source, fds, folder):
    # Neither paths nor caller credentials enter the interpreter. Only requested
    # files are inherited; no fallback to unsandboxed execution.
    with TemporaryFile(dir=folder) as output:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-B", "-S", str(Path(__file__).with_name("prof_worker.py"))],
                input=json.dumps(dict(source=source, fds=fds)).encode(), env=python_env(), cwd=folder,
                pass_fds=tuple(fds), timeout=60, stdout=output, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired:
            return dict(ok=False, error="60s analysis timeout")
        output.seek(0)
        data = output.read(32769)
    if len(data) > 32768:
        return dict(ok=False, error="Output exceeds 32 KiB. Print a smaller summary.")
    return dict(ok=proc.returncode == 0, exit_code=proc.returncode, output=data.decode("utf8", "replace"))


def analyze(out, folder, args, *, trial_id=None):
    if not sys.platform.startswith("linux"):
        raise ValueError("prof_python requires the Linux training container")
    source = args["source"]
    if not isinstance(source, str) or not source.strip() or len(source.encode()) > 32768 or "\0" in source:
        raise ValueError("Expected a Python script up to 32 KiB")
    with ExitStack() as stack:
        fds, inputs = [], []
        for item, key, path in _select(out, args["inputs"], trial_id):
            before = path.stat(follow_symlinks=False)
            fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            stack.callback(os.close, fd)
            info = os.fstat(fd)
            if (not os.path.samestat(before, info) or not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                    or path.resolve(strict=True) != path):
                raise ValueError("Profile file changed")
            fds.append(fd)
            inputs.append(dict(item, profile_id=key, size=info.st_size, mtime_ns=info.st_mtime_ns))
        root = folder / "analysis"
        root.mkdir(exist_ok=True)
        ident = f"{len(list(root.glob('*.py.txt'))) + 1:04}"
        with (root / f"{ident}.py.txt").open("xb") as stream:
            stream.write(source.encode())
        result = dict(analysis=ident, diagnostic_only=True, **_execute(source, fds, root))
        save(root / f"{ident}.json", dict(inputs=inputs, trial_id=trial_id, script_sha256=sha(source.encode()), **result))
        return result
