"""Read bounded, data-only evidence from one DSV4.1 experiment stage."""
from __future__ import annotations

from collections import Counter
import csv
import json
import math
from pathlib import Path
import re

from graph_rsi.tools.profiler import profile


_STAGE = re.compile(r"baseline|profile(?:-pass)?|preflight/[a-f0-9]{64}|[AB][1-4]")
_KERNEL = "kernel_details.csv"


def _symbol(value):
    return value if isinstance(value, str) and re.fullmatch(r"[\w.:-]{1,96}", value, re.ASCII) else "?"


def _page(rows, query, offset):
    """Cursor is relative to the filtered sequence, not the source file."""
    items, size, matches = [], 0, 0
    for row in rows:
        data = json.dumps(row, allow_nan=False)
        if query and query not in data.casefold():
            continue
        matches += 1
        if matches <= offset or len(items) >= 20 or size >= 6400:
            continue
        items.append(row)
        size += len(data)
    end = offset + len(items)
    return dict(offset=offset, matches=matches, next_offset=end if end < matches else None, items=items)


def _field(value, pattern):
    value = value.strip().strip('"')
    if value in ("", "N/A"):
        return None
    return value if len(value) <= 160 and re.fullmatch(pattern, value) else "?"


def _kernels(path, devices):
    durations, counts = Counter(), Counter()
    for row in profile._rows(path, ["Type", "Duration(us)"], devices):
        if row.get("Accelerator Core", "").strip().upper() == "COMMUNICATION":
            continue
        key = (_symbol(row["Type"].strip()), *(
            _field(row.get(f"{direction} {attribute}", ""), pattern)
            for direction in ("Input", "Output")
            for attribute, pattern in (("Shapes", r"[-0-9,; ?\[\]]+"), ("Data Types", r"[A-Z0-9_; ]+"))))
        durations[key] += profile._number(row, "Duration(us)")
        counts[key] += 1
        if len(counts) > 65536 or not math.isfinite(durations[key]):
            raise ValueError("Invalid kernel aggregation")
    for key, total in durations.most_common():
        name, inputs, dtypes, outputs, out_types = key
        yield dict(name=name, inputs=inputs, input_types=dtypes, outputs=outputs, output_types=out_types,
                   count=counts[key], us=round(total, 3), mean_us=round(total / counts[key], 3))


def _profile(folder, query, offset):
    rank = folder / "sampling" / "profile" / "rank_0"
    source = profile._resolve(rank)
    summary = profile.analyze(source)
    ops = [dict(item, name=_symbol(item["name"])) for item in summary["ops"]]
    summary["ops"] = ops[:12]
    summary["op_count"] = len(ops)
    kernels = source.with_name(_KERNEL)
    devices = set()
    if source != kernels:
        for _ in profile._rows(source, [], devices):
            pass
    page = _page(_kernels(kernels, devices) if kernels.is_file() else (), query, offset)
    page["kernels"] = page.pop("items")
    return dict(**summary, **page, rank=0, kernel_details_available=kernels.is_file())


def _node(row):
    data = {}
    for k in ("name", "op", "target", "dtype", "phase", "comm_type"):
        if k in row:
            data[k] = _symbol(row[k])
    for k in ("fsdp_degree", "fsdp_bucket_id"):
        if type(row.get(k)) is int and 0 <= row[k] < 2**31:
            data[k] = row[k]
    for k in ("mutable", "recomputed", "writes", "aliases", "backward"):
        if type(row.get(k)) is bool:
            data[k] = row[k]
    for k in ("shape", "stride", "axes"):
        if isinstance(row.get(k), list):
            data[k] = [x if type(x) is int and abs(x) < 2**63 else "?" for x in row[k][:12]]
    for k in ("inputs", "users"):
        if isinstance(row.get(k), list):
            data[k] = [_symbol(x) for x in row[k][:12]]
            data[k + "_count"] = len(row[k])
    if type(row.get("users")) is int:
        data["users"] = row["users"]
    # Match the type conversion contract without returning arbitrary kwargs,
    # tensor values, parameter names or source paths.
    if row.get("target") == "aten._to_copy.default" and isinstance(row.get("kwargs"), dict):
        options = row["kwargs"]
        visible = {}
        for key in ("dtype", "layout", "device", "memory_format"):
            value = options.get(key)
            if isinstance(value, dict) and isinstance(value.get(key), str):
                visible[key] = _symbol(value[key])
        for key in ("non_blocking", "pin_memory"):
            if type(options.get(key)) is bool:
                visible[key] = options[key]
        data.update(cast_options=visible, extra_options=len(options) - len(visible))
    return data


def _summary(graph):
    for group in ("operators", "edges", "samples"):
        for row in graph.get(group, []):
            item = _node(row)
            for key in ("producer", "consumer"):
                if key in row:
                    value = row[key]
                    item[key] = _node(value) if isinstance(value, dict) else _symbol(value)
            for key in ("count", "adjacent"):
                if type(row.get(key)) in (int, bool):
                    item[key] = row[key]
            yield dict(kind=group, **item)


def _graph(folder, query, offset):
    detail = folder / "rank-0-graph.json"
    if detail.is_file():
        graph = json.loads(detail.read_bytes())
    else:
        record = json.loads((folder / "rank-0.json").read_bytes())
        if record.get("rank", 0) != 0:
            raise ValueError("Expected rank zero")
        graph = record["audit"]["graph"]
    if isinstance(graph, list):
        return dict(scope="nodes", rank=0, **_page((dict(position=i, **_node(n)) for i, n in enumerate(graph)), query, offset))
    counts = {k: graph[k] for k in ("calls", "dependencies") if type(graph.get(k)) is int}
    return dict(scope="top_summary_only", rank=0, **counts, **_page(_summary(graph), query, offset))


# Never echo free-form exception messages, source lines, paths, or tensors.
_ISSUES = {
    "device_busy": r"has less than 90% free memory",
    "process_killed": r"SIGKILL|failed \(exitcode: -9\)",
    "bucket_group_membership": (r"Expected reports for group |Missing or inconsistent communication group "
                                r"members|Invalid local communication group membership"),
    "bucket_plan_mismatch": r"Bucket plans disagree for group |Unexpected fused collective layout",
    "layout_changed": r"Changed layout or training metadata",
    "missing_tensor": r"Expected a proper Tensor but got None",
    "symbolic_shape_guard": r"GuardOnDataDependentSymNode|Could not guard on data-dependent expression",
    "out_of_memory": r"out of memory|\bOOM\b|memory allocation failed",
    "timeout": r"timed? ?out|timeout",
    "collective": r"(?:HCCL|collective).{0,80}(?:fail|error|timeout)",
    "shape_mismatch": r"size mismatch|invalid shape|shape mismatch|shapes cannot|must match the size",
    "dtype_mismatch": r"expected scalar type|same dtype|dtype mismatch",
    "missing_dependency": r"No module named|cannot import name",
    "unsafe_schedule": r"Schedule (changed|crossed)",
    "graph_order": r"used before it has been defined|topologically ordered",
    "no_effect": r"\bno_effect\b",
    "non_idempotent": r"must be idempotent",
    "numerical_mismatch": r"numerical_mismatch|non.finite|detected nan",
    "memory_limit": r"\bmemory_limit\b",
}


def _failure(folder, query, offset):
    events = []
    for file in ("device.log", "train.log", "failure.json"):
        path = folder / file
        if not path.is_file():
            continue
        with path.open("rb") as stream:
            stream.seek(max(0, path.stat().st_size - 262144))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()
        for line in lines:
            kinds = [k for k, pattern in _ISSUES.items() if re.search(pattern, line, re.I)]
            codes = re.findall(r"\b(?:ERR\d{5}|EZ\d{4}|E[0-9]{5}|[A-Z][a-zA-Z]{1,32}(?:Error|Exception))\b", line)
            if kinds or codes:
                events.append(dict(file=file, issues=kinds, codes=codes[:4]))
    unique = {}
    for event in reversed(events):
        unique[json.dumps(event)] = event
    return dict(scope="failure_categories_only", **_page(unique.values(), query, offset))


def evidence(root: Path, stage: str, view: str, offset: int = 0, query: str = "") -> dict:
    """Return one read-only rank-zero view. The operator supplies a trusted run root."""
    modes = {"profile": _profile, "graph": _graph, "failure": _failure}
    if not isinstance(stage, str) or not _STAGE.fullmatch(stage) or view not in modes:
        raise ValueError("Invalid stage or view")
    if type(offset) is not int or offset < 0 or not isinstance(query, str) or len(query) > 128:
        raise ValueError("Invalid offset or query")
    folder = Path(root) / stage
    if not folder.is_dir():
        raise ValueError("Experiment stage not found")
    try:
        result = modes[view](folder, query.strip().casefold(), offset)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error):
        raise ValueError(f"Missing or invalid {view} evidence") from None
    return dict(stage=stage, view=view, **result)
