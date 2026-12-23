"""Read-only JSON queries over bounded Ascend summaries, without code or file access."""
from __future__ import annotations

import json
import math
import operator
import re

_VIEWS = {"step_breakdown", "communication", "timeline", "kernel_hardware", "rank_imbalance",
          "fx_dependency", "critical_path", "memory_lifetime", "collective_wait", "allocation_pressure",
          "communication_path", "target_overlap"}
_OPS = {"gt": operator.gt, "ge": operator.ge, "lt": operator.lt, "le": operator.le}
_AGG = {"sum": math.fsum, "mean": lambda xs: math.fsum(xs) / len(xs), "min": min, "max": max}


def _object(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("Duplicate query key")
    return dict(pairs)


def _number(x):
    return type(x) in (int, float) and abs(x) < 1e40


def _path(name):
    if (not isinstance(name, str) or len(name) > 160 or
            not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9_()%]*(?:\.[a-zA-Z][a-zA-Z0-9_()%]*){0,5}", name)):
        raise ValueError("Expected a dotted summary field")
    return name.split(".")


def _get(obj, field):
    for key in _path(field):
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _condition(expected):
    if isinstance(expected, dict) and len(expected) == 1:
        op, arg = next(iter(expected.items()))
        if op in _OPS and _number(arg):
            return lambda x: _number(x) and _OPS[op](x, arg)
    if _number(expected):
        return lambda x: _number(x) and x == expected
    if expected is None or type(expected) in (str, bool):
        return lambda x: type(x) is type(expected) and x == expected
    raise ValueError("Use scalar equality or one numeric gt/ge/lt/le condition")


def _query(script):
    if not isinstance(script, str) or len(script) > 2048:
        raise ValueError("Expected a JSON query of at most 2048 characters")
    try:
        q = json.loads(script, object_pairs_hook=_object)
    except (RecursionError, ValueError):
        raise ValueError("Invalid JSON query") from None
    allowed = {"path", "where", "sort", "select", "limit", "agg", "field", "group_by"}
    if not isinstance(q, dict) or set(q) - allowed or _path(q.get("path"))[0] not in _VIEWS:
        raise ValueError("Expected path in a profile view and known query fields")
    limit, where, select = q.setdefault("limit", 10), q.setdefault("where", {}), q.get("select", [])
    if (type(limit) is not int or not 1 <= limit <= 20 or not isinstance(where, dict) or len(where) > 8
            or not isinstance(select, list) or len(select) > 12 or "select" in q and not select):
        raise ValueError("Use limit 1..20, up to 8 conditions, and up to 12 selected fields")
    if "sort" in q:
        if not isinstance(q["sort"], str):
            raise ValueError("Expected a sort field")
        _path(q["sort"].removeprefix("-"))
    if "agg" in q:
        if q["agg"] not in (*_AGG, "count") or ("field" in q) != (q["agg"] != "count"):
            raise ValueError("Use count without field, or sum/mean/min/max with field")
        if q.get("group_by") in ("value", "samples"):
            raise ValueError("Group name collides with aggregate field")
    elif {"group_by", "field"} & q.keys():
        raise ValueError("group_by and field require agg")
    for field in [*select, *where, *(q[k] for k in ("group_by", "field") if k in q)]:
        _path(field)
    q["where"] = {k: _condition(v) for k, v in where.items()}
    return q


def _aggregate(rows, q):
    group, agg = q.get("group_by"), q["agg"]
    groups = {}
    for row in rows:
        key = _get(row, group) if group else None
        if group and (not isinstance(key, str) and not _number(key)):
            raise ValueError("Group field must contain strings or numbers")
        values = groups.setdefault(key, [])
        x = 1 if agg == "count" else _get(row, q["field"])
        if x is not None:
            if not _number(x):
                raise ValueError("Expected a numeric aggregate field")
            values.append(x)
    for key, values in groups.items():
        value = len(values) if agg == "count" else _AGG[agg](values) if values else None
        yield dict({group: key} if group else {}, samples=len(values), value=value)


def run(report: dict, script: str) -> dict:
    """Query visible summary rows only. A negative sort prefix means descending.

    {"path":"communication.by_op","group_by":"op","agg":"mean","field":"exposed_us","sort":"-value"}
    {"path":"fx_dependency.examples","where":{"advance_compute":{"gt":0}},"select":["launch","wait"]}
    """
    q = _query(script)
    path = q["path"]
    parts = _path(path)
    data = report
    for i, key in enumerate(parts):
        parent = data
        if not isinstance(parent, dict):
            raise ValueError("Only dictionaries have nested fields")
        data = parent.get(key)
        # HCCL events may still be present without a usable kernel timeline.
        if isinstance(data, dict) and data.get("available") is False and parts[i + 1:i + 2] != ["hccl"]:
            return dict(available=False, reason=data.get("reason", "missing_summary"), rows=[])
        if data is None and i == 0:
            return dict(available=False, reason="missing_summary", rows=[])
    if isinstance(data, dict):
        data = ([dict(key=k, **v) for k, v in data.items()] if path == "fx_dependency.by_type" else [data])
    if not isinstance(data, list) or len(data) > 256 or not all(isinstance(r, dict) for r in data):
        raise ValueError("Path must point to a bounded table or record")
    total_key = {"collective_wait.hotspots": "matched_events", "collective_wait.recurring": "recurring_count",
                 "collective_wait.by_op": "op_step_count", "allocation_pressure.fx.windows": "window_count",
                 "communication_path.windows": "window_count", "communication_path.by_op": "op_step_count",
                 "communication_path.steps": "common_steps",
                 "communication.by_op": "op_step_count", "communication.hccl.by_op": "op_count",
                 "timeline.gaps": "gap_count", "rank_imbalance.steps": "common_steps",
                 "communication.steps": "step_count", "step_breakdown.steps": "step_count"}.get(path)
    result = dict(available=True, path=path, scope="visible_summary_rows", visible=len(data),
                  source_total=parent.get(total_key) if total_key else None)
    if "basis" in parent:
        result["basis"] = parent["basis"]
    rows = [r for r in data if all(test(_get(r, field)) for field, test in q["where"].items())]
    result["matched"] = len(rows)
    if "agg" in q:
        rows = list(_aggregate(rows, q))
    if "sort" in q:
        field = q["sort"].removeprefix("-")
        known = [r for r in rows if _get(r, field) is not None]
        if rows and not known:
            raise ValueError("No values for sort field")
        try:
            known.sort(key=lambda r: _get(r, field), reverse=q["sort"].startswith("-"))
        except TypeError:
            raise ValueError("Expected comparable sort values") from None
        rows = known + [r for r in rows if _get(r, field) is None]
    result["has_more"] = len(rows) > q["limit"]
    rows = rows[:q["limit"]]
    if "select" in q:
        rows = [{field: _get(r, field) for field in q["select"]} for r in rows]
    if len(json.dumps(rows, allow_nan=False)) > 8192:
        raise ValueError("Result too large, reduce limit or select fewer fields")
    return dict(result, rows=rows)


def _paired(a, b, fields):
    """Match by reported step id, retaining nulls for unobserved metrics."""
    tables = [{row["step"]: row for row in rows} for rows in (a, b)]
    steps = sorted(tables[0].keys() & tables[1].keys())
    if not steps:
        return dict(available=False, reason="no_common_steps")

    def means(table):
        result = {}
        for key in fields:
            values = [table[s].get(key) for s in steps]
            result[key] = math.fsum(values) / len(steps) if all(map(_number, values)) else None
        for key, numerator, denom in (("overlap_pct", "overlap_us", "comm_us"),
                                      ("exposed_stage_pct", "exposed_us", "stage_us")):
            if denom in result:
                result[key] = (100 * result[numerator] / result[denom]
                               if result[denom] and result[numerator] is not None else None)
        return result

    current, reference = map(means, tables)
    delta = {(k[:-4] + "_pp" if k.endswith("_pct") else k): current[k] - reference[k]
             for k in current if current[k] is not None and reference[k] is not None}
    return dict(available=True, steps=steps, current=current, reference=reference, delta=delta)


def _compare(a, b, view):
    if not a.get("available") or not b.get("available"):
        return dict(available=False, reason="missing_summary")
    if a.get("rank") is None or a.get("rank") != b.get("rank") or a.get("basis") != b.get("basis"):
        return dict(available=False, reason="rank_or_basis_mismatch")
    fields = ["comm_us", "exposed_us", "overlap_us"]
    fields += ["stage_us", "free_us"] if view == "step_breakdown" else ["calls"]
    result = _paired(a.get("steps", []), b.get("steps", []), [*fields, "compute_us"])
    if not result["available"]:
        return result
    steps = result["steps"]
    result["rank"] = a["rank"]
    result["complete"] = all(len(steps) == item.get("step_count", len(item["steps"])) for item in (a, b))
    if view == "communication":
        # Row caps or an absent collective must not be interpreted as a zero.
        rows = []
        for op in sorted({r["op"] for r in a.get("by_op", [])}):
            groups = [[r for r in item.get("by_op", []) if r["op"] == op and r["step"] in steps]
                      for item in (a, b)]
            pair = _paired(*groups, fields)
            if pair["available"]:
                rows.append(dict(op=op, steps=pair["steps"], delta=pair["delta"]))
        rows.sort(key=lambda r: -abs(r["delta"].get("exposed_us", 0)))
        result.update(by_op=rows[:8], by_op_basis="matched visible step/op pairs, nonadditive")
    return result


def compare(current: dict, reference: dict) -> dict:
    """Compare matched visible steps. Profiles are diagnostic only, never an acceptance metric."""
    views = {k: _compare(current.get(k, {}), reference.get(k, {}), k)
             for k in ("step_breakdown", "communication")}
    left, right = (v.get("communication_path", {}) for v in (current, reference))
    if "communication_path" in current or "communication_path" in reference:
        views["communication_path"] = dict(available=False, reason="missing_path_or_rank_or_basis_mismatch")
    if (left.get("available") and right.get("available") and left.get("basis")
            and left.get("basis") == right.get("basis") and left.get("ranks")
            and left.get("ranks") == right.get("ranks")
            and left.get("rank_count") == right.get("rank_count") == len(set(left["ranks"]))):
        rows = [v.get("steps", []) for v in (left, right)]
        comparison = _paired(*rows, ["stage_us", "exposed_us", "overlap_us", "mean_overlap_us",
                                     "runner_up_gap_us", "wait_exposed_us"])
        comparison["complete"] = comparison["available"] and all(
            not item.get("missing_path_steps") and len(comparison["steps"]) == item.get("common_steps")
            for item in (left, right))
        comparison.update(ranks=[[r["rank"] for r in group if r["step"] in comparison.get("steps", [])]
                                 for group in rows],
                          basis="slowest rank selected independently per matched step, not fixed rank")
        views["communication_path"] = comparison
    return dict(available=any(v["available"] for v in views.values()), **views,
                basis="current minus reference, matched step means, pooled ratios in percentage points")


def compare_profiles(current, reference):
    """Compare the current capture with its reference on rank zero and across ranks."""
    from graph_rsi.tools.profiler import cause
    result = compare(current, reference)
    result["cross_rank"] = cause.compare(reference, current)
    result["available"] = result["available"] or result["cross_rank"]["available"]
    return result
