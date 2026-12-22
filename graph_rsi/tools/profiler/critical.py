"""Slowest-rank communication on the device timeline.

Use rank-local clocks. An observed wait on a computation stream is a candidate
bottleneck, not a proven edge to a particular HCCL event or an FX node.
"""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import defaultdict
from contextlib import closing
from pathlib import Path
import sqlite3
import statistics

from graph_rsi.tools.profiler import collective as prof_collective, time as prof_time, upstream as prof_upstream
from graph_rsi.tools.profiler.stream import _intersect, _length, _union


def _async_streams(db, stream, bounds, compute):
    """Intersect HCCL movement and kernels with independent main-stream computation.

    NOTIFY waits and records are not evidence of payload work. Durations use
    rank-local unions. Unknown task kinds remain unclassified, never guessed.
    """
    try:
        spans = defaultdict(list)
        kinds = defaultdict(list)
        for line, a, b, name in db.execute(
                "SELECT t.streamId,t.startNs,t.endNs,s.value FROM TASK t "
                "JOIN COMMUNICATION_TASK_INFO i ON i.globalTaskId=t.globalTaskId "
                "JOIN STRING_IDS s ON s.id=t.taskType WHERE t.endNs>t.startNs"):
            if line == stream or type(line) is not int:
                continue
            if name == "MEMCPY_ASYNC":
                kind = "copy"
            elif name in ("KERNEL_AIVEC", "KERNEL_AICORE", "KERNEL_MIX_AIC", "KERNEL_MIX_AIV"):
                kind = "kernel"
            elif name == "NOTIFY WAIT":
                kind = "notify_wait"
            elif name == "NOTIFY RECORD":
                continue
            else:
                kind = "unknown"
            kinds[kind].append((a, b))
            if kind in ("copy", "kernel"):
                spans[line].append((a, b))
    except sqlite3.Error:
        return {}
    work = _union(kinds["copy"] + kinds["kernel"])
    if not work:
        return {}
    active = _union((a, b) for a, b, _ in compute)
    results = {}
    for step, interval in bounds.items():
        math = _intersect(active, [interval])
        ops = _intersect(work, [interval])
        if not ops or not math:
            continue
        lines = []
        for line, tasks in spans.items():
            spans_here = _intersect(_union(tasks), [interval])
            if spans_here:
                lines.append(dict(stream=line, work_us=_length(spans_here)/1000,
                                  with_compute_us=_length(_intersect(math, spans_here))/1000))
        lines.sort(key=lambda r: (-r["work_us"], r["stream"]))
        details = {kind + "_us": _length(_intersect(_union(kinds[kind]), [interval]))/1000
                   for kind in ("copy", "kernel", "notify_wait", "unknown")}
        results[step] = dict(compute_stream=stream, stream_count=len(lines), streams=lines[:8],
                             work_us=_length(ops)/1000, with_compute_us=_length(_intersect(math, ops))/1000,
                             **details)
    return results


def _device(root, rank, wanted):
    files = list(root.glob("ascend_pytorch_profiler_*.db"))
    if len(files) != 1:
        raise ValueError("missing_or_ambiguous_device_db")
    uri = files[0].resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        if list(db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP")) != [(rank,)]:
            raise ValueError("rank_mismatch")
        bounds = {}
        for step, a, b in db.execute("SELECT id,startNs,endNs FROM STEP_TIME"):
            if step in wanted:
                if step in bounds or b <= a:
                    raise ValueError("invalid_step_window")
                bounds[step] = a, b
        if set(bounds) != set(wanted):
            raise ValueError("missing_step_window")
        windows = _union(bounds.values())
        kinds = dict(db.execute("SELECT name,id FROM ENUM_OVERLAP_ANALYSIS_TYPE"))
        exposed = _union(db.execute("SELECT startNs,endNs FROM OVERLAP_ANALYSIS WHERE type=?",
                                    (kinds["COMM_NOT_OVERLAP_COMP"],)))
        compute = defaultdict(list)
        for a, b, stream, name in db.execute(
                "SELECT t.startNs,t.endNs,t.streamId,s.value FROM TASK t "
                "JOIN COMPUTE_TASK_INFO c ON c.globalTaskId=t.globalTaskId "
                "JOIN STRING_IDS s ON s.id=c.opType"):
            if a < b and a < windows[-1][1] and b > windows[0][0]:
                compute[stream].append((a, b, prof_time._safe(name, r"[\w.:-]+") or "?"))
        score = {k: _length(_intersect(_union((a,b) for a,b,_ in v), windows)) for k,v in compute.items()}
        if not sum(score.values()):
            raise ValueError("no_compute_stream")
        stream = min(score, key=lambda k: (-score[k], k))
        waits = _union(db.execute(
            "SELECT t.startNs,t.endNs FROM TASK t JOIN STRING_IDS s ON s.id=t.taskType "
            "WHERE t.streamId=? AND s.value='EVENT WAIT' AND t.endNs>t.startNs", (stream,)))
        if not waits:
            raise ValueError("no_dominant_stream_wait")
        comm = list(db.execute(
            "SELECT o.startNs,o.endNs,s.value,o.count,o.rankSize FROM COMMUNICATION_OP o "
            "JOIN STRING_IDS s ON o.opName=s.id ORDER BY o.startNs"))
        async_steps = _async_streams(db, stream, bounds, compute[stream])
    return bounds, exposed, stream, waits, compute[stream], comm, async_steps


def _windows(rank, step, bounds, exposed, stream, waits, compute, comm, async_steps, groups):
    start, end = bounds[step]
    visible = _intersect([(start, end)], exposed)
    blocked = _intersect(visible, waits)
    starts = sorted((a, op) for a, _, op in compute if start <= a < end)
    ends = sorted((b, op) for _, b, op in compute if start < b <= end)
    spans, by_op, rows = [], defaultdict(list), []
    for a, b, name, count, size in comm:
        if b <= start or a >= end or a >= b:
            continue
        op = prof_time._collective(name)
        spans.append((a,b))
        by_op[op].append((a,b))
        low = max(0, bisect_left(blocked, (a,)) - 1)
        parts = _intersect(blocked[low:bisect_left(blocked, (b,))], [(a,b)])
        if not parts:
            continue
        # Only use the identifier to join event statistics; never match on time proximity.
        meta = groups.get((step, name))
        if meta is not None and len(meta["ranks"]) != size:
            meta = None
        i = bisect_right(ends, (a, "\uffff"))
        j = bisect_left(starts, (b,))
        rows.append(dict(step=step, rank=rank, op=op, element_count=count, group_size=size,
                         offset_us=round((max(a,start)-start)/1000,3),
                         duration_us=(min(b,end)-max(a,start))/1000,
                         wait_exposed_us=_length(parts)/1000,
                         prev_compute=ends[i-1][1] if i else None,
                         next_compute=starts[j][1] if j < len(starts) else None,
                         next_gap_us=(starts[j][0]-b)/1000 if j < len(starts) else None,
                         collective=meta))
    if not spans or not visible:
        raise ValueError("no_communication_or_exposure")
    rows.sort(key=lambda r: -r["wait_exposed_us"])
    ops = [dict(step=step, rank=rank, op=op, calls=len(v),
                exposed_us=_length(_intersect(visible,_union(v)))/1000,
                wait_exposed_us=_length(_intersect(blocked,_union(v)))/1000) for op,v in by_op.items()]
    ops.sort(key=lambda r: -r["wait_exposed_us"])
    total = _length(_intersect(blocked,_union(spans)))/1000
    return dict(dominant_stream=stream, async_streams=async_steps.get(step), wait_exposed_us=total, db_exposed_us=_length(visible)/1000,
                candidates=len(rows), op_count=len(ops)), rows[:4], ops[:6]


def _groups(exports, steps, rank):
    try:
        members, calls, _ = prof_collective._read(exports, steps)
        result = {}
        for item in prof_collective._matched(members, calls):
            if rank not in item["ranks"] or not item["size_verified"]:
                continue
            key = item["step"],item["group"],item["sequence"]
            name = calls[key][rank][0]
            link = (item["step"],name)
            i = item["ranks"].index(rank)
            result[link] = None if link in result else dict(
                group=item["group"], sequence=item["sequence"], ranks=item["ranks"],
                wait_ms=item["wait_ms"][i], transit_ms=item["transit_ms"][i],
                spread_ms=item["spread_ms"], min_wait_rank=item["min_wait_rank"],
                max_wait_rank=item["max_wait_rank"])
        return result
    except (ValueError, OSError, KeyError, TypeError, AttributeError):
        return {}


def build(folder: Path, imbalance: dict):
    """Select the rank by Stage duration independently on every common step."""
    info = dict(available=False, basis="slowest_stage_rank_local_ns_union_wait_and_exposed_hccl",
                interpretation="Temporal intersection, not causality. By-op and individual spans are nonadditive.")
    if not imbalance.get("available"):
        return dict(**info, reason=imbalance.get("reason","missing_rank_traces"))
    exports = prof_time._exports(folder)
    steps = imbalance["steps"][:8]
    if (len(exports) < 2 or not steps or any(
            len(s["by_rank"]) != len(exports)
            or {row["rank"] for row in s["by_rank"]} != set(exports)
            or s["slowest_rank"] not in exports for s in steps)):
        return dict(**info, reason="incomplete_rank_traces")
    by_rank = defaultdict(list)
    for s in steps:
        by_rank[s["slowest_rank"]].append(s["step"])
    detail, ops, windows, gaps = [], [], [], []
    for rank, selected in sorted(by_rank.items()):
        groups = _groups(exports, selected, rank)
        try:
            data = _device(exports[rank], rank, selected)
        except (OSError, sqlite3.Error, ValueError, KeyError, TypeError):
            data = None
        for s in steps:
            if s["slowest_rank"] != rank:
                continue
            step = s["step"]
            ranks = s["by_rank"]
            top = next(r for r in ranks if r["rank"] == rank)
            others = [r["stage_us"] for r in ranks if r["rank"] != rank]
            item = dict(step=step, rank=rank, stage_us=top["stage_us"],
                        runner_up_gap_us=round(top["stage_us"]-max(others),3),
                        overlap_us=top["overlap_us"], exposed_us=top["exposed_us"],
                        mean_overlap_us=statistics.fmean(r["overlap_us"] for r in ranks)
                        if all(r["overlap_us"] is not None for r in ranks) else None)
            detail.append(item)
            if data is None:
                gaps.append(step)
                continue
            try:
                totals, candidates, per_op = _windows(rank,step,*data,groups)
            except (ValueError, TypeError):
                gaps.append(step)
                continue
            item.update(totals)
            windows.extend(candidates)
            ops.extend(per_op)
    info.update(available=bool(windows or ops), steps=sorted(detail,key=lambda d:d["step"]),
                ranks=sorted(exports), rank_count=len(exports), missing_path_steps=sorted(gaps),
                common_steps=imbalance.get("common_steps", len(steps)),
                window_count=sum(row.get("candidates", 0) for row in detail),
                op_step_count=sum(row.get("op_count", 0) for row in detail),
                windows=sorted(windows,key=lambda d:-d["wait_exposed_us"])[:12],
                by_op=sorted(ops,key=lambda d:-d["wait_exposed_us"])[:24])
    info["upstream"] = prof_upstream.build(exports, info["windows"])
    if not info["available"]:
        info["reason"]="missing_or_incomplete_device_timeline"
    return info
