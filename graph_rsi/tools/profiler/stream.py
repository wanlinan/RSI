"""Rank-zero task stream observations. Time coincidence does not establish a dependency."""
from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
import csv
from pathlib import Path
import re

from graph_rsi.tools.profiler import profile


_COMPUTE = {"AI_CORE", "AI_VECTOR_CORE", "MIX_AIC", "MIX_AIV"}
_WAIT = "EVENT WAIT"


def _union(intervals):
    merged = []
    for start, stop in sorted(intervals):
        if not merged or start > merged[-1][1]:
            merged.append((start, stop))
        elif stop > merged[-1][1]:
            merged[-1] = (merged[-1][0], stop)
    return merged


def _intersect(left, right):
    """Intersect two sorted unions of half-open nanosecond intervals."""
    i = j = 0
    result = []
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        start, stop = max(a, c), min(b, d)
        if start < stop:
            result.append((start, stop))
        if b <= d:
            i += 1
        if b >= d:
            j += 1
    return result


def _length(intervals):
    return sum(stop - start for start, stop in intervals)


def _tasks(root, windows):
    from graph_rsi.tools.profiler.time import _ns

    cores, waits = defaultdict(list), defaultdict(list)
    devices = set()
    # Kernel intervals have already passed the single-device check in prof_time.
    kernel = root / "kernel_details.csv"
    if kernel.is_file():
        rows = profile._rows(kernel, [], devices)
        try:
            next(rows, None)
        finally:
            rows.close()
    fields = ("Device_id", "stream_id", "kernel_type", "task_start(us)", "task_stop(us)")
    for row in profile._rows(root / "task_time.csv", fields, devices):
        kind = row["kernel_type"].strip().upper()
        if kind != _WAIT and kind not in _COMPUTE:
            continue
        start = _ns(row["task_start(us)"])
        stop = _ns(row["task_stop(us)"])
        if stop < start:
            raise ValueError("Negative task duration")
        if stop == start or stop <= windows[0][0] or start >= windows[-1][1]:
            continue
        stream = row["stream_id"].strip()
        if not re.fullmatch(r"[0-9]{1,12}", stream):
            raise ValueError("Invalid stream id")
        target = waits if kind == _WAIT else cores
        target[int(stream)].append((start, stop))
    # The dominant stream is determined by the union of compute time inside the
    # observed step windows. Inter-step and initialization work cannot win.
    durations = {stream: _length(_intersect(_union(rows), windows)) for stream, rows in cores.items()}
    if not sum(durations.values()):
        return {}, []
    stream = min(durations, key=lambda key: (-durations[key], key))
    info = dict(dominant_stream=stream, stream_compute_us=durations[stream] / 1000,
                stream_compute_share_pct=round(100 * durations[stream] / sum(durations.values()), 4))
    return info, _intersect(_union(waits[stream]), windows)


def _measure(communication, computation, waits):
    comm = _union(communication)
    wait_comm = _intersect(waits, comm)
    exposed = _length(comm) - _length(_intersect(comm, computation))
    wait_exposed = _length(wait_comm) - _length(_intersect(wait_comm, computation))
    return dict(comm_us=_length(comm) / 1000, exposed_us=exposed / 1000,
                wait_comm_us=_length(wait_comm) / 1000, wait_exposed_us=wait_exposed / 1000,
                wait_exposed_pct=round(100 * wait_exposed / exposed, 4) if exposed else None)


def build(root: Path, events: dict) -> dict:
    """Intersect observed EVENT WAIT intervals with HCCL, including exposed HCCL.

    No FX edge, wait target or recoverable speedup is inferred. Operators can
    overlap, so totals use the actual union rather than sums across operators.
    """
    root = Path(root)
    if not (root / "task_time.csv").is_file():
        return dict(available=False, reason="no_task_time")
    bounds = {s: (min(e[0] for e in rows), max(e[1] for e in rows))
              for s, rows in events.items() if rows}
    if not bounds:
        return dict(available=False, reason="no_timed_steps")
    windows = _union(bounds.values())
    try:
        info, waits = _tasks(root, windows)
    except (OSError, ValueError, csv.Error):
        return dict(available=False, reason="invalid_task_time")
    if not info:
        return dict(available=False, reason="no_compute_stream_in_steps")
    if not waits:
        return dict(available=False, **info, reason="no_event_wait_on_dominant_stream")

    steps, by_op = [], []
    all_compute, all_comm = [], []
    for step in sorted(bounds):
        start, stop = bounds[step]
        # Include a wait that began before the first kernel or spans steps.
        lo = max(0, bisect_left(waits, (start,)) - 1)
        active = _intersect(waits[lo:bisect_left(waits, (stop,))], [(start, stop)])
        compute, comm, ops = [], [], defaultdict(list)
        for a, b, op, is_comm in events[step]:
            if is_comm:
                comm.append((a, b))
                ops[op].append((a, b))
            else:
                compute.append((a, b))
        compute = _union(compute)
        steps.append(dict(step=step, wait_us=_length(active) / 1000, **_measure(comm, compute, active)))
        for op, intervals in ops.items():
            by_op.append(dict(step=step, op=op, **_measure(intervals, compute, active)))
        all_compute.extend(compute)
        all_comm.extend(comm)
    by_op.sort(key=lambda r: -r["exposed_us"])
    total = dict(wait_us=_length(waits) / 1000, **_measure(all_comm, _union(all_compute), waits))
    return dict(available=True, **info, basis="dominant_stream_event_wait_coincidence_only_nonadditive_by_op",
                total=total, step_count=len(steps), steps=steps[:4], op_step_count=len(by_op), by_op=by_op[:24])
