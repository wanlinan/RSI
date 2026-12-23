"""Bounded Ascend evidence for a single capture. Keep raw records on the host."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
import math
from pathlib import Path
import re

from graph_rsi.tools.profiler import operators, profile

_TRACE = dict(stage_us="Stage", compute_us="Computing", comm_us="Communication",
              exposed_us="Communication(Not Overlapped)", overlap_us="Overlapped",
              free_us="Free", bubble_us="Bubble", preparing_us="Preparing")
_HCCL = dict(elapse_ms="Elapse Time(ms)", transit_ms="Transit Time(ms)", wait_ms="Wait Time(ms)",
             sync_ms="Synchronization Time(ms)", idle_ms="Idle Time(ms)")
_COUNTERS = ("cube_utilization(%)", "aic_mac_ratio", "aiv_vec_ratio", "aic_mte2_ratio",
             "aiv_mte2_ratio", "aiv_mte3_ratio")


def _exports(folder):
    base = folder / "sampling" / "profile"
    if not base.is_dir():
        base = folder
    ranks = {}
    for p in base.glob("rank_*"):
        if p.is_dir() and re.fullmatch(r"rank_[0-9]{1,6}", p.name):
            rank = int(p.name[5:])
            if rank in ranks:
                raise ValueError("Ambiguous profiler rank")
            ranks[rank] = p
    exports = {}
    for rank, root in (ranks or {0: base}).items():
        choices = [p for p in (root, root / "ASCEND_PROFILER_OUTPUT",
                                *root.glob("*/ASCEND_PROFILER_OUTPUT"))
                   if any((p / fn).is_file() for fn in ("kernel_details.csv", "step_trace_time.csv",
                                                       "communication.json", "op_statistic.csv"))]
        if len(choices) > 1:
            raise ValueError("Ambiguous profiler capture")
        if choices:
            export = choices[0]
            # A bare export has historically meant rank zero. Never silently
            # relabel rank_N[/capture[/ASCEND_PROFILER_OUTPUT]] when given alone.
            if not ranks:
                resolved = export.resolve()
                for p in (resolved, resolved.parent, resolved.parent.parent):
                    tag = re.fullmatch(r"rank_([0-9]{1,6})", p.name)
                    if tag and int(tag[1]) != 0:
                        raise ValueError("For a nonzero rank, supply the parent containing rank_0 and rank_N")
                for db in export.glob("ascend_pytorch_profiler_*.db"):
                    tag = re.fullmatch(r"ascend_pytorch_profiler_([0-9]{1,6})\.db", db.name)
                    if tag and int(tag[1]) != 0:
                        raise ValueError("For a nonzero rank, supply the parent containing rank_0 and rank_N")
            exports[rank] = export
    if 0 not in exports:
        raise ValueError("Missing rank-zero profiler capture")
    return exports


def _step(raw):
    if not re.fullmatch(r"[0-9]{1,12}", raw.strip()):
        raise ValueError("Invalid step id")
    return int(raw)


def _optional(row, field):
    if row.get(field) is None or str(row[field]).strip() in ("", "N/A", "NA", "-"):
        return None
    value = profile._number(row, field)
    if value > 1e20:
        raise ValueError("Invalid metric")
    return value


def _percent(parts, total):
    return round(parts * 100 / total, 4) if total else None


def _trace(root, devices):
    path = root / "step_trace_time.csv"
    data = {}
    if path.is_file():
        for row in profile._rows(path, ["Step", "Stage"], devices):
            step = _step(row["Step"])
            fields = {k: _optional(row, name) for k, name in _TRACE.items()}
            stage = fields["stage_us"]
            if (not stage or step in data or len(data) >= 100_000
                    or (fields["exposed_us"] or 0) > stage):
                raise ValueError("Invalid stage duration or duplicate step")
            data[step] = fields
    return data


def _breakdown(trace):
    def summarize(rows):
        values = {k: round(sum(r[k] for r in rows), 3) if all(r[k] is not None for r in rows)
                  else None for k in _TRACE}
        exposed = values["exposed_us"]
        values["exposed_stage_pct"] = _percent(exposed, values["stage_us"]) if exposed is not None else None
        return values

    if not trace:
        return dict(available=False, reason="no_step_trace")
    return dict(available=True, source="step_trace_time.csv", step_count=len(trace),
                steps=[dict(step=s, **summarize([trace[s]])) for s in sorted(trace)[:6]],
                total=summarize(trace.values()))


def _all_rank_steps(traces, common):
    """Pool the complete shared scope before clipping any per-step display rows."""
    count = len(traces) * len(common)
    totals = {}
    for key in ("stage_us", "compute_us", "overlap_us", "exposed_us", "free_us"):
        values = (trace[step][key] for trace in traces.values() for step in common)
        # Missing observations cannot be treated as zero or removed from just
        # one denominator. Keep independent metrics when another is missing.
        if all(value is not None for value in values):
            totals[key] = math.fsum(trace[step][key] for trace in traces.values() for step in common)
        else:
            totals[key] = None
    overlap, exposed = totals["overlap_us"], totals["exposed_us"]
    ratio = _percent(overlap, overlap + exposed) if None not in (overlap, exposed) else None
    return dict(rank_steps=count, overlap_pct=ratio,
                **{"mean_" + key: round(value / count, 6) if value is not None else None
                   for key, value in totals.items()})


def _imbalance(traces):
    ranks = sorted(traces)
    common = set.intersection(*(set(trace) for trace in traces.values()))
    info = dict(ranks=ranks[:32], rank_count=len(ranks), common_steps=len(common))
    if len(ranks) < 2 or not common:
        return dict(**info, available=False, reason="single_rank" if len(ranks) < 2 else "no_common_steps")
    steps = []
    for step in sorted(common)[:8]:
        values = {r: traces[r][step]["stage_us"] for r in ranks}
        slow = max(values, key=values.get)
        lo, hi = min(values.values()), values[slow]
        exposed = traces[slow][step]["exposed_us"]
        steps.append(dict(step=step, min_stage_us=round(lo, 3), max_stage_us=round(hi, 3),
                          spread_pct_of_min=_percent(hi - lo, lo), slowest_rank=slow,
                          slowest_exposed_us=round(exposed, 3) if exposed is not None else None,
                          by_rank=[dict(rank=r, **{k: traces[r][step][k] for k in
                                   ("stage_us", "compute_us", "exposed_us", "overlap_us", "free_us")})
                                   for r in ranks[:8]]))
    return dict(**info, available=True, steps=steps,
                steps_truncated=len(common) > len(steps), ranks_truncated=len(ranks) > 8,
                all_rank_steps=_all_rank_steps(traces, common))


def _collective(name):
    match = re.match(r"(?:hcom_?|hccl_?)?([a-z0-9]{1,40})(?:_|@|$)", name, re.I | re.ASCII)
    op = match[1].lower() if match else ""
    return op if op in ("allgather", "allgatherv", "allreduce", "reducescatter", "reducescatterv",
                        "alltoall", "alltoallv", "alltoallvc", "broadcast", "reduce", "gather",
                        "scatter", "send", "receive", "recv", "barrier", "batchsendrecv") else "other"


def _hccl(root, steps):
    path = root / "communication.json"
    if not path.is_file():
        return dict(available=False, reason="no_communication_json")
    data = json.loads(path.read_bytes())
    totals = defaultdict(Counter)
    for key, groups in data.items():
        match = re.fullmatch(r"step([0-9]{1,12})", key)
        if not match or (steps and int(match[1]) not in steps):
            continue
        for group in ("collective", "p2p"):
            for name, obj in groups.get(group, {}).items():
                # Summary rows in this file repeat the individual events.
                if name.lower().startswith("total") or "Communication Time Info" not in obj:
                    continue
                stats = obj["Communication Time Info"]
                total = totals[_collective(name)]
                total["calls"] += 1
                for k, label in _HCCL.items():
                    value = _optional(stats, label)
                    if value is not None:
                        total[k] += value
                        total[k + "_n"] += 1
    if not totals:
        return dict(available=False, reason="no_matching_hccl_events")
    rows = [dict(op=op, calls=t["calls"], **{
        k: round(t[k], 4) if t[k + "_n"] == t["calls"] else None for k in _HCCL
    }) for op, t in totals.items()]
    rows.sort(key=lambda r: -(r["elapse_ms"] or 0))
    return dict(available=True, basis="event_sums_ms", op_count=len(rows), by_op=rows[:12])


def _ns(value):
    # Keep sub-microsecond precision when parsing epoch-sized timestamps.
    try:
        us = Decimal(value.strip())
    except InvalidOperation as exc:
        raise ValueError("Invalid time") from exc
    if not us.is_finite() or us < 0 or us > 10**18:
        raise ValueError("Invalid time")
    return round(us * 1000)


def _safe(value, pattern, maximum=48):
    value = value.strip().strip('"')
    if not value or value == "N/A":
        return None
    return value if len(value) <= maximum and re.fullmatch(pattern, value, re.ASCII) else "?"


def _kernels(root, devices, steps, *, rank=0, signals=None):
    events = defaultdict(list)
    stats = defaultdict(Counter)
    path = root / "kernel_details.csv"
    if not path.is_file():
        return events, stats, 0
    skipped = 0
    for row in profile._rows(path, ["Type", "Duration(us)", "Accelerator Core"], devices):
        step = row.get("Step Id", "").strip()
        if step in ("", "N/A", "-1") or not row.get("Start Time(us)", "").strip():
            skipped += 1
            continue
        step = _step(step)
        if steps and step not in steps:
            skipped += 1
            continue
        comm = row["Accelerator Core"].strip().upper() == "COMMUNICATION"
        if rank and comm:
            continue
        start = _ns(row["Start Time(us)"])
        duration = _ns(row["Duration(us)"])
        if not duration:
            continue
        if signals is not None and not comm:
            signals.add(rank, step, row, duration)
        if rank:  # Only rank zero needs the full timeline and hardware counters.
            continue
        raw = row["Type"].strip()
        if comm:
            op = _collective(raw)
            if op == "other":
                op = _collective(row.get("Name", ""))
        else:
            op = _safe(raw, r"[\w.:-]+") or "?"
            key = (op, _safe(row.get("Input Shapes", ""), r"[-0-9,; ?\[\]]+", 80),
                   _safe(row.get("Input Data Types", ""), r"[A-Z0-9_; ]+"))
            total = stats[key]
            if len(stats) > 65536:
                raise ValueError("Too many kernel signatures")
            total["calls"] += 1
            total["duration"] += duration
            for metric in _COUNTERS:
                value = _optional(row, metric)
                if value is not None:
                    total[metric] += value * duration
                    total[metric + "_ns"] += duration
        events[step].append((start, start + duration, op, comm))
    return events, stats, skipped


def _hardware(stats):
    if not stats:
        return dict(available=False, reason="no_compute_kernels")
    hot = []
    measured = set()
    for (op, shape, dtype), t in sorted(stats.items(), key=lambda kv: -kv[1]["duration"])[:12]:
        means = {}
        for k in _COUNTERS:
            if t[k + "_ns"]:
                means[k] = round(t[k] / t[k + "_ns"], 5)
                measured.add(k)
        hot.append(dict(op=op, shape=shape, dtype=dtype, calls=t["calls"],
                        summed_us=t["duration"] / 1000, counters=means))
    return dict(available=True, basis="duration_weighted_observed_samples", hot=hot,
                missing_hot_counters=sorted(set(_COUNTERS) - measured))


def _sweep(step, events):
    """Integrate each elementary time interval once, even on concurrent streams."""
    endpoints = []
    totals = Counter()
    ops = defaultdict(Counter)
    for start, end, name, comm in events:
        endpoints.extend(((start, 1, name, comm), (end, -1, name, comm)))
        if comm:
            ops[name]["calls"] += 1
            totals["calls"] += 1

    endpoints.sort()
    active = Counter()
    computing = 0
    gaps = []
    runs = defaultdict(list)
    origin = previous = endpoints[0][0]
    left = None
    for timestamp, change, name, comm in endpoints:
        dt = timestamp - previous
        if dt:
            if computing:
                totals["compute_us"] += dt
            if active:
                component = "overlap_us" if computing else "exposed_us"
                totals[component] += dt
                for op in active:
                    ops[op][component] += dt
                    if not computing:
                        if runs[op] and runs[op][-1][1] == previous:
                            runs[op][-1][1] = timestamp
                        else:
                            runs[op].append([previous, timestamp])
            elif not computing:
                gaps.append(dict(step=step, start_offset_us=(previous - origin) / 1000,
                                 gap_us=dt / 1000, before=left, after=name))
        if comm:
            active[name] += change
            if not active[name]:
                del active[name]
        else:
            computing += change
        if change < 0:
            left = name
        previous = timestamp
    # Adjacent compute operators provide evidence for follow-up graph queries.
    # Device chronology alone cannot prove a dependency between these events.
    starts = [(ts, op) for ts, delta, op, comm in endpoints if not comm and delta > 0]
    ends = [(ts, op) for ts, delta, op, comm in endpoints if not comm and delta < 0]
    samples = []
    for op, intervals in runs.items():
        a, b = max(intervals, key=lambda pair: pair[1] - pair[0])
        i = bisect_right(ends, (a, "\uffff"))
        j = bisect_left(starts, (b, ""))
        samples.append(dict(step=step, op=op, start_offset_us=(a - origin) / 1000,
                            exposed_us=(b - a) / 1000,
                            prev_compute=ends[i - 1][1] if i else None,
                            next_compute=starts[j][1] if j < len(starts) else None))
    return totals, ops, gaps, samples


def _intervals(t, compute=False):
    exposed, overlap = t["exposed_us"], t["overlap_us"]
    comm = exposed + overlap
    row = dict(calls=t["calls"], comm_us=comm / 1000, exposed_us=exposed / 1000,
               overlap_us=overlap / 1000, overlap_pct=_percent(overlap, comm))
    if compute:
        row["compute_us"] = t["compute_us"] / 1000
    return row


def _window(events, skipped):
    if not events:
        missing = dict(available=False, reason="no_timed_steps", skipped_rows=skipped)
        return missing, missing.copy()
    total = Counter()
    steps, gaps, by_op, samples = [], [], [], []
    for s in sorted(events):
        stats, ops, idle, windows = _sweep(s, events[s])
        total.update(stats)
        steps.append(dict(step=s, **_intervals(stats, compute=True)))
        for op, values in ops.items():
            by_op.append(dict(step=s, op=op, **_intervals(values)))
        gaps.extend(idle)
        samples.extend(windows)
    by_op.sort(key=lambda r: -r["exposed_us"])
    gaps.sort(key=lambda r: -r["gap_us"])
    samples.sort(key=lambda r: -r["exposed_us"])
    info = dict(available=True, step_count=len(events), skipped_rows=skipped)
    comm = dict(**info, basis="step_interval_union_nonadditive_by_op", total=_intervals(total, True),
                steps=steps[:4], by_op=by_op[:24], op_step_count=len(by_op))
    timeline = dict(**info, basis="between_recorded_kernels_within_step", gap_count=len(gaps),
                    gap_us=round(sum(r["gap_us"] for r in gaps), 3), gaps=gaps[:5],
                    longest_exposed_by_step_op=samples[:5])
    return comm, timeline


def build(folder: Path) -> dict:
    """Summarize rank zero. Compare durations only for step IDs shared across ranks."""
    exports = _exports(Path(folder))
    root = exports[0]
    devices = {rank: set() for rank in exports}
    traces = {rank: _trace(p, devices[rank]) for rank, p in exports.items()}
    trace = traces[0]
    signals = operators.Signals(traces)
    events, stats, skipped = _kernels(root, devices[0], trace, signals=signals)
    for rank, path in sorted(exports.items()):
        if rank and not signals.reason:
            try:
                _kernels(path, devices[rank], signals.steps, rank=rank, signals=signals)
            except (OSError, ValueError, ArithmeticError, csv.Error):
                signals.reason = "invalid_peer_export"
    communication, timeline = _window(events, skipped)
    from graph_rsi.tools.profiler import stream as prof_stream
    timeline["stream_wait"] = prof_stream.build(root, events)
    communication["hccl"] = _hccl(root, trace or events)
    imbalance = _imbalance(traces)
    if imbalance["available"]:
        common = set.intersection(*(set(t) for t in traces.values()))
        comparison = []
        for rank, path in sorted(exports.items())[:8]:
            data = _hccl(path, common)
            if data["available"]:
                comparison.append(dict(rank=rank, by_op=[{k: row[k] for k in
                                       ("op", "calls", "elapse_ms", "wait_ms", "transit_ms")}
                                       for row in data["by_op"][:5]]))
        imbalance.update(hccl_by_rank=comparison, hccl_basis="event sums in ms on common steps, nonadditive")
    return dict(step_breakdown=dict(rank=0, **_breakdown(trace)),
                communication=dict(rank=0, **communication), timeline=dict(rank=0, **timeline),
                kernel_hardware=dict(rank=0, **_hardware(stats), operator_signals=signals.summary()),
                rank_imbalance=dict(rank=0, **imbalance))
