"""Rank-zero logical FX live ranges and separately measured allocator evidence.

The two sources have different units, coverage and clocks. No FX position is
silently joined to a profiler timestamp, and no size is a reservation forecast.
"""
from __future__ import annotations

import csv
from decimal import Decimal, InvalidOperation
import heapq
import json
from pathlib import Path
import re

from graph_rsi.tools.profiler import fx, time as prof_time


def _live(rows):
    """Inclusive output birth to last observed use, extended across aliases/waits."""
    inputs, users = fx._edges(rows)
    barriers = [fx._barrier(row) for row in rows]
    roots, lives, gathers = [], {}, []
    ambiguous = 0
    for i, row in enumerate(rows):
        barrier = barriers[i]
        sources = set().union(*(roots[j] for j in inputs[i]))
        for root in sources:
            life = lives[root]
            life["last"] = max(i, life["last"])
            if barrier == "storage_free":
                life.setdefault("free", i)
        # Ignore external inputs and persistent storage. An alias to either
        # cannot by itself create a new storage allocation.
        if row.get("op") in ("placeholder", "get_attr", "output") or barrier == "storage_free":
            roots.append(set())
            continue
        if barrier in ("wait", "mutation") or fx._alias(row) or row.get("mutable"):
            if len(inputs[i]) > 1 or row.get("mutable"):
                ambiguous += 1
            roots.append(sources)
            for root in sources:
                lives[root]["aliases"] += int(barrier != "wait")
            continue
        if str(row.get("device", "")).startswith("cpu"):
            roots.append(set())
            continue
        size = fx._bytes(row)
        wait = users[i][0] if len(users[i]) == 1 else None
        if (barrier == "collective" and wait is not None and barriers[wait] == "wait"
                and inputs[wait] == [i]):
            # A collective may still consume its source until the wait.
            for root in sources:
                lives[root]["last"] = max(lives[root]["last"], wait)
            tag = row.get("comm_type")
            if (tag in fx._FSDP and row["target"].removesuffix(".default")
                    == "_c10d_functional." + fx._FSDP[tag]):
                size = fx._payload(rows, inputs, i, wait)
                if tag.startswith("fsdp_all_gather"):
                    gathers.append((i, wait))
        roots.append({i})
        lives[i] = dict(start=i, last=i, aliases=0, size=size)

    changes = [0] * (len(rows) + 1)
    for i, life in lives.items():
        size = life["size"] or 0
        changes[i] += size
        changes[life["last"] + 1] -= size
    active = 0
    curve = []
    for delta in changes[:-1]:
        active += delta
        curve.append(active)
    peak = max(curve)
    pos = curve.index(peak)
    at_peak = sorted((v for v in lives.values() if v["start"] <= pos <= v["last"] and v["size"]),
                     key=lambda v: -v["size"])
    windows = []
    for i, w in gathers:
        site = fx._opportunity(rows, inputs, users, barriers, i, w)
        start = site["earliest_start"]
        life = lives[i]
        size = life["size"]
        # A private preparation moved with its launch also has a changed
        # lifetime. Avoid forecasting that combined rewrite from payload alone.
        if start < i and site["advance_compute"] and not site["private_prepare"]:
            before = max(curve[start:i])
            windows.append(dict(launch=i, wait=w, kind=site["kind"], output_bytes=size,
                                earliest_start=start, advance_compute=site["advance_compute"],
                                window_peak_known_bytes=before, free=life.get("free"), last=life["last"],
                                aliases=life["aliases"],
                                forecast_peak_delta_bytes=None if size is None else max(0, before + size - peak)))
    # Don't let a repeated tiny forward gather drown out large or backward sites.
    # Include the heaviest lifetime extension and a low-cost long window for each phase.
    selected = {}
    for kind in sorted({v["kind"] for v in windows}):
        group = [v for v in windows if v["kind"] == kind]
        for key in (lambda v: v["forecast_peak_delta_bytes"] or 0,
                    lambda v: (v["output_bytes"] or 0) * (v["launch"] - v["earliest_start"]),
                    lambda v: v["advance_compute"], lambda v: v["output_bytes"] or 0):
            item = max(group, key=key)
            selected[item["launch"]] = item
    for item in sorted(windows, key=lambda v: -v["advance_compute"]):
        selected[item["launch"]] = item
    summary = dict(available=True, rank=0, peak_known_bytes=peak, peak_position=pos,
                   unknown_sizes=sum(v["size"] is None for v in lives.values()),
                   ambiguous_aliases=ambiguous, tracked_outputs=len(lives),
                   potential_read_after_free=sum(v.get("free", v["last"]) < v["last"] for v in lives.values()),
                   at_peak=[dict(v, op=fx._symbol(rows[v["start"]]["target"])) for v in at_peak[:6]],
                   window_count=len(windows), gather_count=len(gathers),
                   windows=list(selected.values())[:10],
                   basis="Static logical FX output bytes through last alias use or explicit free, including "
                         "inputs held to wait. Excludes external, unknown, workspace and cached storage. "
                         "Windows model one earlier launch each. No allocator or timing prediction.")
    return summary, curve, [(rows[i]["name"], lives[i]["size"], w-i) for i, w in gathers]


def compare(before, after):
    """Compare the same FX node identities, even when their indices shift."""
    a, x, first = _live(before)
    b, y, second = _live(after)
    old = {r["name"]: v for r, v in zip(before, x)}
    spans = {name: n for name, _, n in first}
    extended = [(size, n - spans[name]) for name, size, n in second if n > spans[name]]
    return dict(before_peak_known_bytes=a["peak_known_bytes"], after_peak_known_bytes=b["peak_known_bytes"],
                peak_delta_bytes=b["peak_known_bytes"] - a["peak_known_bytes"],
                excess_bytes_at_same_node=max(0, max(v - old[r["name"]] for r, v in zip(after, y))),
                extended_gathers=len(extended), unknown_extended=sum(size is None for size, _ in extended),
                max_extended_output_bytes=max((s for s, _ in extended if s is not None), default=None),
                extra_byte_nodes=sum((s or 0) * n for s, n in extended), unknown_sizes=b["unknown_sizes"],
                potential_read_after_free=b["potential_read_after_free"],
                basis="Logical FX bytes only. Byte-nodes are size times added launch-to-wait positions.")


def _number(row, key):
    value = Decimal(row[key].strip())
    if not value.is_finite() or not 0 <= value <= 10**21:
        raise ValueError("Invalid memory field")
    return value


def _records(path, component=None):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            device = row["Device Type"].strip()
            if not re.fullmatch(r"NPU:[0-9]{1,6}", device):
                continue
            if component and row["Component"].strip() != component:
                continue
            yield device, row


def _curve(root):
    device = last = origin = prior = None
    allocated = reserved = points = jump = 0
    largest = None
    for key, row in _records(root / "memory_record.csv", "PTA"):
        stamp = _number(row, "Timestamp(us)")
        if device is not None and (key != device or stamp < last):
            raise ValueError("Ambiguous memory series")
        if origin is None:
            origin = stamp
        device, last = key, stamp
        a = _number(row, "Total Allocated(MB)")
        r = _number(row, "Total Reserved(MB)")
        allocated, reserved = max(allocated, a), max(reserved, r)
        if prior is not None and r - prior > jump:
            jump = r - prior
            largest = dict(offset_us=float(stamp - origin), increase_mb=float(jump),
                           allocated_mb=float(a), reserved_mb=float(r))
        prior = r
        points += 1
    return dict(points=points, allocated_peak_mb=float(allocated), reserved_peak_mb=float(reserved),
                largest_reserve_jump=largest) if points else {}


def _blocks(root, rank):
    """Only aggregate individual allocation lifetimes, never device pointers."""
    for _, row in _records(root / "operator_memory.csv"):
        size = _number(row, "Size(KB)")
        start = _number(row, "Allocation Time(us)")
        end = row["Release Time(us)"].strip()
        duration = None if end in ("", "N/A", "NA", "-") else _number(row, "Release Time(us)") - start
        if duration is not None and duration < 0:
            raise ValueError("Invalid release")
        yield dict(rank=rank, size_kb=float(size), duration_us=float(duration) if duration is not None else None,
                   op=fx._symbol(row["Name"].strip()))


def _measured(folder):
    try:
        exports = prof_time._exports(folder)
    except ValueError as exc:
        if "Missing rank-zero" not in str(exc):
            raise
        exports = {0: folder / "ASCEND_PROFILER_OUTPUT" if (folder / "ASCEND_PROFILER_OUTPUT").is_dir()
                   else folder}
    curves, blocks, invalid = [], [], []
    for rank, root in sorted(exports.items())[:8]:
        for filename in ("memory_record.csv", "operator_memory.csv"):
            if not (root / filename).is_file():
                continue
            try:
                if filename == "memory_record.csv":
                    values = _curve(root)
                    if values:
                        curves.append(dict(rank=rank, **values))
                else:
                    blocks.extend(heapq.nlargest(6, _blocks(root, rank), key=lambda b: b["size_kb"]))
            except (KeyError, AttributeError, ValueError, InvalidOperation, csv.Error, OSError):
                invalid.append(dict(rank=rank, file=filename))
    ok = bool(curves or blocks)
    return dict(available=ok, reason=None if ok else "invalid_memory_export" if invalid else "no_npu_memory_rows",
                by_rank=curves, largest_blocks=sorted(blocks, key=lambda b: -b["size_kb"])[:8], invalid=invalid,
                basis="Profiler CSV units, PTA per device only. Operator rows are allocations, not cache blocks. "
                      "No samples imply no peak estimate. No FX-to-time mapping.")


def build(folder: Path):
    folder = Path(folder)
    graph = folder / "rank-0-graph.json"
    static = dict(available=False, reason="missing_rank_zero_graph")
    if graph.is_file():
        rows = json.loads(graph.read_bytes())
        if not isinstance(rows, list) or not rows:
            raise ValueError("Invalid FX graph")
        static = _live(rows)[0]
    observed = _measured(folder)
    return dict(available=static["available"] or observed["available"], fx=static, measured=observed)
