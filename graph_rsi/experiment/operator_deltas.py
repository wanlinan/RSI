"""Read-only kernel signature contrasts for a bound eight-rank profile pair."""
from __future__ import annotations

import csv
import re
from statistics import fmean

from graph_rsi.agents import lead_prof
from graph_rsi.experiment import storage
from graph_rsi.experiment.records import load
from graph_rsi.tools.profiler import time as prof_time


_FIELDS = ("Step Id", "Device_id", "Accelerator Core", "Type", "Input Shapes", "Input Data Types", "Duration(us)")
_DTYPE = re.compile(r"(?:DT_)?(?:BOOL|U?INT(?:4|8|16|32|64)|BF16|BFLOAT16|FLOAT(?:16|32|64)?|DOUBLE)")
_TYPE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,47}")
# Empty input slots denote scalar arguments, including trailing mask fill values.
_SHAPE = re.compile(r";*[0-9]+(?:(?:,|;+)[0-9]+)*;*")


def _paths(out, folders):
    devices = load(out / "mission.json")["device"]["devices"].split(",")
    paths, common = [], None
    for folder in folders:
        for rank, device in enumerate(devices):
            files = lead_prof._files(folder, rank)
            trace, kernel = files["step_trace_time.csv"], files["kernel_details.csv"]
            if trace.stat().st_size > 64 << 10 or kernel.stat().st_size > 24 << 20:
                raise ValueError("Capture exceeds scan limit")
            observed = set()
            steps = set(prof_time._trace(trace.parent, observed))
            if observed != {device} or not steps:
                raise ValueError("Wrong device or missing steps")
            common = steps if common is None else common & steps
            paths.append((kernel, device))
    if len(paths) != 16 or not 1 <= len(common) <= 4:
        raise ValueError("Missing or oversized common trace")
    return paths, sorted(common)


def _scan(path, device, steps):
    """One pass per file. Keep only one count and duration per signature and step."""
    columns = lead_prof._columns(path)
    indexes = [columns.index(k) for k in _FIELDS]
    table = {step: {} for step in steps}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        next(reader)
        for i, row in enumerate(reader):
            if i >= 80000 or len(row) != len(columns):
                raise ValueError("Invalid or oversized kernel table")
            step, actual, core, op, shape, dtype, raw = (row[j].strip() for j in indexes)
            if actual != device:
                raise ValueError("Kernel device mismatch")
            if core == "COMMUNICATION" or step in ("", "-1", "N/A"):
                continue
            step = prof_time._step(step)
            if step not in table:
                continue
            duration = float(raw)
            if not 0 <= duration <= 1e12:
                raise ValueError("Invalid kernel duration")
            shape = shape.strip('"')
            if len(shape) > 80 or not _TYPE.fullmatch(op) or not _SHAPE.fullmatch(shape):
                continue
            group = table[step]
            key = op, shape, dtype if len(dtype) <= 80 else ""
            calls, elapsed = group.get(key, (0, 0.0))
            group[key] = calls + 1, elapsed + duration
            if len(group) > 4096:
                raise ValueError("Too many kernel signatures")
    return [table[step] for step in steps]


def _summary(rows):
    times = [r[1] / 1000 for r in rows]
    peak = max(times)
    return dict(mean_ms=round(fmean(times), 6), max_ms=round(peak, 6), max_rank=times.index(peak))


def _signatures(tables):
    """Keep complete per-type measurements. A partial capture cannot prove a change."""
    groups = {}
    snapshots = [step for rank in tables for step in rank]
    for signature in set().union(*snapshots):
        op, shape, dtype = signature
        key = op, shape
        if (dtype.count(";") != shape.count(";") or not all(_DTYPE.fullmatch(t) for t in dtype.split(";"))
                or any(signature not in step for step in snapshots)):
            groups[key] = None
        elif groups.setdefault(key, {}) is not None:
            groups[key][dtype] = [[step[signature] for step in ranks] for ranks in zip(*tables, strict=True)]
    return groups


def _unpaired(key, data, types, steps):
    for dtype in types:
        samples = [dict(step=i, calls=[v[0] for v in rows], **_summary(rows))
                   for i, rows in zip(steps, data[dtype], strict=True)]
        yield dict(op=key[0], shape=key[1], dtype=dtype, steps=samples)


def _contrast(key, dtypes, sides, steps):
    results = []
    for step, before, after in zip(steps, *sides, strict=True):
        counts = [r[0] for r in before]
        if counts != [r[0] for r in after]:
            return
        a, b = _summary(before), _summary(after)
        results.append(dict(step=step, calls_per_rank=counts[0] if len(set(counts)) == 1 else counts,
                            parent=a, candidate=b, delta_mean_ms=round(b["mean_ms"] - a["mean_ms"], 6),
                            delta_max_ms=round(b["max_ms"] - a["max_ms"], 6)))
    return dict(op=key[0], shape=key[1], parent_dtype=dtypes[0], candidate_dtype=dtypes[1], steps=results)


def _count_change(key, dtype, sides):
    """A repeated signature can shrink without disappearing. Compare totals, not individual calls."""
    samples = [[v for step in side for v in step] for side in sides]
    counts = [{v[0] for v in sample} for sample in samples]
    if counts[0] == counts[1] or any(len(c) != 1 for c in counts):
        return
    before, after = [round(fmean(us for _, us in sample) / 1000, 6) for sample in samples]
    return dict(op=key[0], shape=key[1], dtype=dtype,
                parent_calls=samples[0][0][0], candidate_calls=samples[1][0][0],
                parent_ms=before, candidate_ms=after, delta_ms=round(after - before, 6))


def compare(out, trial_id):
    """Optional diagnosis only. Never impute missing rank data or affect acceptance."""
    try:
        out = storage.ledger(out)
        captures = lead_prof._captures(out, trial_id)
        (parent, a), (candidate, b) = captures["parent"], captures["candidate"]
        paths, steps = _paths(out, (a, b))
        tables = [_scan(path, device, steps) for path, device in paths]
        if any(not step for rank in tables for step in rank):
            return dict(available=False, reason="missing_or_invalid_profile_pair")
        a, b = _signatures(tables[:8]), _signatures(tables[8:])
        matches, changes = [], {"parent_only": [], "candidate_only": []}
        counts = []
        for key in a.keys() | b.keys():
            left, right = a.get(key, {}), b.get(key, {})
            if left is None or right is None:
                continue
            # Only compare across types when each side has a single unambiguous type.
            if len(left) == len(right) == 1:
                pairs = [(next(iter(left)), next(iter(right)))]
            else:
                pairs = [(dt, dt) for dt in left.keys() & right.keys()]
                changes["parent_only"].extend(_unpaired(key, left, left.keys() - right.keys(), steps))
                changes["candidate_only"].extend(_unpaired(key, right, right.keys() - left.keys(), steps))
            for pair in pairs:
                row = _contrast(key, pair, (left[pair[0]], right[pair[1]]), steps)
                if row:
                    change = max(max(abs(r["delta_mean_ms"]), abs(r["delta_max_ms"])) for r in row["steps"])
                    matches.append((pair[0] == pair[1], left.keys() == right.keys(), -change, key, pair, row))
                elif pair[0] == pair[1]:
                    changed = _count_change(key, pair[0], (left[pair[0]], right[pair[1]]))
                    if changed:
                        counts.append(changed)
        for name, rows in changes.items():
            rows.sort(key=lambda r: (-max(s["mean_ms"] for s in r["steps"]), r["op"], r["shape"], r["dtype"]))
            changes[name] = rows[:3]
        if counts:
            counts.sort(key=lambda r: (-abs(r["delta_ms"]), r["op"], r["shape"], r["dtype"]))
            changes["count_changes"] = dict(
                steps=steps, signatures=len(counts), largest=counts[:4],
                delta_ms=round(sum(r["delta_ms"] for r in counts), 6),
                basis="Stable counts per rank per step, same op, shape and dtype. Mean summed kernel ms per "
                      "rank-step, candidate minus parent, across all such changes. Not time saved on the critical path.")
        if not matches and not any(changes.values()):
            return dict(available=False, reason="no_matched_signatures")
        return dict(available=True, diagnostic_only=True, parent_profile=parent, candidate_profile=candidate,
                    rows=[m[-1] for m in sorted(matches)[:3]], changes=changes,
                    basis="Per-rank kernel duration sums, candidate minus parent. Changes are unpaired signatures "
                          "seen on only one side across all ranks and steps. Kernel peaks and sums are not step gains.")
    except (OSError, ValueError, KeyError, AttributeError, TypeError, ArithmeticError, csv.Error, StopIteration):
        return dict(available=False, reason="missing_or_invalid_profile_pair")
