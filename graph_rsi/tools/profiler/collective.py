"""Match HCCL collectives by identity, not timestamp, duration or sorted position."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from statistics import fmean

from graph_rsi.tools.profiler import time as prof_time

_NAME = re.compile(r"((?:hcom|hccl)_[A-Za-z0-9]{1,40}__[0-9]{1,20}_([0-9]{1,16})_[0-9]{1,8})@([0-9]{1,20})")
_FIELDS = ("wait_ms", "transit_ms", "sync_ms")


def _metadata(root, rank):
    """The optional profiler DB supplies communicator size, not a global clock."""
    paths = list(root.glob("ascend_pytorch_profiler_*.db"))
    if len(paths) > 1:
        return None
    if not paths:
        return {}
    try:
        uri = paths[0].resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            if db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP").fetchall() != [(rank,)]:
                return None
            rows = db.execute(
                "SELECT s.value, o.rankSize, o.count, o.dataType FROM COMMUNICATION_OP o "
                "JOIN STRING_IDS s ON o.opName=s.id")
            meta = {}
            for name, size, count, dtype in rows:
                if (name in meta or type(size) is not int or size < 1
                        or any(x is not None and (type(x) is not int or x < 0) for x in (count, dtype))):
                    return None
                meta[name] = (size, count, dtype)
            return meta
    except sqlite3.DatabaseError:
        # Some Ascend exports have only communication.json or a different DB schema.
        return {}


def _unique(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate HCCL key")
    return result


def _stats(obj):
    info = obj.get("Communication Time Info", {})
    return tuple(prof_time._optional(info, prof_time._HCCL[key]) for key in _FIELDS)


def _read(exports, steps):
    members, calls, seen = defaultdict(set), defaultdict(dict), 0
    for rank, path in sorted(exports.items()):
        lookup = _metadata(path, rank)
        if lookup is None:
            raise ValueError("Ambiguous rank metadata")
        contents = json.loads((path / "communication.json").read_bytes(), object_pairs_hook=_unique)
        for step in steps:
            for key, obj in contents.get(f"step{step}", {}).get("collective", {}).items():
                if key.lower().startswith("total"):
                    continue
                seen += 1
                match = _NAME.fullmatch(key)
                if not match or prof_time._collective(key) == "other":
                    continue
                name, number, group = match.groups()
                members[group].add(rank)
                call = calls[step, group, int(number)]
                # A repeated slot with another op or discriminator cannot be paired.
                if rank in call:
                    raise ValueError("Ambiguous HCCL slot")
                call[rank] = (name, lookup.get(name), _stats(obj))
    return members, calls, seen


def _mean(xs):
    return round(fmean(xs), 6) if None not in xs else None


def _matched(members, calls):
    for (step, group, sequence), rows in sorted(calls.items()):
        ranks = sorted(rows)
        if len(rows) < 2 or rows.keys() != members[group] or len({v[0] for v in rows.values()}) != 1:
            continue
        stamps = [v[1] for v in rows.values() if v[1] is not None]
        if any(stamp[0] != len(ranks) for stamp in stamps):
            continue
        op = prof_time._collective(rows[ranks[0]][0])
        # Variable-count collectives can legitimately carry different per-rank counts.
        uniform = len(set(stamps)) == 1 and len(stamps) == len(ranks)
        if not op.endswith(("v", "vc")) and len(set(stamps)) > 1:
            continue
        wait, transit, sync = map(list, zip(*(rows[r][2] for r in ranks)))
        if None in wait:
            continue
        lo, hi = min(wait), max(wait)
        yield dict(step=step, op=op, group=group, sequence=sequence,
                   ranks=ranks, size_verified=len(stamps) == len(ranks),
                   element_count=stamps[0][1] if uniform else None,
                   dtype_code=stamps[0][2] if uniform else None,
                   wait_ms=wait, transit_ms=transit, sync_ms=sync, spread_ms=round(hi - lo, 6),
                   max_wait_rank=ranks[wait.index(hi)] if wait.count(hi) == 1 else None,
                   min_wait_rank=ranks[wait.index(lo)] if wait.count(lo) == 1 else None)


def _summaries(rows, steps, calls):
    by_op = defaultdict(list)
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by_op[row["step"], row["op"]].append(row)
        groups[row["group"]][row["step"]].append(row)
    totals = []
    for (step, op), events in by_op.items():
        means = {"mean_" + key: _mean([x for r in events for x in r[key]]) for key in _FIELDS}
        totals.append(dict(step=step, op=op, calls=len(events), **means,
                           max_spread_ms=max(r["spread_ms"] for r in events)))
    # Never shift a slot because one member's first/last event was dropped.
    seen = defaultdict(int)
    for _, group, _ in calls:
        seen[group] += 1
    recurring = []
    for group, records in groups.items():
        # Ordinals are comparable across steps only for complete consecutive signatures.
        if (len(steps) < 2 or records.keys() != set(steps)
                or sum(map(len, records.values())) != seen[group]):
            continue
        series = [records[s] for s in steps]
        if any([r["sequence"] - rs[0]["sequence"] for r in rs] != list(range(len(rs))) for rs in series):
            continue
        if len({tuple((r["op"], r["element_count"], r["dtype_code"]) for r in rs) for rs in series}) != 1:
            continue
        for slot, same in enumerate(zip(*series)):
            for row in same:
                row["slot"] = slot
            recurring.append(dict(group=group, op=same[0]["op"], slot=slot,
                                  size_verified=all(r["size_verified"] for r in same),
                                  element_count=same[0]["element_count"], dtype_code=same[0]["dtype_code"],
                                  sequences=[r["sequence"] for r in same],
                                  spread_ms=[r["spread_ms"] for r in same],
                                  min_spread_ms=min(r["spread_ms"] for r in same),
                                  min_wait_ranks=[r["min_wait_rank"] for r in same]))
    totals.sort(key=lambda r: -r["max_spread_ms"])
    recurring.sort(key=lambda r: -r["min_spread_ms"])
    return totals, recurring


def build(folder: Path) -> dict:
    """Duration differences are skew signals, not proven blockers or additive savings."""
    exports = prof_time._exports(Path(folder))
    info = dict(rank_count=len(exports), available=False)
    if not 2 <= len(exports) <= 32:
        return dict(**info, reason="need_2_to_32_ranks")
    if any(not (p / "communication.json").is_file() for p in exports.values()):
        return dict(**info, reason="missing_communication_json")
    common = set.intersection(*(set(prof_time._trace(p, set())) for p in exports.values()))
    steps = sorted(common)[:8]
    info.update(common_steps=steps, common_step_count=len(common))
    if not steps:
        return dict(**info, reason="no_common_steps")
    try:
        members, calls, seen = _read(exports, steps)
        rows = list(_matched(members, calls))
    except (ValueError, TypeError, AttributeError, OSError):
        return dict(**info, reason="invalid_or_ambiguous_collective_data")
    info.update(matched_events=len(rows), verified_events=sum(r["size_verified"] for r in rows),
                unmatched_rank_events=seen - sum(len(r["ranks"]) for r in rows))
    if not rows:
        return dict(**info, reason="no_matched_collectives")
    totals, recurring = _summaries(rows, steps, calls)
    rows.sort(key=lambda r: -r["spread_ms"])
    info.update(available=True, basis="exact_step_group_hcom_name_ms_no_clock_alignment",
                by_op=totals[:24], op_step_count=len(totals), hotspots=rows[:8],
                recurring=recurring[:6], recurring_count=len(recurring))
    return info
