"""Trace *possible* cross-group causes of HCCL waits without aligning device clocks."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path
import sqlite3

from graph_rsi.tools.profiler import collective


def _timeline(root, rank, step):
    """Only compare spans on one rank, in a single unambiguous device step."""
    paths = list(root.glob("ascend_pytorch_profiler_*.db"))
    if len(paths) != 1 or paths[0].is_symlink():
        return {}
    uri = paths[0].resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        if db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP").fetchall() != [(rank,)]:
            return {}
        bounds = db.execute("SELECT startNs,endNs FROM STEP_TIME WHERE id=?", (step,)).fetchall()
        if len(bounds) != 1 or any(type(t) is not int for t in bounds[0]):
            return {}
        lo, hi = bounds[0]
        spans = {}
        for name, start, end in db.execute(
                "SELECT s.value,o.startNs,o.endNs FROM COMMUNICATION_OP o JOIN STRING_IDS s ON s.id=o.opName"):
            if type(start) is int and type(end) is int and lo <= start < end <= hi:
                if name in spans:
                    return {}
                spans[name] = (start, end)
        return spans


def _prior(events, local, rank, current, spans, hop):
    """Describe overlaps separately. Only follow a unique previous completion."""
    target = events[current]
    if target["name"] not in spans:
        return None, "missing_rank_local_timeline"
    start, _ = spans[target["name"]]
    completed, concurrent = [], []
    for key, entries in local.items():
        if key[1] == target["group"] or rank not in entries:
            continue
        name = entries[rank][0]
        if name not in spans:
            continue
        a, b = spans[name]
        if b <= start:
            # An unmatched intervening call must not be silently skipped.
            completed.append((b, key))
        elif a <= start and key in events:
            concurrent.append(key)
    hop["overlap_count"] = len(concurrent)
    if concurrent:
        hop["overlap_example"] = events[concurrent[0]]["event"]
    if not completed:
        return None, "no_verified_prior_group"
    end = max(t for t, _ in completed)
    closest = [k for t, k in completed if t == end]
    if any(k not in events for k in closest):
        return None, "unverified_prior_group"
    if len(closest) != 1:
        hop["tied_completions"] = [events[k]["event"] for k in closest[:2]]
        return None, "ambiguous_prior_group"
    prior = closest[0]
    hop.update(completed_before=events[prior]["event"], gap_us=(start - end) / 1000)
    return prior, None


def _wait(row, rank):
    return row["wait_ms"][row["ranks"].index(rank)]


def trace(exports: dict[int, Path], steps: list[int], *, step: int, rank: int, query: str, depth: int) -> dict:
    """Start at an exact HCCL name or the largest local wait gap. Never infer a dependency."""
    if (type(step) is not int or not 0 <= step < 10**12 or type(rank) is not int or not 0 <= rank <= 7
            or type(depth) is not int or not 1 <= depth <= 6 or not isinstance(query, str) or len(query) > 128):
        raise ValueError("Invalid wait chain request")
    hops = []
    result = dict(available=False, step=step, rank=rank, hops=hops,
                  basis="Same step, group, sequence, full HCCL name, size, count and dtype. "
                        "Shortest wait is a peer hypothesis only. Follow the latest verified other-group "
                        "completion before local device start. Overlaps are alternatives. No proven dependency, "
                        "arrival order, cross-rank clock comparison or additive savings.")
    if step not in steps or rank not in exports or len(exports) < 2:
        return dict(result, reason="missing_step_or_rank")
    if any(type(r) is not int or not 0 <= r <= 7 for r in exports):
        return dict(result, reason="invalid_rank_set")
    try:
        for path in exports.values():
            files = [path / "communication.json", *path.glob("ascend_pytorch_profiler_*.db")]
            if path.is_symlink() or any(f.is_symlink() or not f.is_file() for f in files):
                return dict(result, reason="missing_or_ambiguous_collective_data")
        members, calls, _ = collective._read(exports, steps)
        local = {k: v for k, v in calls.items() if k[0] == step}
        # DB keys omit @group. Reuse of one DB row for different communicators is ambiguous.
        names = Counter((r, entry[0]) for entries in local.values() for r, entry in entries.items())
        events = {}
        for row in collective._matched(members, local):
            key = step, row["group"], row["sequence"]
            name = local[key][row["ranks"][0]][0]
            if (row["size_verified"] and row["element_count"] is not None and row["dtype_code"] is not None
                    and all(names[r, name] == 1 for r in row["ranks"])):
                events[key] = dict(row, name=name, event=name + "@" + row["group"])
    except (ValueError, TypeError, KeyError, AttributeError, OSError, OverflowError, sqlite3.Error):
        return dict(result, reason="missing_or_ambiguous_collective_data")
    result.update(verified_events=len(events), unverified_slots=len(local) - len(events))
    candidates = [key for key, row in events.items() if rank in row["ranks"] and
                  (not query or query in (row["name"], row["event"]))]
    if not candidates:
        return dict(result, reason="no_verified_match")
    if not query:
        scores = {key: _wait(events[key], rank) - min(events[key]["wait_ms"]) for key in candidates}
        best = max(scores.values())
        if best <= 0:
            return dict(result, reason="no_positive_wait_gap")
        candidates = [k for k, value in scores.items() if value == best]
    if len(candidates) != 1:
        return dict(result, reason="ambiguous_start", choices=[events[k]["event"] for k in candidates[:4]])

    current = candidates[0]
    result.update(available=True, reason="depth_limit")
    visited, timelines = set(), {}
    for _ in range(depth):
        visited.add(current)
        row = events[current]
        short = min(row["wait_ms"])
        peers = [r for r, t in zip(row["ranks"], row["wait_ms"], strict=True) if t == short]
        gap = _wait(row, rank) - short
        hop = {k: row[k] for k in ("event", "op", "group", "sequence", "ranks", "element_count",
                                  "dtype_code", "wait_ms", "transit_ms")}
        hop.update(rank=rank, wait_gap_ms=round(gap, 6), peer_candidates=peers if gap > 0 else [])
        hops.append(hop)
        if gap <= 0 or len(peers) != 1:
            result["reason"] = "no_shorter_peer" if gap <= 0 else "ambiguous_short_wait"
            break
        rank = peers[0]
        hop["timeline_rank"] = rank
        if rank not in timelines:
            try:
                timelines[rank] = _timeline(exports[rank], rank, step)
            except (sqlite3.Error, OSError, ValueError):
                timelines[rank] = {}
        current, reason = _prior(events, local, rank, current, timelines[rank], hop)
        if reason or current in visited:
            result["reason"] = reason or "cycle"
            break
    return result
