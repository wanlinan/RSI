"""Compare work before a collective across its own members on rank-local clocks."""
from collections import defaultdict
from contextlib import closing
import hashlib
import sqlite3

from graph_rsi.tools.profiler import collective as prof_collective, time as prof_time
from graph_rsi.tools.profiler.stream import _intersect, _union, _length


def _launches(db, wanted):
    """Unique CPU launch links only. Keep timestamps local, out of exported evidence."""
    from collections import Counter
    import re
    # Ascend exports may store host nanoseconds as decimal TEXT, even when TASK uses INTEGER.
    # Parse without floating point conversion to preserve sub-microsecond differences.
    def ns(value):
        if type(value) is int or (isinstance(value, str) and value.isascii() and value.isdecimal()):
            return int(value)
        raise ValueError("Invalid host timestamps")

    wanted = wanted - {None}
    if not wanted:
        return {}
    try:
        optimizers = defaultdict(list)
        for tid, a, b, name in db.execute(
                "SELECT p.globalTid,p.startNs,p.endNs,s.value FROM PYTORCH_API p "
                "JOIN STRING_IDS s ON p.name=s.id WHERE s.value LIKE 'Optimizer.step#%.step'"):
            a, b = ns(a), ns(b)
            if re.fullmatch(r"Optimizer\.step#[A-Za-z0-9_.]{1,48}\.step", name) and a < b:
                optimizers[tid].append((a, b, name))
        ids = defaultdict(list)
        for key, cid in db.execute("SELECT id,connectionId FROM CONNECTION_IDS"):
            if cid in wanted:
                ids[key].append(cid)
        totals = Counter()
        matches = {}
        for tid, start, end, key in db.execute(
                "SELECT globalTid,startNs,endNs,connectionId FROM PYTORCH_API WHERE type=50001"):
            if key not in ids:
                continue
            start, end = ns(start), ns(end)
            if end < start:
                continue
            scopes = [name for a, b, name in optimizers.get(tid, ()) if a <= start <= end <= b]
            for cid in ids[key]:
                totals[cid] += 1
                matches[cid] = (tid, start, end, scopes[0] if len(scopes) == 1 else None)
        return {cid: link for cid, link in matches.items() if totals[cid] == 1}
    except (sqlite3.Error, ValueError, TypeError):
        return {}


def _column(db, table, key):
    return any(r[1] == key for r in db.execute("PRAGMA table_info(" + table + ")"))


def _partition(start, end, compute, comm, waits):
    """Charge every ns once, in the order compute, communication, stream wait, residual."""
    window = [(start, end)]
    math = _intersect(window, compute)
    wire = _intersect(window, comm)
    busy = _union(math + wire)
    other = _length(busy) - _length(math)
    residual = end - start - _length(busy)
    wait_only = None
    if waits is not None:
        clipped = _intersect(window, waits)
        wait_only = _length(clipped) - _length(_intersect(busy, clipped))
    return dict(compute_us=_length(math) / 1000, other_comm_us=other / 1000,
                stream_wait_only_us=None if wait_only is None else wait_only / 1000,
                unexplained_us=None if wait_only is None else (residual - wait_only) / 1000,
                uncovered_us=residual / 1000)


def _stream_waits(db, lo, hi):
    """Use the busiest compute stream in the evidence range, never the HCCL stream by default."""
    if not all(_column(db, 'TASK', k) for k in ('streamId', 'taskType')):
        return None, None
    by_stream = defaultdict(list)
    for stream, a, b in db.execute(
            "SELECT t.streamId,t.startNs,t.endNs FROM TASK t "
            "JOIN COMPUTE_TASK_INFO i ON i.globalTaskId=t.globalTaskId "
            "WHERE t.startNs<? AND t.endNs>? AND t.endNs>t.startNs", (hi, lo)):
        if stream is not None:
            by_stream[stream].append((max(a, lo), min(b, hi)))
    if not by_stream:
        return None, None
    stream = min(by_stream, key=lambda k: (-_length(_union(by_stream[k])), k))
    waits = _union(db.execute(
        "SELECT t.startNs,t.endNs FROM TASK t JOIN STRING_IDS s ON s.id=t.taskType "
        "WHERE t.streamId=? AND t.startNs<? AND t.endNs>? AND t.endNs>t.startNs "
        "AND s.value='EVENT WAIT'", (stream, hi, lo)))
    return stream, waits or None


def _leading_collective(calls, index, start, stop, compute, rank, group, step_bounds, owners=None):
    """Largest single verified HCCL span outside compute, independent of cross-rank clocks.

    Other overlapping communication may occupy the same interval. Never add this
    diagnostic to the union totals or infer dependencies from temporal order.
    """
    best = None
    groups = defaultdict(list)
    scopes = defaultdict(list)
    for name, call in calls.items():
        if not call or name not in index:
            continue
        key, event = index[name]
        x, y, size, _ = call
        if not (step_bounds[0] <= x < y <= step_bounds[1] and size == len(event["ranks"])):
            continue
        a, b = max(x, start), min(y, stop)
        if a >= b:
            continue
        covered = b - a - _length(_intersect([(a, b)], compute))
        if covered <= 0:
            continue
        family = key[1], event["op"], tuple(event["ranks"])
        groups[family].append((a, b))
        scope = (owners or {}).get(call[3])
        scopes[family].append(scope)
        if best and covered <= best[0]:
            if covered == best[0]:
                best = covered, None
            continue
        pos = event["ranks"].index(rank)
        best = covered, dict(op=event["op"], group=key[1], sequence=key[2],
                             same_group=key[1] == group, outside_compute_us=covered / 1000,
                             clipped=x < start or y > stop, ranks=event["ranks"],
                             rank_wait_us=round(event["wait_ms"][pos] * 1000, 6), optimizer_scope=scope,
                             spread_us=round(event["spread_ms"] * 1000, 6),
                             short_wait_rank=event["min_wait_rank"], long_wait_rank=event["max_wait_rank"])
    leaders = []
    for (gid, op, ranks), spans in groups.items():
        spans_union = _union(spans)
        duration = _length(spans_union) - _length(_intersect(spans_union, compute))
        links = scopes[gid, op, ranks]
        leaders.append(dict(op=op, group=gid, ranks=list(ranks), calls=len(spans),
                            optimizer_scope=links[0] if len(set(links)) == 1 else None,
                            outside_compute_us=duration / 1000))
    leaders.sort(key=lambda x: -x["outside_compute_us"])
    group_top = leaders[0] if leaders and (len(leaders) == 1 or (
        leaders[0]["outside_compute_us"] > leaders[1]["outside_compute_us"])) else None
    return (best[1] if best else None), group_top


def _measure(db, windows, rank, verified=None):
    """Compute bounds on this device, never by subtracting different ranks' timestamps."""
    if list(db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP")) != [(rank,)]:
        raise ValueError("Wrong rank")
    calls, communication = {}, []
    origin = 'o.connectionId' if _column(db, 'COMMUNICATION_OP', 'connectionId') else 'NULL'
    for name, start, end, size, cid in db.execute(
            'SELECT s.value,o.startNs,o.endNs,o.rankSize,' + origin + ' FROM COMMUNICATION_OP o '
            "JOIN STRING_IDS s ON o.opName=s.id"):
        calls[name] = None if name in calls else (start, end, size, cid)
        if end > start:
            communication.append((start, end))
    communication = _union(communication)
    bounds = {}
    for step, a, b in db.execute("SELECT id,startNs,endNs FROM STEP_TIME"):
        bounds[step] = None if step in bounds else (a, b)
    active, current, leading = [], {}, defaultdict(list)
    for key, (prev, cur, size, wait) in windows.items():
        x, y, pair = calls.get(prev), calls.get(cur), bounds.get(key[0])
        if not x or not y or not pair or x[2] != size or y[2] != size:
            continue
        if pair[0] <= x[0] < x[1] < y[0] < y[1] <= pair[1]:
            current[key] = x, y
            active.append((key, x[1], y[0], wait))
    tasks = defaultdict(list)
    if active:
        lo, hi = min(x[1] for x in active), max(x[2] for x in active)
        stream, waits = _stream_waits(db, lo, hi)
        has_shapes = _column(db, 'COMPUTE_TASK_INFO', 'inputShapes')
        task_id = 't.connectionId' if _column(db, 'TASK', 'connectionId') else 'NULL'
        projection = "h.value" if has_shapes else "NULL"
        shapes = "LEFT JOIN STRING_IDS h ON h.id=i.inputShapes " if has_shapes else ""
        for a, b, op, cid, shape in db.execute(
                "SELECT t.startNs,t.endNs,s.value," + task_id + "," + projection + " FROM TASK t "
                "JOIN COMPUTE_TASK_INFO i ON i.globalTaskId=t.globalTaskId "
                "JOIN STRING_IDS s ON s.id=i.opType " + shapes +
                "WHERE t.startNs<? AND t.endNs>? AND t.endNs>t.startNs", (hi, lo)):
            for key, left, right, _ in active:
                if a < right and b > left:
                    leading[key].append(cid)
                    tasks[key].append((max(a, left), min(b, right),
                                       prof_time._safe(op, r"[\w.:-]+"),
                                       prof_time._safe(shape, r"[0-9,; xX\[\]_-]+", 100) if shape else None))
    prior_links = {call[3] for call in calls.values() if call and any(
        call[0] < b and call[1] > a for _, a, b, _ in active)}
    launches = _launches(db, prior_links | {op[3] for pair in current.values() for op in pair} |
                        {cid for group in leading.values() for cid in group})
    owners = {cid: link[3] for cid, link in launches.items()}
    for key, a, b, wait in active:
        spans = defaultdict(list)
        for start, end, op, shape in tasks[key]:
            spans[op].append((start, end, shape))
        top = max(spans, default=None, key=lambda op: _length(_union((x, y) for x, y, _ in spans[op])))
        hot = spans[top]
        by_shape = defaultdict(list)
        for x, y, shape in hot:
            by_shape[shape].append((x, y))
        biggest = max(by_shape, default=None, key=lambda shape: _length(_union(by_shape[shape])))
        prev, cur = current[key]
        first, second = launches.get(prev[3]), launches.get(cur[3])
        host_interval = None
        if (first and second and first[0] is not None and first[0] == second[0]
                and first[2] <= second[1] and prev[3] != cur[3]):
            host_interval = (second[1] - first[1]) / 1000
        scope = owners.get(cur[3])
        linked = sum(scope is not None and scope == owners.get(cid)
                     for cid, task in zip(leading[key], tasks[key], strict=True) if task[2] == top)
        compute = _union((x, y) for x, y, _, _ in tasks[key])
        lead, group_top = _leading_collective(
            calls, (verified or {}).get(key[0], {}), a, b, compute, rank, key[1], bounds[key[0]], owners)
        yield key, dict(optimizer_scope=scope, top_calls_in_scope=linked, rank=rank, wait_ms=wait, gap_us=(b-a)/1000,
                        leading_collective=lead, leading_family=group_top,
                        **_partition(a, b, compute, communication, waits),
                        compute_stream=stream, previous_duration_us=(prev[1]-prev[0])/1000,
                        host_launch_interval_us=host_interval,
                        top_op=top, top_calls=len(hot),
                        top_us=_length(_union((x, y) for x, y, _ in hot))/1000,
                        top_shape=biggest, shape_calls=len(by_shape[biggest]))


def _signatures(calls, matches):
    """Comparable within-step ordinals only for complete, unambiguous group shapes."""
    groups = defaultdict(list)
    for key in sorted(calls):
        groups[key[:2]].append(key)
    unique = {}
    for keys in groups.values():
        shape = []
        for i, key in enumerate(keys):
            event = matches.get(key)
            if (not event or key[2] != keys[0][2] + i or event["element_count"] is None
                    or event["dtype_code"] is None):
                break
            shape.append((event["op"], event["element_count"], event["dtype_code"]))
        else:
            identity = (keys[0][0], tuple(matches[keys[0]]["ranks"]),
                        hashlib.sha256(repr(shape).encode("ascii")).hexdigest())
            unique[identity] = None if identity in unique else keys
    return {key: (identity[2], slot) for identity, keys in unique.items() if keys for slot, key in enumerate(keys)}


def _pairs(exports, windows):
    steps = sorted({w["step"] for w in windows})
    members, calls, _ = prof_collective._read(exports, steps)
    matches = {(e["step"], e["group"], e["sequence"]): e
               for e in prof_collective._matched(members, calls) if e["size_verified"]}
    signatures = _signatures(calls, matches)
    chosen = {}
    requests = defaultdict(dict)
    for item in windows:
        group = item.get("collective")
        if not group:
            continue
        key = item["step"], group["group"], group["sequence"]
        before = key[0], key[1], key[2] - 1
        cur, prev = matches.get(key), matches.get(before)
        if (not cur or not prev or cur["ranks"] != prev["ranks"] or item["rank"] not in cur["ranks"]
                or cur["op"] != item["op"] or key in chosen or len(cur["ranks"]) > 8):
            continue
        for rank, wait in zip(cur["ranks"], cur["wait_ms"], strict=True):
            requests[rank][key] = calls[before][rank][0], calls[key][rank][0], len(cur["ranks"]), wait
        signature, slot = signatures.get(key, (None, None))
        chosen[key] = dict(step=key[0], group=key[1], sequence=key[2], op=cur["op"],
                           element_count=cur["element_count"], dtype_code=cur["dtype_code"],
                           group_signature=signature, slot=slot,
                           previous=prev["op"], path_rank=item["rank"],
                           size=len(cur["ranks"]), spread_ms=cur["spread_ms"], members=[])
        if len(chosen) >= 6:
            break
    for rank, target in requests.items():
        verified = defaultdict(dict)
        for key, event in matches.items():
            if rank in event["ranks"]:
                name = calls[key][rank][0]
                verified[key[0]][name] = (key, event)
        files = list(exports[rank].glob("ascend_pytorch_profiler_*.db"))
        if len(files) != 1:
            continue
        uri = files[0].resolve().as_uri() + "?mode=ro&immutable=1"
        with closing(sqlite3.connect(uri, uri=True)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            db.execute("PRAGMA query_only=ON")
            for key, item in _measure(db, target, rank, verified):
                idx = matches[key]["ranks"].index(rank)
                item["transit_ms"] = matches[key]["transit_ms"][idx]
                item["previous_wait_ms"] = matches[key[0], key[1], key[2]-1]["wait_ms"][idx]
                chosen[key]["members"].append(item)
    for row in chosen.values():
        entries = row["members"]
        if len(entries) != row["size"]:
            continue
        row["members"] = sorted(entries, key=lambda item: item["rank"])
        for field in ("gap_us", "compute_us"):
            values = [e[field] for e in entries]
            row[field[:-3] + "_spread_us"] = round(max(values) - min(values), 3)
        yield row


def build(exports, windows):
    result = dict(available=False, rows=[], basis="Gap from previous same-group call end to start, "
                  "same step and adjacent verified sequence. Rank-local unions in priority order: compute, "
                  "other communication, busiest compute stream EVENT WAIT, remainder. Uncovered includes "
                  "wait and remainder. Host intervals use unique same-thread launches. Includes unrelated "
                  "work. Leading collective is a single verified noncompute span, wait is for the whole "
                  "call. Leading family is a union within a group and op, never add to other totals. "
                  "No inferred dependency, arrival order or FX mapping.")
    try:
        rows = list(_pairs(exports, windows)) if windows else []
    except (sqlite3.Error, ValueError, TypeError, OSError, KeyError, AttributeError):
        return dict(**result, reason="missing_or_invalid_upstream_evidence")
    if not rows:
        return dict(**result, reason="no_complete_adjacent_pair")
    result.update(available=True, rows=rows)
    return result
