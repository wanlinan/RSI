"""Attribute BF16 FSDP spans to the post-pass graph by verified sequence.

The Ascend export lacks a stable FX event ID. Only emit inferred targets when
the complete member, launch, payload and device traces agree. Neither launch
order nor a rank-local interval is causal evidence for an end-to-end speedup.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3

from graph_rsi.tools.profiler import collective as prof_collective, fx as prof_fx, time as prof_time, upstream as prof_upstream
from graph_rsi.tools.profiler.stream import _intersect, _length, _union


# Export recognized architectural roles only. Never forward arbitrary parameter paths.
_ROLE = re.compile(
    r"(?:model\.(?:embed_tokens|norm)|lm_head|input_layernorm|post_attention_layernorm|"
    r"mlp\.(?:(?:shared_experts|experts)\.(?:gate_up|gate|up|down)_proj|gate)|"
    r"(?:attn|ffn)_hc\.(?:fn|base|scale)|engram\.(?:embed|wkv|[qk]_weight)|"
    r"self_attn\.(?:(?:[qo]_[ab]|kv)_proj|(?:q_a|kv)_norm|sinks|"
    r"indexer\.(?:q_b_proj|weights_proj|k_norm|wk)|compressor\.(?:norm|wgate|wkv)))(?:\.weight)?"
)


class _Gap(ValueError):
    pass


def _family(param):
    name = re.sub(r"^model\.layers\.[0-9]+\.", "", param)
    return name if _ROLE.fullmatch(name) else "family_" + hashlib.sha256(name.encode()).hexdigest()[:16]


def _plan(graph):
    launches = [r for r in graph if r.get("comm_type") in prof_fx._FSDP]
    if not launches:
        raise _Gap("missing_fsdp_sites")
    if len(launches) > 2048 or len({r["name"] for r in launches}) != len(launches):
        raise _Gap("unsupported_site_count")
    degree = launches[0].get("fsdp_degree")
    if (type(degree) is not int or not 2 <= degree <= 32
            or not launches[0].get("comm_group")
            or any(r.get("fsdp_degree") != degree or r.get("comm_group") != launches[0]["comm_group"]
                   or r.get("fsdp_bucket_id") is not None for r in launches)):
        raise _Gap("mixed_or_bucketed_groups")
    # Unpadded gradient scatters may have no layout metadata. Their shard size
    # must agree with the corresponding forward gather, including any padding.
    shards = {}
    for row in launches:
        if row["comm_type"] == "fsdp_all_gather":
            spec = row.get("fsdp_bucket_spec")
            if not prof_fx._bucket_bytes(spec, degree, False) or spec["dtype"] != "torch.bfloat16":
                raise _Gap("unsupported_shard_spec")
            count = math.prod(spec["input_shape"])
            if shards.setdefault(row["param_name"], count) != count:
                raise _Gap("conflicting_shard_sizes")
    plan = []
    for row in launches:
        tag = row["comm_type"]
        scatter = tag == "fsdp_reduce_scatter"
        phase = "forward" if tag == "fsdp_all_gather" else "backward"
        op = "reducescatter" if scatter else "allgather"
        spec = row.get("fsdp_bucket_spec")
        param = row.get("param_name")
        if (not param or param not in shards or row.get("phase") != phase
                or row["target"].removesuffix(".default") != "_c10d_functional." + prof_fx._FSDP[tag]
                or not re.fullmatch(prof_fx._FSDP[tag] + r"(?:_[0-9]{1,10})?", row["name"])):
            raise _Gap("unidentified_graph_launch")
        if spec is not None and (not prof_fx._bucket_bytes(spec, degree, scatter)
                                 or spec["dtype"] != "torch.bfloat16"
                                 or math.prod(spec["output_shape" if scatter else "input_shape"]) != shards[param]):
            raise _Gap("conflicting_shard_sizes")
        plan.append((op, shards[param], phase, _family(param), row["name"]))
    return degree, plan


def _statistics(exports, steps, degree):
    members, calls, _ = prof_collective._read(exports, steps)
    events = {}
    for event in prof_collective._matched(members, calls):
        if (not event["size_verified"] or len(event["ranks"]) != degree
                or event["op"] not in ("allgather", "reducescatter")):
            continue
        key = event["step"], event["group"], event["sequence"]
        for i, rank in enumerate(event["ranks"]):
            link = rank, event["step"], calls[key][rank][0]
            if link in events:
                raise _Gap("duplicate_hccl_identity")
            events[link] = (event["group"], event["wait_ms"][i], event["transit_ms"][i])
    return events


def _capture(path, rank, steps, degree, stats):
    files = list(path.glob("ascend_pytorch_profiler_*.db"))
    if len(files) != 1:
        raise _Gap("missing_or_ambiguous_device_db")
    with closing(sqlite3.connect(files[0].resolve().as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        if list(db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP")) != [(rank,)]:
            raise _Gap("rank_mismatch")
        bounds = [(s, a, b) for s, a, b in db.execute("SELECT id,startNs,endNs FROM STEP_TIME") if s in steps]
        if sorted(s for s, _, _ in bounds) != sorted(steps) or any(b <= a for _, a, b in bounds):
            raise _Gap("step_mismatch")
        kinds = dict(db.execute("SELECT name,id FROM ENUM_OVERLAP_ANALYSIS_TYPE"))
        exposed = _union(db.execute("SELECT startNs,endNs FROM OVERLAP_ANALYSIS WHERE type=?",
                                    (kinds["COMM_NOT_OVERLAP_COMP"],)))
        if not exposed and not db.execute("SELECT 1 FROM OVERLAP_ANALYSIS LIMIT 1").fetchone():
            raise _Gap("missing_overlap")
        rows = [r for r in db.execute(
            "SELECT s.value,o.startNs,o.endNs,o.connectionId,o.count,o.dataType FROM COMMUNICATION_OP o "
            "JOIN STRING_IDS s ON s.id=o.opName WHERE o.rankSize=? ORDER BY o.startNs", (degree,))
            if prof_time._collective(r[0]) in ("allgather", "reducescatter")]
        launches = prof_upstream._launches(db, {r[3] for r in rows})
    groups = set()
    trace = prof_time._trace(path, set())
    for step, a, b in bounds:
        visible = _intersect([(a, b)], exposed)
        reference = trace[step]["exposed_us"]
        if reference is None or abs(_length(visible) / 1000 - reference) > 1:
            raise _Gap("overlap_trace_mismatch")
        calls = []
        for name, lo, hi, cid, count, dtype in rows:
            if lo >= b or hi <= a:
                continue
            if not a <= lo < hi <= b or cid not in launches:
                raise _Gap("unbound_communication")
            if launches[cid][3] is not None:  # Optimizer collectives are outside this FX graph.
                continue
            event = stats.get((rank, step, name))
            if not event or dtype != 11:  # Ascend HCCL BFP16
                raise _Gap("unverified_group_or_dtype")
            groups.add(event[0])
            calls.append((prof_time._collective(name), count, lo, hi, launches[cid][1], *event[1:]))
        if len(groups) != 1 or len({c[4] for c in calls}) != len(calls):
            raise _Gap("mixed_groups_or_launch_order")
        # Use the host sequence to assign phases. A differing device order
        # invalidates per-site inference but retains complete aggregate spans.
        yield step, sorted(calls, key=lambda c: c[4]), visible


def _measure(plan, captures, slow):
    # Aggregate rank-local unions separately. Do not sum overlapping site
    # intervals to infer family or phase time.
    signatures = [item[:2] for item in plan]
    sites = defaultdict(list)
    ambiguous = set()
    for i, (_, _, phase, family, name) in enumerate(plan):
        sites[phase, signatures[i][0], family].append(name)
        if i and signatures[i] == signatures[i-1] and plan[i][2:4] != plan[i-1][2:4]:
            ambiguous.update([name, plan[i-1][-1]])
    if len(sites) > 256:
        raise _Gap("too_many_families")
    sums = defaultdict(lambda: defaultdict(float))
    site_exposed = defaultdict(int)
    repeats = None
    samples = 0
    gap = None
    by_op = {op: {item[2] for item in plan if item[0] == op} for op in ("allgather", "reducescatter")}
    totals = defaultdict(lambda: defaultdict(float))
    for rank, step, calls, exposed in captures:
        count, remainder = divmod(len(calls), len(plan))
        if not 1 <= count <= 64 or remainder or repeats not in (None, count):
            raise _Gap("graph_device_sequence_mismatch")
        actual = [item[:2] for item in calls]
        if actual != signatures * count:
            if sorted(actual) != sorted(signatures * count):
                raise _Gap("graph_device_sequence_mismatch")
            gap = "graph_device_sequence_mismatch"
        elif not gap and any(x[2] >= y[2] for x, y in zip(calls, calls[1:])):
            gap = "mixed_groups_or_launch_order"
        repeats = count
        spans = defaultdict(list)
        for op in by_op:
            intervals = _union((a, b) for kind, _, a, b, *_ in calls if op == kind)
            if intervals:
                totals[op]["total_ms"] += _length(intervals) / 1e6
                totals[op]["exposed_ms"] += _length(_intersect(intervals, exposed)) / 1e6
                totals[op]["calls"] += sum(item[0] == op for item in calls)
        samples += 1
        if gap == "graph_device_sequence_mismatch":
            continue
        for (_, _, phase, family, name), (op, _, a, b, _, wait, transit) in zip(plan * count, calls):
            spans[name].append((a, b))
            for key in ((phase, op), (phase, op, family)):
                spans[key].append((a, b))
                t = sums[key]
                for metric, value in (("wait_ms", wait), ("transit_ms", transit)):
                    if value is None or t[metric] is None:
                        t[metric] = None
                    else:
                        t[metric] += value
        for key, windows in spans.items():
            intervals = _union(windows)
            bare = _length(_intersect(intervals, exposed))
            if isinstance(key, str):
                site_exposed[key] += bare
                continue
            t = sums[key]
            t["calls"] += len(windows)
            t["total_ms"] += _length(intervals) / 1e6
            t["exposed_ms"] += bare / 1e6
            if slow[step] == rank:
                t["slowest_exposed_ms"] += bare / 1e6
    records, phases = [], []
    for key, t in sums.items():
        row = dict(phase=key[0], op=key[1])
        for k, v in t.items():
            row[k] = None if v is None else round(v / (len(slow) if k == "slowest_exposed_ms" else samples), 6)
        if len(key) == 2:
            phases.append(row)
        else:
            names = sites[key]
            records.append(dict(**row, family=key[2], sites=names,
                                site_exposed_ms=[round(site_exposed[n] / samples / 1e6, 6) for n in names],
                                ambiguous_size=bool(ambiguous.intersection(names))))
    records.sort(key=lambda x: -x["exposed_ms"])
    groups = [dict(op=op, phase=next(iter(by_op[op])) if len(by_op[op]) == 1 else "mixed",
                   **{k: round(v / samples, 6) for k, v in t.items()}) for op, t in totals.items()]
    if gap:
        return dict(available=False, confidence="unknown", reason=gap, records=[], rank_steps=samples,
                    groups=groups, phases=phases if gap == "mixed_groups_or_launch_order"
                    else [r for r in groups if r["phase"] != "mixed"])
    return dict(available=True, confidence="sequence", rank_steps=samples, repeats=repeats,
                basis="rank_step_mean_ms_full_host_device_sequence_equal_adjacent_sizes_may_alias",
                records=records, phases=phases, groups=groups)


def build(folder, imbalance):
    """Optional bounded evidence. No partial or fuzzy attribution on mismatch."""
    gap = dict(available=False, confidence="unknown", records=[], phases=[])
    graph = Path(folder) / "rank-0-graph.json"
    if not graph.is_file() or not imbalance.get("available"):
        return dict(**gap, reason="missing_graph_or_rank_steps")
    try:
        degree, plan = _plan(json.loads(graph.read_bytes()))
        exports = prof_time._exports(Path(folder))
        slow = {s["step"]: s["slowest_rank"] for s in imbalance["steps"][:8]}
        if (not slow or not degree <= len(exports) <= 32 or len(exports) % degree
                or any(rank not in exports for rank in slow.values())
                or imbalance.get("rank_count") != len(exports)):
            raise _Gap("incomplete_rank_steps")
        stats = _statistics(exports, slow, degree)
        captures = ((rank, *data) for rank, path in sorted(exports.items())
                    for data in _capture(path, rank, slow, degree, stats))
        result = _measure(plan, captures, slow)
        return dict(result, steps=sorted(slow), degree=degree)
    except _Gap as exc:
        return dict(**gap, reason=str(exc))
    except (ValueError, TypeError, KeyError, AttributeError, OSError, sqlite3.Error, OverflowError):
        return dict(**gap, reason="invalid_graph_or_communication_export")
