"""Bounded planning evidence from a verified rank-zero index and matching profile.

Preparation traces describe dataflow only. They never widen the legal replay
interval, infer device durations from graph distance or authorize a rewrite.
"""
from collections import Counter, defaultdict
import math

_RS = "fsdp_reduce_scatter"
_OPS = {_RS: "reducescatter", "fsdp_all_gather": "allgather",
        "fsdp_all_gather_backward": "allgather"}
_LIMIT = 12


def kind(site):
    """A missing comm_type is redacted as '?'. Don't group unrelated ops."""
    tag = site.get("kind")
    return site.get("target", "?").removesuffix(".default") if tag in (None, "", "?") else tag


def _lookup(rows):
    names, counts = {}, [0]
    for row in rows:
        name = row["name"]
        names[name] = row if name not in names and name != "?" else None
        counts.append(counts[-1] + (row.get("target") == "aten.matmul_backward.default"))
    return names, counts


def trace(rows, site, lookup=None):
    """Follow actual edges, never positional adjacency. Reject partial input lists."""
    names, counts = lookup or _lookup(rows)
    node = rows[site["launch"]]
    chain = []
    for op in ("aten.contiguous.default", "aten.constant_pad_nd.default", "aten.mul.Tensor", None):
        inputs = node.get("inputs", ())
        if len(inputs) != 1 or node.get("inputs_count") != 1:
            return None
        upstream = names.get(inputs[0])
        if not upstream or upstream["position"] >= node["position"]:
            return None
        if op is None:
            break
        if upstream.get("target") != op:
            if op == "aten.constant_pad_nd.default":
                continue
            return None
        chain.append(upstream)
        node = upstream
    source = upstream["position"]
    start = node["position"]
    return dict(source=source, source_phase=upstream.get("phase"), source_op=upstream.get("target"),
                source_shape=upstream.get("shape"), start=start, launch=site["launch"], wait=site["wait"],
                first_use=site.get("first_use"), with_padding=len(chain) == 3,
                single_user_prep=all(r.get("users_count") == 1 for r in chain),
                prep_phases=[r.get("phase") for r in reversed(chain)],
                intervening_matmul_backward=counts[start] - counts[source + 1])


def _direct(site):
    return bool(site["advance_compute"] or site["delay_compute"])


def _grad_summary(rows, sites, traces, anchor, names):
    reductions = [s for s in sites if kind(s) == _RS]

    def feeds_all_reduce(site):
        pos = site.get("first_use")
        if pos is None or rows[pos].get("target") != "aten.contiguous.default":
            return False
        users = rows[pos].get("users", [])
        return isinstance(users, list) and any(
            (names.get(user) or {}).get("target", "").removesuffix(".default") == "_c10d_functional.all_reduce"
            for user in users)

    return dict(count=len(reductions), recognized=len(traces), example=anchor,
                tail_nodes=len(rows) - min((s["launch"] for s in reductions), default=len(rows)),
                single_user_prep=sum(t["single_user_prep"] for t in traces.values()),
                with_padding=sum(t["with_padding"] for t in traces.values()),
                intervening_matmul_backward=sum(t["intervening_matmul_backward"] > 0 for t in traces.values()),
                direct_windows=sum(map(_direct, reductions)),
                downstream_all_reduce=sum(map(feeds_all_reduce, reductions)),
                delay_stop=dict(Counter(s.get("delay_stop", "unknown") for s in reductions)))


def _measurement_groups(target, sites):
    """A family measurement cannot be attributed to a subset or to two families."""
    records = target.get("records", target.get("rows", [])) if target.get("available") else []
    counts = Counter(x for record in records for x in record.get("sites", []))
    for record in records:
        names = record.get("sites", [])
        if not names or not all(name in sites and name != "?" and counts[name] == 1 for name in names):
            continue
        group = [sites[name] for name in names]
        if all(_OPS.get(kind(s)) == record.get("op") and kind(s) in _OPS
               and s.get("phase") == record.get("phase") for s in group):
            yield group, record


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _record(group, measurement, traces, anchors):
    def priority(s):
        t = traces.get(s["name"], {})
        return (s["launch"] in anchors, t.get("single_user_prep", False),
                t.get("intervening_matmul_backward", 0), _direct(s), s.get("output_bytes") or 0)

    site = max(group, key=priority)
    count = sum(map(_direct, group))
    row = dict(example=site["name"], kind=kind(site), phase=site.get("phase"),
               sites=len(group), blocked=count == 0, direct_sites=count,
               max_output_bytes=max((s["output_bytes"] for s in group if s.get("output_bytes") is not None),
                                    default=None),
               advance=site["advance_compute"], delay=site["delay_compute"],
               advance_stop=site.get("advance_stop"), delay_stop=site.get("delay_stop"),
               family=measurement.get("family"), exposed_ms=_number(measurement.get("exposed_ms")))
    if measurement:
        for field in ("total_ms", "transit_ms", "wait_ms", "slowest_exposed_ms"):
            row[field] = _number(measurement.get(field))
        row["ambiguous_size"] = measurement.get("ambiguous_size")
        individual = measurement.get("site_exposed_ms")
        if isinstance(individual, list) and len(individual) == len(group):
            row["example_exposed_ms"] = _number(individual[group.index(site)])
    if site["name"] in traces:
        row["grad_trace"] = traces[site["name"]]
    return row


def build(index, target_overlap=None):
    """Offer both measured families and blocked structural leads, never double count."""
    if not index or not index.get("sites"):
        return {}
    target = (index.get("target_overlap") if target_overlap is None else target_overlap) or {}
    rows, sites = index["rows"], index["sites"]
    lookup = _lookup(rows)
    unique = {s["name"]: s for s in sites if lookup[0].get(s["name"])}
    traces = {name: t for name, s in unique.items()
              if kind(s) == _RS and (t := trace(rows, s, lookup))}
    capabilities = index.get("capabilities", {})
    anchors = {r["launch"] for r in capabilities.get("examples", [])
               if r.get("mode") == "grad_ready" and "launch" in r}
    records, assigned = [], set()
    for group, measurement in _measurement_groups(target, unique):
        records.append(_record(group, measurement, traces, anchors))
        assigned.update(s["name"] for s in group)
    remaining = defaultdict(list)
    for name, s in unique.items():
        if name not in assigned:
            remaining[(kind(s), s.get("phase"), _direct(s), s.get("output_bytes"))].append(s)
    records.extend(_record(group, {}, traces, anchors) for group in remaining.values())

    def order(row):
        return (row["exposed_ms"] is not None, row["exposed_ms"] or 0,
                row["max_output_bytes"] or 0, row["sites"])

    records.sort(key=order, reverse=True)
    # Protect a blocked gradient chain, a blocked hotspot and a directly
    # schedulable group even if one class dominates the measured top list.
    grad = next((r for r in records if unique[r["example"]]["launch"] in anchors), None)
    if not grad:
        grad = max((r for r in records if r.get("grad_trace", {}).get("intervening_matmul_backward")),
                   key=lambda r: (r["grad_trace"]["single_user_prep"], r["exposed_ms"] is not None,
                                  r["exposed_ms"] or 0, r["grad_trace"]["intervening_matmul_backward"]),
                   default=None)
    selected = [grad] if grad else []
    for blocked in (True, False):
        item = next((r for r in records if r["blocked"] == blocked), None)
        if item and item not in selected:
            selected.append(item)
    for row in records:
        if len(selected) >= _LIMIT:
            break
        if row not in selected:
            selected.append(row)
    return dict(records=selected, grad_ready=_grad_summary(rows, sites, traces, grad and grad["example"], lookup[0]),
                coverage=dict(rank=0, sites=len(sites), blocked=sum(not _direct(s) for s in sites),
                              groups=len(records), measured_sites=len(assigned),
                              confidence=target.get("confidence", "unknown") if assigned else "unknown",
                              rank_steps=target.get("rank_steps"), truncated=len(records) > len(selected)),
                limits="Times cover the whole family except example_exposed_ms. "
                       "Blocked means no direct schedule window. A matmul gap proves neither safety nor gain.")
