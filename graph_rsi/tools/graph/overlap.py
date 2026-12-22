"""Target binding and diagnostic-only overlap comparisons for the NPU loop."""
from __future__ import annotations

from math import isfinite


def _key(row):
    return row.get("family"), row.get("phase"), row.get("op")


def _metrics(left, right):
    result = {}
    for field in ("total_ms", "exposed_ms", "wait_ms", "transit_ms", "slowest_exposed_ms"):
        a, b = left.get(field), right.get(field)
        if all(type(t) in (float, int) and isfinite(t) and t >= 0 for t in (a, b)):
            result[field] = dict(before=a, after=b, delta=round(b-a, 6))
    return result


def _pairs(before, after, field):
    def grouped(source):
        groups = {}
        for row in source.get(field, []):
            key = _key(row)
            groups[key] = row if key not in groups else None
        return groups

    ref, cand = grouped(before), grouped(after)
    for key, left in ref.items():
        right = cand.get(key)
        if left and right and left.get("calls") == right.get("calls"):
            yield left, right


def _family_balance(a, b, target):
    """Top changes within a phase are observational, never additive savings."""
    rows = []
    for x, y in _pairs(a, b, "records"):
        if ((x["phase"], x["op"]) != (target["phase"], target["op"])
                or not x.get("family") or not x.get("sites") or not x.get("calls")
                or len(x["sites"]) != len(y.get("sites", [])) or x.get("ambiguous_size") or y.get("ambiguous_size")):
            continue
        m = _metrics(x, y)
        if "exposed_ms" not in m:
            continue
        rows.append(dict(family=x["family"], **{k: v["delta"] for k, v in m.items()}))
    rows.sort(key=lambda r: r["exposed_ms"])
    return dict(paired=len(rows), lower=[r for r in rows[:3] if r["exposed_ms"] < 0],
                higher=[r for r in reversed(rows[-3:]) if r["exposed_ms"] > 0])


def saturated_only(comparison):
    return comparison.get("local_saturation") and not comparison.get("other_targets_active")


def compare(before, after, hypothesis, steps):
    """Never infer a disappearance from a top-k report or align by candidate FX number."""
    anchor = hypothesis.get("overlap_anchor")
    if not anchor:
        return None
    result = dict(anchor=anchor, purpose=hypothesis["overlap_purpose"], available=False)
    a, b = (v.get("target_overlap", {}) for v in (before, after))
    if (not steps or not a.get("rank_steps") or a.get("steps") != sorted(steps)
            or any(a.get(k) != b.get(k) for k in ("degree", "rank_steps", "steps"))):
        return dict(result, reason="unpaired_target_capture")
    if any(not v.get("available") and v.get("reason") not in
           ("mixed_groups_or_launch_order", "graph_device_sequence_mismatch") for v in (a, b)):
        return dict(result, reason="unverified_sequence")
    if a.get("available") and b.get("available") and (
            not a.get("repeats") or a.get("repeats") != b.get("repeats")):
        return dict(result, reason="unpaired_repeats")
    # When launch identity is lost, the exporter only retains phases that
    # can be measured as a union (e.g. all ReduceScatters are backward).
    result["phases"] = [dict(phase=x["phase"], op=x["op"], **_metrics(x, y))
                        for x, y in _pairs(a, b, "phases") if x.get("calls") and x.get("phase") != "mixed"]
    if not a.get("available") or not b.get("available"):
        return dict(result, reason="unverified_sequence")
    targets = [r for r in a.get("records", []) if anchor in r.get("sites", [])]
    if len(targets) != 1 or not targets[0].get("calls"):
        return dict(result, reason="unmapped_anchor")
    target = targets[0]
    paired = [(x, y) for x, y in _pairs(a, b, "records") if x == target]
    if not paired or len(target["sites"]) != len(paired[0][1].get("sites", [])):
        return dict(result, reason="family_membership_changed")
    x, y = paired[0]
    measures = _metrics(x, y)
    if "exposed_ms" not in measures or "total_ms" not in measures:
        return dict(result, reason="missing_target_times")
    # This is a family aggregate, not the time of a single example node.
    remaining = measures["exposed_ms"]["after"]
    prior = measures["exposed_ms"]["before"]
    saturated = prior > 0 and remaining <= prior * 0.02 and remaining < 0.05
    result["family_delta_ms"] = balance = _family_balance(a, b, target)
    if saturated and x["op"] == "reducescatter":
        # A multi-family gradient rewrite can leave material exposure elsewhere.
        def immediate(report):
            group = report.get("fx_dependency", {}).get("by_type", {}).get("fsdp_reduce_scatter", {})
            return group.get("immediate_wait") if group.get("paired") == group.get("launches") else None

        u, v = immediate(before), immediate(after)
        if (type(u) is int and type(v) is int and u - v > len(x["sites"])
                and any(item["family"] != x["family"] and item["exposed_ms"] > .05
                        for item in balance["higher"])):
            result["other_targets_active"] = True
    result.update(available=True, confidence="sequence", scope="anchor_family", family=x["family"],
                  phase=x["phase"], op=x["op"], sites=len(x["sites"]), calls=x["calls"],
                  ambiguous_size=bool(x.get("ambiguous_size") or y.get("ambiguous_size")),
                  local_saturation=saturated, **measures)
    return result


def validate_hit(index, anchor, replay):
    """Bind the plan to a changed communication interval, before submitting a job."""
    site = next((s for s in index["sites"] if s["name"] == anchor), None)
    hits = replay.get("affected_launches", replay.get("planned_launches"))
    if not site or not hits or site["launch"] not in hits:
        return dict(reason="target_not_hit", anchor=anchor, count=len(hits or []),
                    actual_examples=[s["name"] for s in index["sites"] if s["launch"] in (hits or [])][:5])
    return None
