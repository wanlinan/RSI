"""Project trusted CPU/NPU receipts into bounded, non-executable diagnostic views."""
import math
import re

from graph_rsi.agents.analysis.validate import digest, run


def _number(value):
    if type(value) not in (float, int) or not 0 <= value <= 1e30 or not math.isfinite(value):
        raise ValueError("invalid diagnostic scalar")
    return value


def _ident(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.:]{0,119}", value):
        raise ValueError("invalid trace label")
    return value


def _entry(label, step, delta, tolerance=0., structural=0, rank=0, **features):
    if type(step) is not int or not 1 <= step <= 10000 or type(rank) is not int or not 0 <= rank < 8:
        raise ValueError("invalid measurement location")
    numeric = dict(rank=rank, step=step, delta=delta, tolerance=tolerance, structural=structural,
                   changed=0, elements=1, fanout=0, backward=0)
    numeric.update(features)
    return dict(label=label, row={k: _number(v) for k, v in numeric.items()})


def _device(m):
    if m["field"] not in ("grad_norm", "sample", "loss"):
        raise ValueError("unknown device metric")
    return _entry(dict(field=m["field"]), m["step"], m["absolute_error"], m["tolerance"],
                  rank=m["rank"], backward=int(m["field"] == "grad_norm"))


def project(origin, mismatch, trace, sha):
    """The acceptance failure is independent of optional replay observations."""
    if origin == "npu":
        primary = _device(mismatch)
        rows = [_device(m) for m in (trace or [])[:720]]
        if primary not in rows:
            rows.append(primary)
        rows.sort(key=lambda x: (x["row"]["step"], x["row"]["rank"], x["label"]["field"]))
        if any(not bad(r["row"]) for r in rows):
            raise ValueError("invalid failure trace")
        context = dict(coverage="failed_metrics_only", ranks=sorted({r["row"]["rank"] for r in rows}))
    else:
        m = mismatch
        field = _ident(m["field"])
        if m["comparison"] not in ("candidate_vs_original", "candidate_vs_eager"):
            raise ValueError("reference is not valid")
        if m["reason"] not in ("missing", "dtype", "shape", "nonfinite", "signed_zero", "value", "no_gradient"):
            raise ValueError("unknown mismatch")
        primary = _entry(dict(field=field, reason=m["reason"]), m["step"], m["max_absolute_error"] or 0.,
                         structural=int(m["reason"] != "value"), backward=int("grad" in field))
        rows = []
        context = dict(coverage="acceptance_only", stage=_ident(m["stage"]), seed=_number(m["seed"]),
                       mismatch_count=m.get("mismatch_count"), first_index=m.get("first_index"))
        if trace and not trace.get("unavailable"):
            if trace["sha256"] != sha:
                raise ValueError("trace and pass differ")
            context.update(coverage="matched_fx_only", skipped=_number(trace["skipped"]),
                           changed=[_ident(node) for node in trace["changed"][:32]])
            for t in trace["rows"][:256]:
                rows.append(_entry(dict(node=_ident(t["node"]), target=_ident(t["target"]),
                                        phase=_ident(t["phase"])), m["step"], t["delta"],
                                   structural=int(bool(t["reason"])), backward=int(t["phase"] != "forward"),
                                   changed=t["changed"], fanout=t["fanout"], elements=t["elements"]))
        rows.append(primary)
    if not bad(primary["row"]):
        raise ValueError("missing failing measurement")
    for i, record in enumerate(rows):
        record["row"]["order"] = i
    return dict(origin=origin, primary=primary, context=context, rows=rows)


def bad(row):
    return bool(row["structural"] or row["delta"] > row["tolerance"])


def assess(source, data):
    """Reject both permissive and over-sensitive locators. Check generalization off trace."""
    rows = [item["row"] for item in data["rows"]]
    seed = rows[0]
    controls = [dict(seed, order=47, structural=0, delta=0., tolerance=0.),
                dict(seed, order=3, structural=0, delta=.125, tolerance=.125),
                dict(seed, order=71, structural=0, delta=.0625, tolerance=.125),
                dict(seed, order=2, structural=0, delta=.126, tolerance=.125),
                dict(seed, order=3, structural=0, delta=1e-14, tolerance=0.),
                dict(seed, order=29, structural=1, delta=0., tolerance=0.)]
    full = rows + controls
    scores = run(source, [(row, []) for row in full + full[::-1]], domain="accuracy")
    if scores[:len(full)] != scores[len(full):][::-1]:
        raise ValueError("inconsistent replay")
    for row, score in zip(full, scores):
        if bool(score) != bad(row):
            raise ValueError(f"counterexample {row}: score must be positive only for structural or delta > tolerance")
    failed = [i for i, score in enumerate(scores[:len(rows)]) if score > 0]
    winner = max(failed, key=scores.__getitem__)
    first = data["rows"][failed[0]]
    return dict(method=digest(source), first=first, priority=data["rows"][winner],
                failures=len(failed), checked=len(rows), controls=len(controls), replay=True)
