"""Read-only critical-path diagnostics for a frozen preflight, never an acceptance gate."""
from __future__ import annotations

import math
from statistics import fmean
from types import SimpleNamespace

from graph_rsi.experiment import candidates, profiling, storage
from graph_rsi.experiment.records import load
from graph_rsi.tools.profiler import cause

_TRACE = ("stage", "compute", "free", "overlap", "exposed")
_HCCL = ("wait", "transit")


def _valid(x):
    return type(x) in (float, int) and 0 <= x < 1e35


def _mean(values):
    return round(fmean(values), 6) if values and all(map(_valid, values)) else None


def _totals(rows, duration):
    # The frozen HCCL table has at most five families. A truncated table cannot
    # stand in for all communication. Reconcile against the full step trace.
    if (not rows or not all(_valid(r.get(k + "_ms")) for r in rows for k in (*_HCCL, "elapse"))
            or not math.isclose(sum(r["elapse_ms"] for r in rows), duration, abs_tol=.001)):
        return None
    return {k: sum(r[k + "_ms"] for r in rows) for k in _HCCL}


def _split(capture, rank, steps, rows, totals):
    """Recover per-step HCCL only where local exports agree with the bound aggregates."""
    from graph_rsi.agents import lead_prof
    if not capture or not totals:
        return
    try:
        path = lead_prof._files(capture, rank, include_json=True)["communication.json"]
        if path.stat().st_size > 64 << 20:
            return
        data = load(path)
        split = {}
        for step in steps:
            groups = data["step" + str(step)]
            items = [record["Communication Time Info"] for group in ("collective", "p2p")
                     for name, record in groups.get(group, {}).items() if not name.lower().startswith("total")]
            row = rows[step, rank]
            amounts = [{k + "_ms": item[k.title() + " Time(ms)"] for k in (*_HCCL, "elapse")} for item in items]
            split[step] = _totals(amounts, row["overlap"] + row["exposed"])
        if all(split.values()) and all(math.isclose(sum(x[k] for x in split.values()), totals[k],
                                                   abs_tol=.001) for k in _HCCL):
            for step in steps:
                rows[step, rank].update(split[step])
    except (KeyError, OSError, ValueError, TypeError, AttributeError, ArithmeticError):
        # Exports are optional for historical/remote trials. Never impute a split.
        return


def _side(report, trace, steps, complete, capture):
    ranks, table = trace
    rows = {}
    for s in steps:
        for r, item in table[s][0].items():
            rows[s, r] = {k: item[k + "_us"] / 1000 if _valid(item.get(k + "_us")) else None for k in _TRACE}
    overall = {k: _mean([row[k] for row in rows.values()]) for k in _TRACE}
    families = report["rank_imbalance"].get("hccl_by_rank", [])
    per_rank = []
    if complete and sorted(x["rank"] for x in families) == ranks:
        for family in families:
            rank = family["rank"]
            values = [rows[s, rank][k] for s in steps for k in ("exposed", "overlap")]
            totals = _totals(family["by_op"], sum(values)) if None not in values else None
            if totals:
                per_rank.append(totals)
                _split(capture, rank, steps, rows, totals)
    for k in _HCCL:
        overall[k] = _mean([r[k] / len(steps) for r in per_rank]) if len(per_rank) == len(ranks) else None
    return overall, rows


def _chains(doc):
    """An earlier collective on the short-wait peer is a lead, not a dependency edge."""
    seen = set()
    for row in doc.get("after", {}).get("wait_causes", []):
        prior = row.get("leading_short") or {}
        peer = row.get("short_wait_rank")
        if (prior.get("same_group") is not False or prior.get("group") == row.get("group")
                or peer not in prior.get("ranks", []) or row.get("long_wait_rank") is None
                or row["step"] in seen):
            continue
        seen.add(row["step"])
        yield dict(step=row["step"], peer=peer, waiting_rank=row["long_wait_rank"],
                   downstream={k: row.get(k) for k in ("op", "group", "sequence", "ranks", "wait_spread_us")},
                   earlier_on_peer={k: prior.get(k) for k in ("op", "group", "sequence", "ranks",
                                                               "rank_wait_us", "clipped")},
                   counterevidence=row.get("counterevidence", []))


def _compare(doc, reports, captures=None):
    cross = cause.compare(*reports)
    if not cross["available"]:
        return dict(available=False, reason=cross["reason"])
    ranks, steps = cross["ranks"], cross["steps"]
    traces = [cause._trace(rep) for rep in reports]
    sides = [_side(rep, tr, steps, cross["complete"], cap)
             for rep, tr, cap in zip(reports, traces, captures or (None, None), strict=True)]
    (a, before), (b, after) = sides
    delta = {k: cause._diff(b[k], a[k]) for k in a}
    signals = list(cross["signals"])
    if not cross["complete"]:
        signals.append("partial_steps_no_hccl_totals")
    if None in delta.values():
        signals.append("missing_or_unreconciled_metrics")
    if (delta["overlap"] or 0) > 0 and (delta["compute"] or 0) > 0:
        signals.append("more_overlap_and_more_compute_time")
    if (delta["wait"] or 0) > 0 and delta["transit"] is not None and delta["transit"] <= 0:
        signals.append("wait_up_without_more_transit")
    slow = []
    for s in steps:
        old, new = traces[0][1][s][1], traces[1][1][s][1]
        # The critical rank can change. Compare each step's own stragglers.
        critical = {k: cause._diff(after[s, new][k], before[s, old][k]) for k in _TRACE}
        slow.append(dict(step=s, parent=old, candidate=new, max_stage_delta_ms=critical.pop("stage"),
                         slowest_delta_ms=critical))
    info = dict(available=True, mean_delta_ms=delta, slowest=slow, signals=signals,
                rank_steps=len(ranks) * len(steps))
    if captures is None:
        return info
    keys = (*_TRACE, *_HCCL)
    rows = [[s, r, *(cause._diff(after[s, r].get(k), before[s, r].get(k)) for k in keys)]
            for s in steps for r in ranks]
    if any(None in row[-2:] for row in rows):
        signals.append("step_hccl_split_unavailable")
    return dict(info, parent_mean_ms=a, candidate_mean_ms=b,
                paired_delta_ms=dict(columns=["step", "rank", *keys], rows=rows),
                possible_cross_group_links=list(_chains(doc))[:2],
                rank0_matched_kernel_changes=[k for k in doc.get("kernel_changes", [])
                                              if k["calls"][0] == k["calls"][1]][:3],
                basis="Candidate minus parent on common rank/steps. Slowest ranks chosen independently. "
                      "HCCL event sums are not additive to stage. Step HCCL splits use reconciled local exports. "
                      "Links are prior other-group calls on possible peers, not proven dependencies or aligned clocks. "
                      "Kernel and link fields ending in _us are microseconds. Check fixed predecessor to first "
                      "consumer, queue gaps and resource contention before inferring savings. Profile timings "
                      "cannot explain unprofiled drift by subtraction. Missing metrics are null.")


def _read(out, trial_id, detail):
    out = storage.ledger(out)
    state = load(out / "campaign.json")
    tools = SimpleNamespace(out=out)
    trial = profiling._preflight(tools, state, trial_id)
    key = trial["id"]
    ids = dict(trial_id=key, parent=trial["parent"], candidate=trial["sha256"], diagnostic_only=True)
    control = trial.get("metrics", {}).get("contemporary_parent")
    if control:
        if (control.get("parent_sha256") != trial["parent"]
                or control.get("candidate_sha256") != trial["sha256"]
                or control.get("diagnostic_only") is not True
                or control.get("available") and control.get("b_ms") != trial["metrics"].get("step_ms")):
            raise ValueError("Mismatched contemporary parent")
        ids["contemporary_parent"] = {k: v for k, v in control.items()
                                      if k not in ("stages", "parent_sha256", "candidate_sha256")}
    if key not in state.get("candidate_reads", {}):
        return dict(ids, available=False, reason="no_recorded_evidence")
    doc = candidates._document(tools, state, trial)
    if not doc["available"]:
        return dict(ids, available=False, reason=doc.get("reason", "missing_capture"))
    ref, label = doc["reference_id"], doc["current_id"]
    if (label != "candidate-" + key or set(doc["report_hashes"]) != {ref, label}
            or not any(e["id"] == ref and e["stage"] in ("profile", "profile-pass")
                       and e["sha256"] == trial["parent"] and e["decision"] == "ok"
                       for e in state["events"][:state["events"].index(trial)])):
        raise ValueError("Wrong critical path parent or candidate")
    reports = [candidates._archive(tools, state, name) for name in (ref, label)]
    captures = None
    if detail:
        from graph_rsi.agents import lead_prof
        folders = lead_prof._captures(out, key)
        captures = [v[1] if (v := folders.get(side)) and v[0] == name else None
                    for side, name in (("parent", ref), ("candidate", label))]
    return dict(ids, **_compare(doc, reports, captures))


def brief(out, trial_id):
    """Bounded overview from frozen reports only. No raw access during observe."""
    return _read(out, trial_id, False)


def read(out, trial_id):
    """Expand a past or current preflight and optionally reconcile local HCCL exports."""
    return _read(out, trial_id, True)


def rank_context(out, trial_id):
    """Preserve same-rank changes when the slowest rank switches between captures."""
    try:
        info = read(out, trial_id)
        if not info.get("available") or info.get("trial_id") != trial_id:
            return {}
        table = info["paired_delta_ms"]
        if not 0 < len(table["rows"]) <= 32:
            return {}
        return dict(trial_id=trial_id, parent=info["parent"], candidate=info["candidate"],
                    diagnostic_only=True, paired_delta_ms=table,
                    possible_cross_group_links=info["possible_cross_group_links"],
                    basis="Candidate minus parent, same rank and sampled step. Null means unavailable. "
                          "Earlier collectives on peers are clues, not proven dependencies. "
                          "Wait and transit are not additive to stage. Compare with unprofiled timing separately.")
    except (ValueError, OSError, KeyError, AttributeError, TypeError, ArithmeticError):
        return {}
