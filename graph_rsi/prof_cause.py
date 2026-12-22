"""Bounded differential diagnostics over complete local traces, independent of acceptance."""
from __future__ import annotations

from collections import Counter
from statistics import fmean


_TESTS = {
    "compute_gap": "Trace the excess kernels, shapes and optimizer ownership before changing the FX graph.",
    "other_comm_gap": "Check prior HCCL group dependencies and serialization before moving a wait.",
    "stream_wait_only_gap": "Identify the producer and event on the compute stream. Check adjacent waits for relocation.",
    "unexplained_gap": "Check linked host launch intervals and unobserved streams. A residual does not prove CPU delay.",
    "noncompute_gap": "Capture overlapping HCCL and stream waits to split this noncompute interval.",
    "mixed_gap": "Check compute, stream waits and other HCCL separately on repeated group slots.",
    "inconclusive": "Retest this group and compare previous waits, transit and member order.",
    "ambiguous_wait_extrema": "Collect more steps. Do not name a single blocking rank.",
}


def _num(value):
    return type(value) in (int, float) and abs(value) < 1e35


def _diff(a, b):
    return round(a - b, 6) if _num(a) and _num(b) else None


def _mean(rows, name):
    values = [r.get(name) for r in rows]
    if values and all(map(_num, values)):
        return round(fmean(values), 6)


def _recurrence(summary, event, rank):
    steps = summary.get("common_steps", [])
    if event["step"] not in steps or len(steps) < 2:
        return None
    for record in summary.get("recurring", []):
        if (record.get("size_verified") and record["group"] == event["group"] and record["op"] == event["op"]
                and len(record["sequences"]) == len(steps) == len(record["min_wait_ranks"])
                and record["sequences"][steps.index(event["step"])] == event["sequence"]):
            return dict(slot=record["slot"], observations=len(steps), min_wait_ranks=record["min_wait_ranks"],
                        same_short_rank=rank is not None and set(record["min_wait_ranks"]) == {rank},
                        min_spread_us=round(record["min_spread_ms"] * 1000, 3))
    return None


def _explain(row, summary):
    members = row["members"]
    ranks = sorted(m["rank"] for m in members)
    if (not 2 <= len(set(ranks)) == len(members) == row["size"] or row["path_rank"] not in ranks
            or any(not all(_num(m.get(k)) and m[k] >= 0 for k in ("wait_ms", "gap_us", "compute_us"))
                   or m["compute_us"] > m["gap_us"] for m in members)):
        return None
    ordered = sorted(members, key=lambda m: m["wait_ms"])
    low, high = ordered[0], ordered[-1]
    short = low["rank"] if low["wait_ms"] != ordered[1]["wait_ms"] else None
    long = high["rank"] if high["wait_ms"] != ordered[-2]["wait_ms"] else None
    spread = round(1000 * (high["wait_ms"] - low["wait_ms"]), 6)
    item = {k: row.get(k) for k in ("step", "op", "group", "sequence", "path_rank", "previous",
                                    "group_signature", "slot", "element_count", "dtype_code")}
    item.update(ranks=ranks, short_wait_rank=short, long_wait_rank=long, wait_spread_us=spread,
                repeat=_recurrence(summary, row, short), counterevidence=[])
    if short is None or long is None:
        item.update(hypothesis="ambiguous_wait_extrema", counterevidence=["tied_wait_ranks"])
        return item

    # Contrast the SAME pair of members for every field. Independent ranges can be unrelated.
    for field in ("gap", "compute", "other_comm", "stream_wait_only", "unexplained", "host_launch_interval"):
        key = field + "_us"
        item[field + "_delta_us"] = _diff(low.get(key), high.get(key))
    for field in ("previous_wait", "transit"):
        key = field + "_ms"
        value = _diff(low.get(key), high.get(key))
        item[field + "_delta_us"] = round(1000 * value, 6) if value is not None else None

    gap = item["gap_delta_us"]
    item["noncompute_delta_us"] = _diff(gap, item["compute_delta_us"])
    item["wait_minus_gap_us"] = _diff(spread, gap)
    item["top_op_short"] = low.get("top_op")
    item["top_op_long"] = high.get("top_op")
    item["optimizer_scope"] = low.get("optimizer_scope")
    # The earlier call can belong to another communicator. Expose both
    # endpoints as a testable chain without assuming the other rank was late.
    item["leading_short"] = low.get("leading_collective")
    item["leading_long"] = high.get("leading_collective")
    item["family_short"] = low.get("leading_family")
    item["family_long"] = high.get("leading_family")
    item["gap_rank_max"] = max(m["gap_us"] for m in members) == low["gap_us"]
    # A longer gap and a similar reduction in observed wait support a testable lead.
    # The tolerance is a screening heuristic, not a confidence interval.
    caveats = item["counterevidence"]
    if gap <= 0:
        caveats.append("short_wait_member_has_no_extra_gap")
    if not item["gap_rank_max"]:
        caveats.append("another_member_has_larger_gap")
    if abs(spread - gap) > max(1.0, 0.25 * spread):
        caveats.append("gap_does_not_track_wait_spread")
    if item["repeat"] and not item["repeat"]["same_short_rank"]:
        caveats.append("short_wait_rank_changes")
    if abs(item["transit_delta_us"] or 0) >= spread:
        caveats.append("transit_difference_at_least_wait_spread")
    drivers = ["compute", "other_comm", "stream_wait_only", "unexplained"]
    if any(item[k + "_delta_us"] is None for k in drivers):
        drivers = ["compute", "noncompute"]
    largest = max(drivers, key=lambda k: item[k + "_delta_us"])
    item["hypothesis"] = ("inconclusive" if caveats else
                          "mixed_gap" if item[largest + "_delta_us"] < gap * .5 else largest + "_gap")
    return item


def explain(report):
    """Only use adjacent same-group events produced by prof_upstream.build."""
    path = report.get("communication_path", {})
    upstream = path.get("upstream", {})
    info = dict(available=False, rows=[], basis="Short-wait minus long-wait rank-local intervals, "
                "wait spread is long minus short. Hypotheses only, no clock alignment or FX attribution. "
                "Screen tolerance max(1us, 25% of spread). Unexplained time is not proof of host delay.")
    if not path.get("available") or not upstream.get("available"):
        return dict(info, reason=upstream.get("reason") or path.get("reason") or "missing_upstream")
    for row in upstream.get("rows", [])[:6]:
        if not {"members", "size", "path_rank", "step", "group", "op", "sequence"} <= row.keys():
            continue
        item = _explain(row, report.get("collective_wait", {}))
        if item:
            info["rows"].append(item)
    if not info["rows"]:
        return dict(info, reason="no_complete_member_contrasts")
    return dict(info, available=True, tests={r["hypothesis"]: _TESTS[r["hypothesis"]] for r in info["rows"]})


def _trace(report):
    imbalance = report.get("rank_imbalance", {})
    ranks = sorted(imbalance.get("ranks", []))
    if (not imbalance.get("available") or len(ranks) < 2 or imbalance.get("ranks_truncated")
            or len(set(ranks)) != len(ranks) or len(ranks) != imbalance.get("rank_count")):
        return None
    steps = {}
    for item in imbalance.get("steps", []):
        rows, slow = item["by_rank"], item["slowest_rank"]
        indexed = {r["rank"]: r for r in rows}
        if (item["step"] in steps or len(rows) != len(ranks) or sorted(indexed) != ranks
                or slow not in indexed or not all(_num(r.get("stage_us")) for r in rows)
                or indexed[slow]["stage_us"] != max(r["stage_us"] for r in rows)):
            return None
        steps[item["step"]] = indexed, slow
    return ranks, steps


def _pool(path, trace, steps):
    timings = {}
    if path:
        timings = {(w["step"], w["rank"]): w for w in path.get("steps", [])}
    rows, slow = [], []
    for step in steps:
        members, rank = trace[1][step]
        rows.extend(members.values())
        timeline = timings.get((step, rank), {})
        streams = timeline.get("async_streams") or {}
        slow.append(dict(members[rank], wait_exposed_us=timeline.get("wait_exposed_us"),
                         comm_work_us=streams.get("work_us"), comm_with_compute_us=streams.get("with_compute_us"),
                         comm_notify_wait_us=streams.get("notify_wait_us")))
    info = {"mean_" + k: _mean(rows, k) for k in ("stage_us", "compute_us", "free_us", "exposed_us", "overlap_us")}
    for field in ("stage_us", "wait_exposed_us", "exposed_us", "overlap_us", "comm_work_us",
                  "comm_with_compute_us", "comm_notify_wait_us"):
        info["slowest_" + field] = _mean(slow, field)
    a, b = info["mean_overlap_us"], info["mean_exposed_us"]
    info["overlap_pct"] = round(100 * a / (a + b), 6) if a is not None and b is not None and a + b > 0 else None
    return info


def _delta(before, after):
    return {(key.removesuffix("_pct") + "_pp" if key.endswith("_pct") else key): _diff(after[key], value)
            for key, value in before.items()}


def _operations(paths, steps):
    tables = [{(r["step"], r["op"]): r for r in path.get("by_op", [])
               if r["step"] in steps} for path in paths]
    shared = tables[0].keys() & tables[1].keys()
    for op in sorted({key[1] for key in shared}):
        selected = sorted(step for step, name in shared if name == op)
        metrics = [{k: _mean([t[s, op] for s in selected], k) for k in ("calls", "exposed_us", "wait_exposed_us")}
                   for t in tables]
        yield dict(op=op, steps=selected, delta=_delta(*metrics))


def _matched(reports, steps):
    # Job-local communicator IDs may change. Do not carry an ordinal through bucketing or reordered signatures.
    def key(row):
        return (row["step"], tuple(row["ranks"]), row["group_signature"], row["slot"], row["op"],
                row["element_count"], row["dtype_code"])
    tables = []
    for report in reports:
        rows = [row for row in explain(report)["rows"] if row["step"] in steps and row["group_signature"]
                and row["slot"] is not None and row["dtype_code"] is not None and row["element_count"] is not None]
        counts = Counter(map(key, rows))
        tables.append({key(row): row for row in rows if counts[key(row)] == 1})
    for ident in sorted(tables[0].keys() & tables[1].keys()):
        a, b = (t[ident] for t in tables)
        same_pair = (a["short_wait_rank"] is not None and a["long_wait_rank"] is not None
                     and all(a[k] == b[k] for k in ("short_wait_rank", "long_wait_rank")))
        yield dict(step=b["step"], ranks=b["ranks"], op=b["op"], slot=b["slot"], same_pair=same_pair,
                   short_wait_ranks=[a["short_wait_rank"], b["short_wait_rank"]],
                   wait_spread_delta_us=_diff(b["wait_spread_us"], a["wait_spread_us"]),
                   gap_contrast_change_us=_diff(b["gap_delta_us"], a["gap_delta_us"]) if same_pair else None,
                   hypotheses=[a["hypothesis"], b["hypothesis"]])


def compare(before, after):
    """Rank/step-matched profile comparison. Callers bind recipe, switches and graph identity."""
    info = dict(available=False, basis="Candidate minus parent, matched rank-steps. Pooled overlap in percentage "
                "points. Slowest rank selected independently per step. By-op rows are visible intersections only "
                "and nonadditive. Windows require a unique complete observed group signature. Diagnostic only.")
    reports = (before, after)
    traces = [_trace(r) for r in reports]
    if None in traces:
        return dict(info, reason="missing_or_ambiguous_rank_steps")
    if traces[0][0] != traces[1][0]:
        return dict(info, reason="rank_set_mismatch")
    steps = sorted(traces[0][1].keys() & traces[1][1].keys())
    if not steps:
        return dict(info, reason="no_common_steps")
    paths = [r.get("communication_path", {}) for r in reports]
    path_match = (all(p.get("available") and sorted(p.get("ranks", [])) == traces[0][0] for p in paths)
                  and paths[0].get("basis") == paths[1].get("basis"))
    if not path_match:
        paths = [{}, {}]

    def pair(selection):
        return [_pool(path, trace, selection) for path, trace in zip(paths, traces, strict=True)]

    a, b = pair(steps)
    by_step, signals = [], []
    for step in steps:
        ranks = [t[1][step][1] for t in traces]
        gaps = []
        for trace in traces:
            times = sorted(r["stage_us"] for r in trace[1][step][0].values())
            gaps.append(_diff(times[-1], times[-2]))
        by_step.append(dict(step=step, slowest_ranks=ranks, runner_up_gaps_us=gaps, delta=_delta(*pair([step]))))
    by_rank = []
    for rank in traces[0][0][:8]:
        ranks = [[trace[1][s][0][rank] for s in steps] for trace in traces]
        fields = ("stage_us", "compute_us", "free_us", "exposed_us", "overlap_us")
        by_rank.append(dict(rank=rank, delta=_delta(*[{k: _mean(rows, k) for k in fields} for rows in ranks])))
    change = _delta(a, b)
    if any(0 in x["runner_up_gaps_us"] for x in by_step):
        signals.append("slowest_rank_tied")
    if any(x["slowest_ranks"][0] != x["slowest_ranks"][1] for x in by_step):
        signals.append("slowest_rank_changed")
    if (change["mean_overlap_us"] or 0) > 0 and (change["mean_exposed_us"] is not None
                                               and change["mean_exposed_us"] >= 0):
        signals.append("overlap_up_but_exposure_not_down")
    if (change["slowest_wait_exposed_us"] or 0) < 0 and change["slowest_stage_us"] >= 0:
        signals.append("wait_down_but_slowest_stage_not_down")
    # A two-step mean can hide a large reversal. Flag disagreement without
    # claiming significance or inferring the cause of small sign changes.
    for metric in ("mean_exposed_us", "slowest_wait_exposed_us", "slowest_stage_us"):
        values = [x["delta"][metric] for x in by_step if x["delta"][metric] is not None]
        if values and min(values) < 0 < max(values):
            signals.append(metric.removesuffix("_us") + "_direction_varies_by_step")
    matched_windows = list(_matched(reports, steps)) if path_match else []
    if not matched_windows:
        signals.append("no_unambiguous_common_hot_window")
    elif not any(row["same_pair"] for row in matched_windows):
        signals.append("no_common_short_long_rank_pair")
    complete = all(not r["rank_imbalance"].get("steps_truncated")
                   and r["rank_imbalance"].get("common_steps") == len(steps) for r in reports)
    return dict(info, available=True, steps=steps, ranks=traces[0][0], complete=complete, by_rank=by_rank,
                path_complete=complete and change["slowest_wait_exposed_us"] is not None,
                before=a, after=b, delta=change, by_step=by_step, by_op=list(_operations(paths, steps)),
                matched_windows=matched_windows, signals=signals)
