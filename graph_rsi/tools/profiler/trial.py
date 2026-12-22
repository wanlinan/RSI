"""Post-judgment DSV4.1 rank diagnostics. No sampling or acceptance decisions."""
from __future__ import annotations

import math
from statistics import median

from graph_rsi.backends.npu.verify import CONTRACT
from graph_rsi.experiment.judge import MIB


def _series(rows):
    """Use only rank, step, duration and the two per-step device peak counters."""
    world, count = CONTRACT["world_size"], CONTRACT["steps"]
    if not isinstance(rows, list) or len(rows) != world:
        raise ValueError("Incomplete ranks")
    result = []
    for rank, row in enumerate(rows):
        steps = row["steps"]
        if (type(row["rank"]) is not int or row["rank"] != rank or row.get("world_size", world) != world
                or not isinstance(steps, list) or len(steps) != count):
            raise ValueError("Incomplete rank or step sequence")
        for index, item in enumerate(steps, 1):
            a, r, t = item["peak_bytes"], item["reserved_bytes"], item["ms"]
            if (type(item["step"]) is not int or item["step"] != index
                    or type(a) is not int or type(r) is not int or not 0 < a <= r < 2**63
                    or type(t) not in (int, float) or not math.isfinite(t) or not 0 < t < 1e15):
                raise ValueError("Invalid step")
        allocated = [s["peak_bytes"] for s in steps]
        reserved = [s["reserved_bytes"] for s in steps]
        times = [s["ms"] for s in steps[CONTRACT["warmup"]:]]
        result.append(dict(allocated=allocated, reserved=reserved, times=times, slowest=0))
    for update in zip(*(r["times"] for r in result)):
        slow = max(update)
        for rank, ms in enumerate(update):
            result[rank]["slowest"] += int(ms == slow)
    return result


def _delta(actual, ref):
    """Do not confuse first differing step, first increase, and peak-to-peak change."""
    values, baseline = actual["reserved"], ref["reserved"]
    extra = [a - b for a, b in zip(values, baseline)]
    peak = max(baseline)
    delta = max(values) - peak
    return dict(allocated_delta_mib=(max(actual["allocated"]) - max(ref["allocated"])) / MIB,
                reserved_delta_mib=delta / MIB,
                reserved_growth_pct=round(100 * delta / peak, 6),
                first_reserved_change_step=next((i for i, d in enumerate(extra, 1) if d), None),
                first_reserved_increase_step=next((i for i, d in enumerate(extra, 1) if d > 0), None),
                first_above_ref_peak_step=next((i for i, v in enumerate(values, 1) if v > peak), None),
                above_ref_peak_steps=sum(v > peak for v in values),
                slowest_steps_delta=actual["slowest"] - ref["slowest"])


def pressure(rows, original, parent):
    """Summarize complete measured preflight records, including memory vetoes.

    The caller authenticates the runs and checks inputs/numerics. Neither the
    presence nor the absence of this optional evidence should affect the gate.
    """
    try:
        current, base = _series(rows), _series(original)
        previous = _series(parent) if parent is not None else None
    except (KeyError, TypeError, ValueError, OverflowError, AttributeError):
        return dict(available=False, reason="missing_or_invalid_rank_steps")
    ranks = []
    for rank, data in enumerate(current):
        peak = max(data["reserved"])
        ranks.append(dict(rank=rank, allocated_mib=max(data["allocated"]) / MIB,
                          reserved_mib=peak / MIB, reserved_peak_step=data["reserved"].index(peak) + 1,
                          slowest_steps=data["slowest"], median_ms=round(median(data["times"]), 4),
                          vs_original=_delta(data, base[rank]),
                          vs_parent=_delta(data, previous[rank]) if previous else None))
    def timing(records):
        durations = [max(step["ms"] for step in tick) for tick in
                     zip(*(r["steps"] for r in records), strict=True)]
        warm = CONTRACT["warmup"]
        return dict(first_step_ms=durations[0], warmup_ms=sum(durations[:warm]),
                    steady_total_ms=sum(durations[warm:]), total_ms=sum(durations))

    return dict(available=True, steps=CONTRACT["steps"], warmup=CONTRACT["warmup"],
                timing=dict(candidate=timing(rows), original=timing(original),
                            parent=timing(parent) if previous else None),
                parent_available=previous is not None, by_rank=ranks,
                basis="Same-rank all-step peaks in MiB. Change/increase use matching 1-based steps. "
                      "Above-ref count uses the reference run peak. Median and slowest counts exclude warmup, "
                      "including all tied ranks. No inference of allocation sites or waits.")
