"""Bounded compute-kernel leads on matched rank/step samples. Never a speed verdict."""
import re
from statistics import median


_FIELDS = ("Type", "Accelerator Core", "Input Shapes", "Input Data Types", "Input Formats",
           "Output Shapes", "Output Data Types", "Output Formats")
_LABELS = ("op", "core", "shape", "dtype", "format", "output_shape", "output_dtype", "output_format")


def _valid(key):
    # Never group by a truncated signature or a redaction placeholder.
    if not all(key[:4]) or key[0].lower().startswith(("hccl", "hcom")):
        return False
    for name, value in zip(_FIELDS, key):
        if not value:
            continue
        pattern = (r"[\w.:-]+" if name == "Type" else r"[-0-9,; \[\]]+" if name.endswith("Shapes")
                   else r"[A-Z0-9_,; ]+")
        if len(value) > 120 or not re.fullmatch(pattern, value, re.ASCII):
            return False
    return True


class Signals:
    """Collect matching signatures alongside the rank-zero timeline, once per capture."""

    def __init__(self, traces):
        self.ranks = sorted(traces)
        common = set.intersection(*(set(t) for t in traces.values())) if traces else set()
        self.steps = sorted(common)[:8]
        self.common = len(common)
        self.reason = None
        if len(traces) > 8:
            self.reason = "rank_limit"
        elif self.ranks != list(range(len(traces))):
            self.reason = "incomplete_ranks"
        elif not self.steps:
            self.reason = "no_common_steps"
        self.totals = {}
        self.skipped = 0

    def add(self, rank, step, row, duration_ns):
        if self.reason or step not in self.steps or duration_ns <= 0:
            return
        key = tuple(row.get(name, "").strip().strip('"') for name in _FIELDS)
        if key not in self.totals:
            if not _valid(key):
                self.skipped += 1
                return
            # Rank zero is scanned first. A peer-only shape (e.g. uneven EP routing)
            # cannot match every rank and must not exhaust the common signature budget.
            if rank != 0:
                return
            if len(self.totals) >= 4096:
                self.reason = "signature_limit"
                return
            self.totals[key] = {}
        sample = self.totals[key].setdefault((rank, step), [0, 0])
        sample[0] += 1
        sample[1] += duration_ns

    def summary(self):
        info = dict(rank_count=len(self.ranks), steps=self.steps, common_steps=self.common,
                    skipped_signature_rows=self.skipped, observed=len(self.totals), matched=0, complete=0)
        skew, frequent = [], []
        if self.reason:
            return dict(**info, available=False, reason=self.reason)
        n = len(self.steps)
        for key, samples in self.totals.items():
            if len(samples) != n * len(self.ranks):
                continue
            info["complete"] += 1
            if any(len({samples[r, s][0] for r in self.ranks}) != 1 for s in self.steps):
                continue
            info["matched"] += 1
            calls = sum(samples[0, s][0] for s in self.steps)
            means = {r: sum(samples[r, s][1] for s in self.steps) / (1000 * calls) for r in self.ranks}
            row = {k: v for k, v in zip(_LABELS, key) if v}
            row.update(calls_per_step=calls / n, median_rank_us_per_call=round(median(means.values()), 4))
            if calls > n:
                frequent.append(row)
            if len(means) < 2:
                continue
            slow = max(means, key=means.get)
            peers = [r for r in means if r != slow]
            typical = median(means[r] for r in peers)
            if means[slow] > typical:
                slower = [s for s in self.steps if samples[slow, s][1] > median(samples[r, s][1] for r in peers)]
                skew.append(dict(**row, rank=slow, slower_steps=slower, rank_us_per_call=round(means[slow], 4),
                                 peer_median_us_per_call=round(typical, 4), ratio=round(means[slow]/typical, 4),
                                 summed_gap_us_per_step=round((means[slow]-typical)*calls/n, 3)))
        if not info["matched"]:
            return dict(**info, available=False, reason="no_matched_signatures")
        return dict(**info, available=True, basis="Equal counts per shared step. Kernel sums are not step savings.",
                    rank_skew=sorted(skew, key=lambda x: -x["summed_gap_us_per_step"])[:6],
                    frequent=sorted(frequent, key=lambda x: -x["calls_per_step"])[:6])
