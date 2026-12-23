"""Read one Ascend profiler export. Keep kernel shares separate from wall time."""
from __future__ import annotations

import csv
import math
import re
import sqlite3
from collections import Counter
from contextlib import closing, contextmanager
from itertools import chain
from pathlib import Path
from statistics import median

_OPS = "op_statistic.csv"
_KERNELS = "kernel_details.csv"
_STEPS = "step_trace_time.csv"
_COMM = "Communication(Not Overlapped)"


@contextmanager
def rank_db(path, rank):
    """Expose only the requested rank of an immutable Ascend capture."""
    uri = path.resolve().as_uri() + "?mode=ro&immutable=1"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.execute("PRAGMA trusted_schema=OFF")
        db.execute("PRAGMA query_only=ON")
        ranks = db.execute("SELECT DISTINCT rankId FROM RANK_DEVICE_MAP").fetchall()
        yield db if ranks == [(rank,)] else None


def _resolve(path: Path) -> Path:
    if path.is_file() and path.name in (_OPS, _KERNELS):
        return path
    if path.is_dir():
        # Never combine profiles from distinct devices, runs or time windows.
        choice = None
        for folder in chain((path, path / "ASCEND_PROFILER_OUTPUT"),
                            path.glob("*/ASCEND_PROFILER_OUTPUT")):
            for name in (_OPS, _KERNELS):
                if (folder / name).is_file():
                    if choice is not None:
                        raise ValueError("发现多份采样，请指定单次、单卡的 ASCEND_PROFILER_OUTPUT 目录")
                    choice = folder / name
                    break
        if choice is not None:
            return choice
    raise ValueError(f"请选择含 {_OPS} 或 {_KERNELS} 的 Ascend profiler 导出目录或相应 CSV")


def _rows(path, required, devices):
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f, strict=True)
        reader.fieldnames = [s.strip() for s in reader.fieldnames or ()]
        missing = set(required).difference(reader.fieldnames)
        if missing or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path.name} 表头缺少或重复字段 {sorted(missing)}")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"{path.name} 第 {reader.line_num} 行列数异常")
            if "Device_id" in row:
                devices.add(row["Device_id"].strip())
                if "" in devices or len(devices) > 1:
                    raise ValueError("采样设备编号缺失或不一致，请只使用单卡数据")
            yield row


def _number(row, key):
    value = float(row[key])
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{key} 必须是有限的非负数")
    return value


def _step_summary(path, devices):
    if not path.is_file():
        return 0, None
    stage = exposed = 0.0
    seen = set()
    for row in _rows(path, [_COMM, "Stage"], devices):
        step = row.get("Step", str(len(seen))).strip()
        if not step or step in seen or len(seen) >= 100_000:
            raise ValueError("采样步号为空、重复或超过 100000 步")
        seen.add(step)
        duration, uncovered = _number(row, "Stage"), _number(row, _COMM)
        if duration <= 0 or uncovered > duration:
            raise ValueError("Stage 必须为正，未覆盖的通信时间不能超过它")
        stage += duration
        exposed += uncovered
    if not seen or not math.isfinite(stage):
        raise ValueError("缺少有效的 step_trace_time.csv 步时")
    return len(seen), exposed / stage


def analyze(path: str | Path) -> dict:
    """Summarize one rank. Shares use summed compute time, not step duration.

    Read op_statistic preferentially, falling back to kernel_details only if
    the summary is absent. Steps and communication are 0 and None if the
    optional step_trace_time.csv is unavailable. Never infer overlap from
    summed kernel durations, which may include concurrent streams.
    """
    source = _resolve(Path(path))
    summary = source.name == _OPS
    op, time, core = (("OP Type", "Total Time(us)", "Core Type") if summary
                      else ("Type", "Duration(us)", "Accelerator Core"))
    required = [op, time, "Count"] if summary else [op, time]
    totals, counts = Counter(), Counter()
    devices = set()
    try:
        for row in _rows(source, required, devices):
            if row.get(core, "").strip().upper() == "COMMUNICATION":
                continue
            name = row[op].strip()
            count = int(row["Count"]) if summary else 1
            if not name or len(name) > 512 or count <= 0:
                raise ValueError("算子类型或调用次数不合法")
            totals[name] += _number(row, time)
            counts[name] += count
            if len(totals) > 16_384:
                raise ValueError("算子类型超过 16384，请检查采样文件")
        steps, comm = _step_summary(source.with_name(_STEPS), devices)
    except (csv.Error, UnicodeError, OSError, ValueError) as exc:
        raise ValueError(f"读取性能采样失败，{exc}") from exc
    total = sum(totals.values())
    if total <= 0 or not math.isfinite(total):
        raise ValueError("没有可分析的计算算子耗时")
    ops = [dict(name=name, us=us, count=counts[name], share=us / total)
           for name, us in sorted(totals.items(), key=lambda pair: (-pair[1], pair[0]))]
    return dict(ops=ops, comm_fraction=comm, steps=steps, source=source.name)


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
