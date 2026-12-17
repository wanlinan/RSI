"""Read one Ascend profiler export. Keep kernel shares separate from wall time."""
from __future__ import annotations

import csv
import math
from collections import Counter
from itertools import chain
from pathlib import Path


_OPS = "op_statistic.csv"
_KERNELS = "kernel_details.csv"
_STEPS = "step_trace_time.csv"
_COMM = "Communication(Not Overlapped)"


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
