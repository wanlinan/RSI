"""Collect an eight-rank Ascend baseline separately from timed comparisons."""

import csv
import json
import subprocess
import sys
from collections import Counter
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .metrics import RANKS, WARMUP

STEPS = (WARMUP + 1, WARMUP + 2)


def _timeline(events):
    """Union intervals within one device step, accounting for concurrent streams."""
    active = [0, 0]
    buckets = [0] * 4
    previous = min(events)[0]
    for timestamp, kind, delta in sorted(events):
        mask = int(active[0] > 0) + 2 * int(active[1] > 0)
        buckets[mask] += timestamp - previous
        active[kind] += delta
        previous = timestamp
    return dict(gap=buckets[0], compute_only=buckets[1], communication_only=buckets[2],
                overlap=buckets[3], span=sum(buckets))


def _rank_profile(path, durations, counts):
    events = {step: [] for step in STEPS}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"Step Id", "Type", "Start Time(us)", "Duration(us)"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path} 缺少性能采样字段")
        for row in reader:
            try:
                step = int(row["Step Id"])
                if step not in events:
                    continue
                name = row["Type"].strip()
                # Device timestamps in microseconds can have 16 integer digits.
                start = int(Decimal(row["Start Time(us)"]) * 1000)
                length = int(Decimal(row["Duration(us)"]) * 1000)
                if not name or start < 0 or length <= 0:
                    raise ValueError
            except (InvalidOperation, ValueError, TypeError, AttributeError, OverflowError) as error:
                raise ValueError(f"{path} 第 {reader.line_num} 行采样无效") from error
            comm = (row.get("Accelerator Core", "").strip().upper() == "COMMUNICATION"
                    or name.lower().startswith(("hcom_", "hccl_")))
            durations[comm][name] += length
            counts[comm][name] += 1
            events[step].extend(((start, comm, 1), (start + length, comm, -1)))
    if not all(events.values()):
        raise ValueError(f"{path} 缺少第 9、10 步完整采样")
    return [_timeline(events[step]) for step in STEPS]


def summarize(out: Path) -> dict:
    fx = out / "rank-0.fx.py"
    if not fx.is_file() or not fx.stat().st_size:
        raise ValueError(f"基线缺少联合图 {fx}")
    durations, counts = [Counter(), Counter()], [Counter(), Counter()]
    samples = []
    for rank in range(RANKS):
        root = out / "profile" / f"rank_{rank}"
        files = list(root.rglob("kernel_details.csv"))
        if len(files) != 1:
            raise ValueError(f"{root} 应有且仅有一份 kernel_details.csv")
        samples.extend(_rank_profile(files[0], durations, counts))

    def hotspots(is_comm):
        return [dict(op=name[:128], mean_ms=round(ns / len(samples) / 1e6, 4),
                     calls_per_rank_step=counts[is_comm][name] / len(samples))
                for name, ns in durations[is_comm].most_common(12)]

    means = {key: round(sum(s[key] for s in samples) / len(samples) / 1e6, 4)
             for key in samples[0]}
    return dict(ranks=RANKS, steps=list(STEPS), samples=len(samples), mean_timeline_ms=means,
                compute=hotspots(False), communication=hotspots(True), graph=fx.name,
                note="每卡每步平均，时间单位为毫秒。时间线按设备事件区间求并集，热点按内核时长累加，"
                     "通信可含等待。采样用于规划，收益由独立的四次训练判定。")


def profile_baseline(best: Path, config: Path, out: Path) -> dict:
    out = out.resolve()
    out.mkdir(parents=True)
    cmd = [sys.executable, str(Path(__file__).with_name("measure.py")),
           str(config.resolve(strict=True)), str(out), "--profile"]
    log = out / "train.log"
    print(f"[八卡基线采样] {out}", flush=True)
    with log.open("wb") as stream:
        result = subprocess.run(cmd, cwd=best, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"基线采样失败，见 {log}")
    data = summarize(out)
    (out / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    return data
