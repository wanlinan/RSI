"""Screen small DSV4.1 A/B pairs and evaluate full eight-rank A1/B1/B2/A2 trials."""

import json
import math
from pathlib import Path
from statistics import median

RANKS, STEPS, WARMUP = 8, 30, 8
# Defaults for replaying pre-existing measurement files via evaluate_quick().
# Live A/B checks supply both values from the developer's experiment.
QUICK_STEPS, QUICK_WARMUP = 8, 3
MAX_PEAK_PERCENT, MAX_PEAK_BYTES = 3, 1024**3


def _read(path, steps=STEPS):
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) != steps:
            raise ValueError(f"应有 {steps} 步")
        for step, row in enumerate(rows, 1):
            if not isinstance(row, dict) or type(row.get("step")) is not int or row["step"] != step:
                raise ValueError(f"第 {step} 步缺失或乱序")
            if not isinstance(row.get("input"), str) or not row["input"].strip():
                raise ValueError(f"第 {step} 步缺少输入签名")
            if not isinstance(row.get("sample"), list) or not row["sample"]:
                raise ValueError(f"第 {step} 步缺少参数抽样")
            values = [row.get("ms"), row.get("loss"), row.get("grad_norm"), *row["sample"]]
            if not all(type(x) in (int, float) and math.isfinite(x) for x in values):
                raise ValueError(f"第 {step} 步测量缺失或非有限")
            if row["ms"] <= 0 or row["grad_norm"] < 0:
                raise ValueError(f"第 {step} 步耗时或梯度范数无效")
            if not isinstance(row.get("fx"), str) or not row["fx"].strip():
                raise ValueError(f"第 {step} 步缺少联合图签名")
            if any(type(row.get(k)) is not int or row[k] <= 0 for k in ("peak_bytes", "reserved_bytes")):
                raise ValueError(f"第 {step} 步显存无效")
        return rows
    except (OSError, ValueError, OverflowError) as exc:
        raise ValueError(f"{path} 无效，{exc}") from exc


def _mismatch(reference, run, name, baseline="A1"):
    for rank, (control, trial) in enumerate(zip(reference, run)):
        for a, b in zip(control, trial):
            where = f"{name} rank {rank} 第 {a['step']} 步"
            if a["input"] != b["input"]:
                return f"{where} 输入签名与 {baseline} 不一致"
            if len(a["sample"]) != len(b["sample"]):
                return f"{where} 参数抽样数量与 {baseline} 不一致"
            for key in ("loss", "grad_norm", "sample"):
                left, right = (a[key], b[key]) if key == "sample" else ([a[key]], [b[key]])
                for x, y in zip(left, right):
                    if abs(y - x) > 1e-5 + 1e-4 * abs(x):
                        return f"{where} {key} 超差，{baseline} 为 {x}，实测 {y}"
    return ""


def _memory_errors(control, run, name):
    for rank, (a, b) in enumerate(zip(control, run)):
        for key in ("peak_bytes", "reserved_bytes"):
            peak = max(row[key] for row in a)
            delta = max(row[key] for row in b) - peak
            if delta * 100 > MAX_PEAK_PERCENT * peak or delta > MAX_PEAK_BYTES:
                yield f"{name} rank {rank} {key} 增加 {delta / 1024**2:.2f} MiB ({delta / peak:.2%})"


def _step_time(run, warmup):
    return median(max(rank[s]["ms"] for rank in run) for s in range(warmup, len(run[0])))


def validate_window(steps, warmup):
    if type(steps) is not int or steps <= 0:
        raise ValueError("小网 training.max_steps 必须为正整数")
    if type(warmup) is not int or not 0 <= warmup < steps:
        raise ValueError("小网 warmup 必须为非负整数，且小于 training.max_steps")


def evaluate_quick(dirs: list[Path], ranks: int, *, steps=QUICK_STEPS, warmup=QUICK_WARMUP) -> dict:
    """Screen one small A/B pair. Only evaluate() can validate the formal ABBA run."""
    if type(ranks) is not int or ranks not in (2, 4):
        raise ValueError("小网初筛仅支持 2 或 4 卡")
    validate_window(steps, warmup)
    if len(dirs) != 2 or dirs[0].resolve() == dirs[1].resolve():
        raise ValueError("请按 A、B 提供两个独立测量目录")
    a, b = [[_read(d / f"rank-{r}.json", steps) for r in range(ranks)] for d in dirs]
    if any(len(list(d.glob("rank-*.json"))) != ranks for d in dirs):
        raise ValueError(f"小网初筛每个目录应有 {ranks} 份逐卡数据")
    times = [_step_time(run, warmup) for run in (a, b)]
    gain = (times[0] - times[1]) / times[0]
    if not all(math.isfinite(x) for x in (*times, gain)):
        raise ValueError("稳态耗时或收益非有限")
    error = _mismatch(a, b, "B", "A")
    reasons = [error] if error else []
    reasons.extend(_memory_errors(a, b, "B"))
    if gain <= 0:
        reasons.append(f"小网步时降幅 {gain:.4%} 未超过 0")
    changed = [r for r in range(ranks) if a[r][0]["fx"] != b[r][0]["fx"]]
    return dict(passed=not reasons, reason="，".join(reasons) or "小网初筛通过，仍需八卡 ABBA 验证",
                times_ms=times, gains=[gain], fx_changed_ranks=changed)


def evaluate(dirs: list[Path], min_gain: float) -> dict:
    """Return measured gains as fractions. Invalid data or an unstable baseline raises ValueError."""
    if len(dirs) != 4 or len({path.resolve() for path in dirs}) != 4:
        raise ValueError("请按 A1、B1、B2、A2 提供四个独立测量目录")
    if type(min_gain) not in (float, int) or not 0 <= min_gain < 1:
        raise ValueError("min_gain 应为 [0, 1) 内的小数")
    runs = [[_read(d / f"rank-{r}.json") for r in range(RANKS)] for d in dirs]
    error = _mismatch(runs[0], runs[3], "A2")
    if error:
        raise ValueError(f"对照不稳定，{error}")

    times = [_step_time(run, WARMUP) for run in runs]
    a1, b1, b2, a2 = times
    gains = [(a1 - b1) / a1, (a2 - b2) / a2]
    drift = abs(a1 - a2) / min(a1, a2)
    if not all(math.isfinite(x) for x in (*times, *gains, drift)):
        raise ValueError("稳态耗时或收益非有限")

    reasons = []
    for i, control in ((1, runs[0]), (2, runs[3])):
        error = _mismatch(runs[0], runs[i], f"B{i}")
        if error:
            reasons.append(error)
        reasons.extend(_memory_errors(control, runs[i], f"B{i}"))
    # Some optimizations change the runtime behind an unchanged FX call.
    # Report the signature comparison to the reviewer without claiming a hit.
    changed = [r for r in range(RANKS)
               if runs[0][r][0]["fx"] == runs[3][r][0]["fx"] != runs[1][r][0]["fx"] == runs[2][r][0]["fx"]]
    threshold = max(min_gain, drift)
    if min(gains) <= threshold:
        reasons.append(f"两次步时降幅 {gains[0]:.4%}、{gains[1]:.4%} 未全部超过 {threshold:.4%}")
    return dict(passed=not reasons, reason="，".join(reasons) or "数值、显存和两次步时降幅均通过",
                times_ms=times, gains=gains, drift=drift, fx_changed_ranks=changed)
