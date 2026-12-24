"""Compare two DSV4.1 candidates with their paired controls in A1/B1/B2/A2 order."""

import json
import math
from pathlib import Path
from statistics import median

RANKS, STEPS, WARMUP = 8, 30, 8


def _read(path):
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or len(rows) != STEPS:
            raise ValueError(f"应有 {STEPS} 步")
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


def _mismatch(reference, run, name):
    for rank, (control, trial) in enumerate(zip(reference, run)):
        for a, b in zip(control, trial):
            where = f"{name} rank {rank} 第 {a['step']} 步"
            if a["input"] != b["input"]:
                return f"{where} 输入签名与 A1 不一致"
            if len(a["sample"]) != len(b["sample"]):
                return f"{where} 参数抽样数量与 A1 不一致"
            for key in ("loss", "grad_norm", "sample"):
                left, right = (a[key], b[key]) if key == "sample" else ([a[key]], [b[key]])
                for x, y in zip(left, right):
                    if abs(y - x) > 1e-5 + 1e-4 * abs(x):
                        return f"{where} {key} 超差，A1 为 {x}，实测 {y}"
    return ""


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

    times = [median(max(rank[s]["ms"] for rank in run) for s in range(WARMUP, STEPS))
             for run in runs]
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
        for rank, (a, b) in enumerate(zip(control, runs[i])):
            for key in ("peak_bytes", "reserved_bytes"):
                peak = max(row[key] for row in a)
                delta = max(row[key] for row in b) - peak
                if delta * 100 > 3 * peak or delta > 1024**3:
                    reasons.append(f"B{i} rank {rank} {key} 增加 {delta / 1024**2:.2f} MiB ({delta / peak:.2%})")
    # Some optimizations change the runtime behind an unchanged FX call.
    # Report the signature comparison to the reviewer without claiming a hit.
    changed = [r for r in range(RANKS)
               if runs[0][r][0]["fx"] == runs[3][r][0]["fx"] != runs[1][r][0]["fx"] == runs[2][r][0]["fx"]]
    threshold = max(min_gain, drift)
    if min(gains) <= threshold:
        reasons.append(f"两次步时降幅 {gains[0]:.4%}、{gains[1]:.4%} 未全部超过 {threshold:.4%}")
    return dict(passed=not reasons, reason="，".join(reasons) or "数值、显存和两次步时降幅均通过",
                times_ms=times, gains=gains, drift=drift, fx_changed_ranks=changed)
