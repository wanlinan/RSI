"""Recheck NPU numerical mismatches with a bounded, isolated locator."""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

from graph_rsi.agents.client import python_env, seconds_left


def digest(text):
    return sha256(text.encode("utf8")).hexdigest()


def run(source, samples):
    raw = json.dumps(dict(source=source, samples=samples), allow_nan=False).encode()
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("analysis input exceeds 32 MiB")
    cmd = [sys.executable, "-I", "-B", "-S", str(Path(__file__).with_name("worker.py").resolve())]
    try:
        result = subprocess.run(cmd, env=python_env(), input=raw, capture_output=True, timeout=seconds_left(6))
    except subprocess.TimeoutExpired:
        seconds_left()
        raise ValueError("analysis timed out") from None
    if result.returncode or len(result.stdout) > 1024 * 1024:
        raise ValueError("analysis worker failed")
    data = json.loads(result.stdout)
    if "error" in data:
        raise ValueError(data["error"])
    scores = data["scores"]
    if (len(scores) != len(samples) or
            any(type(v) not in (float, int) or not math.isfinite(v) or v < 0 for v in scores)):
        raise ValueError("invalid score vector")
    return scores


def _number(value):
    if type(value) not in (float, int) or not 0 <= value <= 1e30 or not math.isfinite(value):
        raise ValueError("invalid diagnostic scalar")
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


def project(mismatch, trace):
    """Only the acceptance check establishes failure, never the locator."""
    primary = _device(mismatch)
    rows = [_device(m) for m in (trace or [])[:720]]
    if primary not in rows:
        rows.append(primary)
    rows.sort(key=lambda x: (x["row"]["step"], x["row"]["rank"], x["label"]["field"]))
    if any(not bad(r["row"]) for r in rows):
        raise ValueError("invalid failure trace")
    context = dict(coverage="failed_metrics_only", ranks=sorted({r["row"]["rank"] for r in rows}))
    for i, record in enumerate(rows):
        record["row"]["order"] = i
    return dict(origin="npu", primary=primary, context=context, rows=rows)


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
    scores = run(source, full + full[::-1])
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
