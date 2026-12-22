"""Independent checks for an analysis method and its subsequent graph experiment."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from graph_rsi.agents.client import seconds_left
from graph_rsi.agents.analysis.data import kind


def digest(text):
    return sha256(text.encode("utf8")).hexdigest()


def run(source, samples, *, domain="profiler"):
    raw = json.dumps(dict(source=source, samples=samples, domain=domain), allow_nan=False).encode()
    if len(raw) > 32 * 1024 * 1024:
        raise ValueError("analysis input exceeds 32 MiB")
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "LANG") if k in os.environ}
    cmd = [sys.executable, "-I", "-B", "-S", str(Path(__file__).with_name("worker.py").resolve())]
    try:
        result = subprocess.run(cmd, env=env, input=raw, capture_output=True, timeout=seconds_left(6))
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


def assess(source, data):
    """Probe counterfactuals in addition to the full snapshot. These are not new measurements."""
    samples = data.samples()
    scores = run(source, samples)
    if any(s and not r["fx_count"] for s, r in zip(scores, data.rows)):
        raise ValueError("unmapped operator scored positive, gate on fx_count")
    ranked = sorted((i for i, s in enumerate(scores) if s), key=lambda i: (-scores[i], data.rows[i]["name"]))
    if not ranked:
        raise ValueError("no positive mapped opportunity")
    top = ranked[0]
    row, events = samples[top]
    # Keep graph and step context fixed, perturb only this operator's cost.
    def scale(factor):
        modified = row.copy()
        for k in ("us", "max_rank_us", "min_rank_us", "peak_us", "share"):
            if row[k] is not None:
                modified[k] *= factor
        return modified, [dict(e, us=e["us"] * factor) for e in events]

    controls = [(dict(row, fx_count=0, duplicates=0, chains=0), events), scale(0), scale(.37),
                (row, list(reversed(events)))]
    missing, zero, cold, replay = run(source, controls)
    if missing != 0 or zero != 0:
        raise ValueError("negative control failed: no FX or zero time must score zero")
    if not 0 <= cold < scores[top]:
        raise ValueError("lower time must reduce priority for the same graph")
    if not math.isclose(replay, scores[top], rel_tol=1e-9):
        raise ValueError("score depends on event order")
    name = data.rows[top]["name"]
    targets = data.nodes[kind(name)]
    return dict(method=digest(source), hotspot=name, nodes=[n["name"] for n in targets[:64]],
                score=scores[top], checks=dict(no_fx=missing, zero_us=zero, scaled_us=cold, replay=replay),
                evidence=data.rows[top], alternatives=[data.rows[i]["name"] for i in ranked[1:5]])


def _count(prof, target):
    if not prof or prof.get("source") != "torch_cpu" or prof.get("steps") != 2:
        return None
    rows = [row for row in prof["ops"] if kind(row["name"]) == kind(target)]
    # A missing key can also mean the sampler omitted the op. Never infer zero.
    return rows[0]["count"] if len(rows) == 1 else None


def corroborate(ctx, analysis, result, history):
    """Use the harness's trial history, never numbers or a verdict supplied by the model."""
    target = analysis["hotspot"]
    before = _count(ctx["profile"], target)
    evidence = dict(parent=ctx["parent"], hotspot=target, before=before, after=None,
                    decision=result["decision"], failure=result.get("failure"), corroborated=False)
    matches = [r for r in history if r.get("id") and r["id"] == result.get("id")]
    if len(matches) != 1:
        return evidence
    row, = matches
    after = _count(row.get("profile"), target)
    paired = row.get("paired_cpu") or {}
    evidence.update(after=after, trial=row["id"], pass_sha256=row.get("pass_sha256"),
                    speedup=paired.get("speedup"), allocation_growth=(row.get("memory") or {}).get("cpu_allocation_growth"))
    edits = [e for e in row.get("edits", []) if e["sha256"] == result.get("pass_sha256")]
    hit = any(set(edit["changed"]).intersection(analysis["nodes"])
              and any(kind(t) == kind(target) for t in edit["targets"]) for edit in edits)

    def valid(record):
        numeric = record.get("parity") or {}
        memory = record.get("memory") or {}
        return (record.get("pass_sha256") == row["pass_sha256"] and not record.get("failure")
                and memory.get("violations") == [] and (record.get("paired_cpu") or {}).get("speedup", 0) > 1
                and all(numeric.get(k) is True for k in
                        ("passed", "loss_equal", "grad_equal", "input_grad_equal", "update_equal")))

    confirmations = [r for r in history if r.get("kind") == "confirm" and r.get("parent") == row["id"]]
    final = confirmations[-1] if confirmations else {}
    evidence.update(confirmed=final.get("decision") == "confirmed", confirmation=final.get("id"),
                    confirmed_speedup=(final.get("paired_cpu") or {}).get("speedup"),
                    confirmed_count=_count(final.get("profile"), target))
    evidence["corroborated"] = bool(
        row.get("kind") == "candidate" and row.get("parent") == ctx["parent"] and hit
        and row.get("pass_sha256") == result.get("pass_sha256") and row.get("pass_sha256")
        and before and after and before > after and valid(row)
        and row["decision"] == result["decision"] == "keep"
        and result.get("retained_parent") == row["id"] and result.get("target_confirmed") is True
        and evidence["confirmed"] and evidence["confirmed_count"] == after and valid(final))
    return evidence
