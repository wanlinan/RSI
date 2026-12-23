"""Three-layer, non-promoting DSV4.1 screens inside a locked, dedicated deployment."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from tempfile import mkdtemp
from unittest.mock import patch

from graph_rsi.backends.npu import experiment, guard, verify
from graph_rsi.experiment import judge, source
from graph_rsi.experiment.records import load, save
from graph_rsi.tools.graph import chain
from graph_rsi.tools.profiler.fx import _barrier


CONTRACT = dict(verify.CONTRACT, steps=12, warmup=4)
SPEC = dict(spec=experiment.baseline(), contract=CONTRACT, profile=False)


def _digest(value):
    return source.sha(json.dumps(value, sort_keys=True, allow_nan=False).encode())


def _windows(rows):
    """Mirror replay's interval sets, including wait-only moves, on each live rank."""
    by_name = {row["name"]: i for i, row in enumerate(rows)}
    if len(by_name) != len(rows):
        raise ValueError("duplicate FX node")
    windows = {}
    for i, launch in enumerate(rows):
        if _barrier(launch) != "collective" or len(launch["users"]) != 1:
            continue
        j = by_name[launch["users"][0]]
        if j > i and _barrier(rows[j]) == "wait":
            windows[launch["name"]] = _digest(sorted(row["name"] for row in rows[i+1:j]))
    return windows


def _rank_main():
    from graph_rsi.backends.npu import pass_worker
    transform = pass_worker.transform

    def audited(gm, layers):
        report = transform(gm, layers)
        report["screen_windows"] = _windows(report["graph"])
        return report

    with patch.object(pass_worker, "transform", audited):
        pass_worker.main()


def _sources(request, affinity):
    pair = []
    for prefix in ("parent_", ""):
        raw = request[prefix + "source"].encode()
        if not raw.strip() or len(raw) > 256 * 1024 or source.sha(raw) != request[prefix + "sha256"]:
            raise ValueError("source_digest")
        pair.append((raw, chain.unpack(raw)))
    (parent, prior), (candidate, layers) = pair
    members = request["members"]
    if (not isinstance(members, list) or not all(isinstance(x, str) and x for x in members)
            or len(set(members)) != len(members)):
        raise ValueError("invalid_members")
    if affinity:
        from graph_rsi.backends.npu import affinity as cpu
        if members or candidate != parent or _digest(request["cpu_map"]) != _digest(cpu.plan()):
            raise ValueError("invalid_affinity")
    elif layers[:-1] != prior:
        raise ValueError("parent_mismatch")
    return pair


def _launch(directory, config, raw, env, deadline, module, cpu_map=None):
    experiment._remaining(deadline, 900)
    guard.check()
    frozen = directory / "config.yaml"
    path = directory / "frozen_pass.py"
    frozen.write_bytes(config)
    path.write_bytes(raw)
    save(directory / "request.json", SPEC)
    env = dict(env, RSI_TRIAL_DIR=str(directory), GRAPH_RSI_TRUST_PYTHON="1",
               GRAPH_RSI_PASS=str(path), GRAPH_RSI_SHA256=source.sha(raw),
               GRAPH_RSI_RECORD_FX="0", GRAPH_RSI_MIN_GAIN="0.003")
    for key in ("GRAPH_RSI_PARENT", "GRAPH_RSI_PARENT_SHA256", "RSI_SCREEN_CPU_MAP"):
        env.pop(key, None)
    if cpu_map is not None:
        env["RSI_SCREEN_CPU_MAP"] = json.dumps(cpu_map)
    experiment._run([sys.executable, "-c", experiment._CHECK], Path(env["HP_ROOT"]), env,
                    directory / "device.log", experiment._remaining(deadline, 150))
    experiment._run([sys.executable, "-B", "-m", "torch.distributed.run", "--standalone",
                     "--nproc_per_node=8", "--max_restarts=0", "--module",
                     experiment.MODULE + module, str(frozen)], directory, env,
                    directory / "train.log", experiment._remaining(deadline, 900))


def _records(directory, config, snapshot):
    raw, layers = snapshot
    files = [directory / f"rank-{i}.json" for i in range(8)]
    if (directory.resolve() != directory or any(p.is_symlink() for p in files)
            or (directory / "config.yaml").read_bytes() != config
            or load(directory / "request.json") != SPEC):
        raise ValueError("invalid_screen_files")
    source.read(directory / "frozen_pass.py", source.sha(raw))
    rows = [load(path) for path in files]
    experiment.check_pass(rows, source.sha(raw))
    for row in rows:
        audit = row["audit"]["python"]
        edits = audit.get("layers", audit["edits"])
        hits = audit.get("layer_hits", audit["hits"])
        current = audit["before"]
        for layer, edit, hit in zip(layers, edits, hits, strict=True):
            if (edit["sha256"] != source.sha(layer) or edit["before"] != current
                    or edit["after"] == current or type(hit) is not int or hit <= 0):
                raise ValueError("invalid_layer_audit")
            current = edit["after"]
        if current != audit["after"]:
            raise ValueError("invalid_chain_audit")
    return rows


def _coverage(parent, candidate, members, affinity):
    for a, b in zip(parent, candidate, strict=True):
        old, new = a["audit"]["python"], b["audit"]["python"]
        if affinity:
            if old != new:
                return "affinity_graph_mismatch"
            continue
        if (old["before"] != new["before"] or old["after"] != new["layers"][-1]["before"]
                or old["after"] == new["after"]):
            return "graph_mismatch"
        if members:
            left, right = old["screen_windows"], new["screen_windows"]
            if (left.keys() != right.keys()
                    or {name for name in left if left[name] != right[name]} != set(members)):
                return "strategy_coverage_mismatch"
    return None


def _measure(parent, candidate, metrics, affinity):
    actual = judge.evaluate(candidate, SPEC["spec"], CONTRACT)
    metrics.update(step_ms=actual["step_ms"], compile_ms=actual["compile_ms"],
                   gain=(metrics["parent_ms"] - actual["step_ms"]) / metrics["parent_ms"],
                   peak_allocated_mib=max(actual["allocated"]) / judge.MIB,
                   peak_reserved_mib=max(actual["reserved"]) / judge.MIB)
    try:
        metrics["max_error"] = judge.evaluate(candidate, SPEC["spec"], CONTRACT, parent)["max_error"]
        metrics["memory"] = judge.memory_check(actual, [judge.evaluate(parent, SPEC["spec"], CONTRACT)], CONTRACT)
    except judge.NumericalMismatch as exc:
        metrics.update(reason="numerical_mismatch", mismatch=exc.detail)
    except judge.MemoryViolation as exc:
        metrics.update(reason="memory_limit", memory=exc.metrics)
    except ValueError as exc:
        metrics["reason"] = "inputs_changed" if "训练输入" in str(exc) else "invalid_evidence"
        return "inconclusive"
    else:
        metrics["reason"] = "positive_gain" if metrics["gain"] > 0 else "nonpositive_gain"
        if affinity:
            return "diagnostic"
        return "promising" if metrics["gain"] > 0 else "screened_out"
    return "inconclusive" if affinity else "screened_out"


def _screen(root, recipe, request, metrics):
    import yaml
    deadline = request["deadline"]
    if type(deadline) not in (int, float):
        raise ValueError("invalid deadline")
    experiment._remaining(deadline, 900)
    affinity = request.get("mode") == "affinity"
    metrics["reason"] = "invalid_request"
    prior, proposal = _sources(request, affinity)
    metrics["reason"] = "invalid_recipe"
    original = (recipe / "config.yaml").read_bytes()
    cfg = yaml.safe_load(original)
    experiment.recipe(cfg)
    # Layers 0 and 1 have no compressed attention. Layer 2 is the first
    # consumer of the lookup rewrite in the inherited DSV4.1 chain.
    cfg["model"]["num_hidden_layers"] = 3
    cfg["training"]["max_steps"] = CONTRACT["steps"]
    config = yaml.safe_dump(cfg, sort_keys=False).encode()
    env = experiment.environment(Path(os.environ["HP_ROOT"]).resolve(strict=True))
    metrics.update(config_sha256=source.sha(config), parent_sha256=source.sha(prior[0]),
                   sha256=source.sha(proposal[0]), layers=3, steps=12, warmup=4)
    key = _digest([source.sha(original), metrics["config_sha256"], metrics["parent_sha256"],
                   env["ASCEND_RT_VISIBLE_DEVICES"], experiment.REVISION, SPEC])
    root = root.resolve()
    base = root / "screen" / key
    if base.resolve() != base:
        raise ValueError("invalid screen directory")
    base.mkdir(parents=True, exist_ok=True)
    cache = base / "parent.json"
    module = "pass_worker" if affinity else "screen_worker"
    metrics.update(reason="parent_failed", cached_parent=not affinity and cache.exists())
    save(root / "progress.json", dict(stage="screen_parent"))
    if metrics["cached_parent"]:
        metrics["reason"] = "invalid_parent_cache"
        receipt = load(cache)
        folder = base / receipt["folder"]
        if folder.resolve().parent != base or not folder.name.startswith("parent-"):
            raise ValueError("invalid cache path")
        parent = _records(folder, config, prior)
        if _digest([key, parent]) != receipt["digest"]:
            raise ValueError("parent changed")
    else:
        folder = Path(mkdtemp(prefix="parent-", dir=base))
        _launch(folder, config, prior[0], env, deadline, module)
        parent = _records(folder, config, prior)
    metrics["parent_ms"] = judge.evaluate(parent, SPEC["spec"], CONTRACT)["step_ms"]
    if not affinity and not metrics["cached_parent"]:
        save(cache, dict(folder=folder.name, digest=_digest([key, parent])))
    metrics["reason"] = "candidate_failed"
    save(root / "progress.json", dict(stage="screen_affinity" if affinity else "screen_candidate"))
    folder = Path(mkdtemp(prefix="candidate-", dir=base))
    _launch(folder, config, proposal[0], env, deadline, "affinity_worker" if affinity else module,
            request["cpu_map"] if affinity else None)
    if affinity:
        metrics["reason"] = "affinity_unverified"
        masks = [load(folder / f"affinity-{i}.json") for i in range(8)]
        if masks != [dict(rank=i, cpus=cpus) for i, cpus in enumerate(request["cpu_map"])]:
            return "inconclusive"
        metrics.update(cpu_map=request["cpu_map"], reason="candidate_failed")
    candidate = _records(folder, config, proposal)
    experiment._remaining(deadline, 900)
    issue = _coverage(parent, candidate, request["members"], affinity)
    if issue:
        metrics["reason"] = issue
        return "inconclusive"
    metrics.update(verified_ranks=8, members=len(request["members"]))
    return _measure(parent, candidate, metrics, affinity)


def run(root: Path, recipe: Path, request: dict) -> dict:
    """Called only by the screen deployment after source, identity and device locks."""
    metrics = dict(reason="invalid_request", parent_ms=None, step_ms=None, gain=None)
    try:
        decision = _screen(root, recipe, request, metrics)
    except Exception as exc:
        decision = "inconclusive"
        metrics["error"] = type(exc).__name__
        if isinstance(exc, TimeoutError) or "超时" in str(exc):
            metrics["reason"] = "deadline"
        elif "devices are occupied" in str(exc):
            metrics["reason"] = "devices_busy"
    return dict(decision=decision, metrics=metrics)


if __name__ == "__main__":
    _rank_main()
