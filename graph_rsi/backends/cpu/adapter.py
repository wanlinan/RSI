"""Five offline stages. Python Passes use paired CPU training measurements.

The legacy chain workflow simulates two ranks. The CPU workflow maps the
measured speedup into the controller's fixed-work contract. Neither measures MFU.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import sys

if __name__ == "__main__":
    # mfu-riser starts this script in a workspace containing only candidate.json.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from graph_rsi.experiment.judge import MIB, MemoryViolation, memory_check
from graph_rsi.experiment import source


LIMITS = dict(world_size=2, memory_slack=.03, memory_mib=1024)
WORK = dict(synthetic_forward=20_000_000_000, synthetic_backward=40_000_000_000)


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def workload(graph=None, trainer=False, workload_sha256=None):
    """A synthetic 60 GFLOP update at 100 ms on two logical 1 TFLOP/s ranks."""
    if workload_sha256:
        return dict(model="offline/text-trainer-python", weights_id="cpu-fixed-seeds",
                    dataset_id=workload_sha256, optimizer="sgd", precision="fp32", routing="dense",
                    global_batch_size=1, world_size=1, nodes=["cpu"], peak_tflops_per_device=2,
                    flops_convention="simulation/normalized-cpu", model_config_sha256=workload_sha256,
                    timing_scope="normalized/paired-cpu-medians", train_steps=26, window=[7, 26])
    mixed = graph and any(s[0].startswith("cast:") for s in graph.values())
    return dict(model="simulation/text-trainer" if trainer else "simulation/fx-chains", weights_id="cpu-fixed-seeds",
                dataset_id="simulation/fixed", optimizer="sgd", precision="fp16+fp32" if mixed else "fp32", routing="dense",
                global_batch_size=2, world_size=2, nodes=["offline"], peak_tflops_per_device=1,
                flops_convention="simulation/fixed-work", model_config_sha256=_digest([WORK, graph]),
                timing_scope="simulation/max-rank-step", train_steps=22, window=[3, 22])


def actions(candidate):
    """Bind the ordered rule IDs and simulated scratch policy to the controller plan."""
    if candidate["scope"] == "python":
        return ["python-" + item["sha256"] for item in candidate["rules"]]
    ids = [item["id"] for item in candidate["rules"]]
    return [*ids, "scope=" + candidate["scope"]] if ids else []


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _hash(path):
    _require(not path.is_symlink() and path.is_file(), f"Missing or linked evidence: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read(path):
    _require(not path.is_symlink() and path.is_file(), f"Missing or linked evidence: {path.name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _write(path, data):
    # Each trial has its own directory. Never overwrite a previous stage receipt.
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, allow_nan=False, ensure_ascii=False, indent=2)


def _candidate(root, binding):
    _require(Path(os.environ["RISER_CONTEXT"]) == root / "context.json", "Foreign context")
    context = _read(root / "context.json")
    plan, config = context["plan"], context["config"]
    state = _read(root.parent.parent / "controller.json")
    _require(state["pending"] == root.name and state["config_digest"] == _digest(config),
             "Stale trial or changed controller configuration")
    workspace = Path(os.environ["RISER_WORKSPACE"]).resolve()
    _require(workspace == Path(plan["workspace"]).resolve(), "Foreign workspace")
    file = workspace / "candidate.json"
    code = config.get("workload_sha256")
    candidate = _read(file)
    paths = source.paths(candidate["rules"]) if code else ["candidate.json"]
    manifest = {name: _hash(workspace / name) for name in paths}
    _require(plan["source_paths"] == paths and manifest == context["source_manifest"]
             and _digest(manifest) == context["source_digest"] == binding["source_digest"]
             and context["trial_token"] == binding["trial_token"] and binding["trial_token"],
             "Mismatched trial token or candidate source")
    policy = config["performance_policy"]
    _require(config["workload"] == workload(config.get("graph"), config.get("trainer", False), code)
             and policy["validation_level"] == "acceptance"
             and policy["flops_accounting"]["method"] == "architecture_aware",
             "Unexpected offline workload or validation policy")
    _require(set(candidate) == {"simulation", "scope", "prior", "rules"}
             and candidate["simulation"] is True and candidate["scope"] in (("python",) if code else ("wide", "bounded"))
             and isinstance(candidate["rules"], list)
             and (candidate["prior"] is None or isinstance(candidate["prior"], dict)),
             "Invalid offline candidate")
    active = bool(candidate["rules"])
    _require(plan["actions"] == actions(candidate)
             and (plan["kind"] == "confirm" or plan["kind"] == ("candidate" if active else "baseline"))
             and (not active or plan["operator_scope"] == "equivalent_implementation"),
             "Plan and candidate disagree")
    if config.get("hyper_parallel"):
        _require(candidate == plan["candidate"] and candidate["prior"] == config["graph_profile"]
                 and config["simulation"] is True, "Plan or imported profile changed")
    return candidate, config


def _check_calibration(calibration, pair):
    """Require the first valid A/A window, tied to this trial's 20-step medians."""
    from graph_rsi.backends.cpu.codebench import AA_ATTEMPTS, AA_LIMIT
    import math

    _require(isinstance(calibration, dict) and calibration.get("accepted") is True
             and calibration.get("limit") == AA_LIMIT, "Missing A/A baseline")
    attempts = calibration["attempts"]
    _require(isinstance(attempts, list) and 1 <= len(attempts) <= AA_ATTEMPTS, "A/A retry budget exceeded")
    for index, attempt in enumerate(attempts):
        a, b = attempt["original_us"], attempt["edited_us"]
        _require(all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in (a, b)),
                 "Invalid A/A medians")
        gap = abs(a - b) / min(a, b)
        _require(attempt["spread"] == gap and (gap <= AA_LIMIT) == (index == len(attempts)-1),
                 "Inconsistent A/A spread")
    _require((a, b) == (pair["original_us"], pair["edited_us"]), "A/A medians differ from measurements")


def _check_audit(data, binding, rules, code=False):
    _require(all(data[k] == v for k, v in binding.items()), "Stale FX audit")
    parity = data["numerics"]
    equal = ("passed", "loss_equal", "grad_equal", "input_grad_equal", "update_equal")
    _require(parity["checked_seeds"] == [1337, 2026] and all(parity[k] is True for k in equal),
             "numerical_mismatch")
    audit = data["audit"]
    hits = audit["hits"]
    left, right = data["baseline_units"], data["work_units"]
    if code:
        trainer = data["trainer"]
        pair = source.measures(data)
        if not rules:
            _check_calibration(data.get("calibration"), pair)
        _require(trainer["loss_grad_update_equal"] is True and trainer["updates"] == 2
                 and trainer["entry"] == data["profile"]["graph"] == "TextTrainer.train_step"
                 and trainer["nodes"] == [left, right] and trainer["hits"] == hits
                 and audit["graph"] and [e["sha256"] for e in audit["edits"]] == [r["sha256"] for r in rules]
                 and len(hits) == len(rules) and all(type(n) is int and n > 0 for n in hits)
                 and (audit["before"] != audit["after"]) == bool(rules), "no_effect")
        return
    _require(type(left) is int and type(right) is int and 0 < right <= left and
             len(hits) == len(rules) and all(type(n) is int and n > 0 for n in hits)
             and audit["before"] and audit["after"]
             and (audit["before"] != audit["after"]) == bool(rules) == (right < left), "no_effect")


def _peaks(extra_mib):
    return dict(allocated=[10000 * MIB, (10000 + extra_mib) * MIB], reserved=[12000 * MIB] * 2)


def _benchmark(data, candidate, binding, audit_hash):
    if candidate["scope"] == "python":
        # The upstream ratio/confirmation logic consumes MFU. Encode the paired
        # median ratio at fixed nominal work. These are not 20 real MFU samples.
        pair = source.measures(data)
        ratio = pair["speedup"] if candidate["rules"] else 1.0
        samples = [dict(step=i, time_s=.1 / ratio, model_tokens=1, model_flops=sum(WORK.values()),
                        mfu_percent=source.BASE_SCORE * ratio) for i in range(7, 27)]
        return dict(**binding, audit_sha256=audit_hash, profiler_during_benchmark=False,
                    paired_cpu=pair, reference_step_us=data["reference_step_us"], cpu_step_us=data["cpu_step_us"],
                    timing_model="normalized CPU ratio only, no hardware MFU", samples=samples,
                    runtime=[dict(rank=0, steps_completed=26, **binding)])
    # Fixed half plus a half proportional to remaining FX nodes. The imported
    # profile can guide the next design, never the synthetic duration or FLOPs.
    seconds = .1 * (.5 + .5 * data["work_units"] / data["baseline_units"])
    extra = (400 if candidate["scope"] == "wide" else 100) if candidate["rules"] else 0
    # Rank 1 sets the synchronized duration. Preserve warmup records but
    # include only the frozen window in the aggregate work and timing.
    runtime = [dict(rank=i, steps_completed=22, **binding) for i in range(2)]
    ranks, samples = [], []
    for step in range(1, 23):
        duration = seconds * (2 if step < 3 else 1)
        ranks.append([dict(step=step, rank=i, time_s=duration * scale, model_tokens=64)
                      for i, scale in enumerate((.99, 1.))])
        if step >= 3:
            slowest = max(row["time_s"] for row in ranks[-1])
            tokens = sum(row["model_tokens"] for row in ranks[-1])
            samples.append(dict(step=step, time_s=slowest, model_tokens=tokens,
                                model_flops=60_000_000_000, mfu_percent=100 * 60e9 / (slowest * 2e12)))
    return dict(**binding, audit_sha256=audit_hash, profiler_during_benchmark=False,
                timing_model="synthetic 50 ms + 50 ms * remaining / original FX nodes",
                scratch_model="synthetic rank 1 full workspace 400 MiB or tiled 100 MiB",
                scope=candidate["scope"], peaks=_peaks(extra), runtime=runtime,
                rank_steps=ranks, samples=samples)


def _profile(data, binding, audit_hash):
    # The CPU probe runs outside the timed window.
    profile = data["profile"]
    _require(profile["steps"] >= 2 and profile["ops"]
             and all(row["name"] and row["count"] > 0 and row["us"] > 0 for row in profile["ops"]),
             "Missing CPU operators")
    reports = [dict(rank=i, trace=dict(steps=2, context={"Stage": 1}),
                    checks=[dict(passed=True, name="CPU operator inventory")],
                    provenance=dict(schedule=dict(warmup=2), simulation=True))
               for i in range(1 if "reference_step_us" in data else 2)]
    return dict(schema="mfu-riser-state/v1", valid=True, simulation=True, audit_sha256=audit_hash,
                measurement_binding=binding, profiling=reports,
                operators=[dict(status="PASS", source=profile["source"], hotspots=profile["ops"])])


def _original_peaks(root, active):
    """Read the original baseline committed by the controller, never the latest best."""
    fixed = _peaks(0)
    if active:
        state = _read(root.parent.parent / "controller.json")
        name = state["baseline"]
        folder = root.parent / name
        _require(folder.resolve().parent == root.parent and
                 _hash(folder / "result.json") == state["result_hashes"][name], "Invalid baseline")
        baseline = _read(folder / "result.json")
        _require(baseline["decision"] == "baseline"
                 and _hash(folder / "benchmark.json") == baseline["metrics"]["artifacts"]["benchmark.json"]
                 and _read(folder / "benchmark.json")["peaks"] == fixed, "Original baseline changed")
    return fixed


def _validate(root, binding, candidate, benchmark, profile, work):
    # Rebuild the fixture from the CPU audit and verify the exact on-disk data
    # before emitting upstream checks. Reject any missing step or rank.
    _require(_digest(_read(root / "benchmark.json")) == _digest(benchmark), "Benchmark changed")
    _require(_digest(_read(root / "profile.json")) == _digest(profile), "Profile changed")
    if candidate["scope"] == "python":
        pair = benchmark["paired_cpu"]
        extra = pair["edited_bytes"] - pair["original_bytes"]
        growth = extra / pair["original_bytes"]
        metrics = dict(cpu_allocation_growth=growth, extra_bytes=extra, violations=[])
        if candidate["rules"] and (growth > LIMITS["memory_slack"] or extra > LIMITS["memory_mib"] * MIB):
            metrics["violations"].append("cpu_allocation_traffic")
        _write(root / "memory.json", dict(**binding, metrics=metrics, unit="CPU allocation bytes per step"))
        if metrics["violations"]:
            raise MemoryViolation("CPU 每步分配量增长过大", metrics)
    else:
        baseline = _original_peaks(root, candidate["rules"])
        metrics = memory_check(benchmark["peaks"], [baseline], LIMITS)
        _write(root / "memory.json", dict(**binding, metrics=metrics, limits=LIMITS,
                                          peaks=benchmark["peaks"], baseline=baseline))
    _write(root / "flops.json", dict(**binding, model_config_sha256=work["model_config_sha256"],
           convention=work["flops_convention"],
           steps=[dict(step=s["step"], model_tokens=s["model_tokens"], components=WORK)
                  for s in benchmark["samples"]]))

    def check(file):
        return dict(passed=True, evidence=file, sha256=_hash(root / file))

    checks = {k: check("audit.json") for k in ("real_weights", "finite_loss_grad",
              "input_equivalence", "numerical_equivalence", "model_semantics")}
    if candidate["rules"]:
        checks["candidate_active"] = check("audit.json")
    checks.update(all_ranks_complete=check("benchmark.json"), timing_boundary=check("benchmark.json"),
                  independent_flops=check("flops.json"), memory_budget=check("memory.json"))
    _write(root / "measurement.json", dict(**binding, schema="mfu-riser-measurement/v1",
           workload=work, validation_level="acceptance", profiler_during_benchmark=False,
           checks=checks, runtime=benchmark["runtime"], samples=benchmark["samples"],
           profile_state="profile.json"))


def _stage(stage, root, binding):
    candidate, config = _candidate(root, binding)
    hp = config.get("hyper_parallel")
    rules = candidate["rules"]
    code = config.get("workload_sha256")
    if stage == "precheck":
        from graph_rsi.backends.cpu.fx import probe
        if code:
            from graph_rsi.backends.cpu.codebench import observe
            model, sources = source.snapshot(Path(os.environ["RISER_WORKSPACE"]), code, rules)
            observation = observe(Path(hp), sources, model)
        elif hp:
            from graph_rsi.backends.cpu.native import observe
            observation = observe(Path(hp), rules, candidate["prior"], config["graph"])
            if config["trainer"]:
                from graph_rsi.backends.cpu.trainer import verify
                check = verify(Path(hp), config["graph"], rules, candidate["prior"])
                supported = check.pop("designs")
                observation["designs"] = [rule for rule in observation["designs"] if rule in supported]
                observation["sites"] = check.pop("sites")
                observation["compiler_profile"] = observation["profile"]
                observation["profile"] = check.pop("profile")
                observation["trainer"] = check
        else:
            observation = probe(rules, candidate["prior"])
        data = {**observation, **binding}
        _write(root / "audit.json", data)
        _check_audit(data, binding, rules, code)
        _write(root / "precheck.json", dict(**binding, audit_sha256=_hash(root / "audit.json")))
        return
    data = _read(root / "audit.json")
    _check_audit(data, binding, rules, code)
    if hp and not code:
        native = data["native"]
        hits = native["audit"]["hits"]
        _require(native["passed"] is True and native["updates"] == 2
                 and len(hits) == len(rules) and all(type(n) is int and n > 0 for n in hits)
                 and data.get("compiler_profile", data["profile"])["graph"] == "HyperParallel.GraphCompiler",
                 "Native training evidence incomplete")
        if config["trainer"]:
            trainer = data["trainer"]
            _require(trainer["entry"] == data["profile"]["graph"] == "TextTrainer.train_step"
                     and trainer["loss_grad_update_equal"] is True and trainer["updates"] == 2
                     and len(trainer["hits"]) == len(rules) and all(n > 0 for n in trainer["hits"])
                     and (trainer["nodes"][0] > trainer["nodes"][1]) == bool(rules),
                     "TextTrainer evidence incomplete")
    audit_hash = _hash(root / "audit.json")
    _require(_read(root / "precheck.json") == dict(**binding, audit_sha256=audit_hash),
             "Audit changed after precheck")
    if stage == "benchmark":
        _write(root / "benchmark.json", _benchmark(data, candidate, binding, audit_hash))
    elif stage == "profile":
        _write(root / "profile.json", _profile(data, binding, audit_hash))
    elif stage == "validate":
        _validate(root, binding, candidate, _benchmark(data, candidate, binding, audit_hash),
                  _profile(data, binding, audit_hash), config["workload"])
    else:
        raise ValueError(f"Unknown stage {stage}")


def run(stage):
    if stage == "cleanup":
        return 0  # All offline work is process-local, including recovery.
    root = Path(os.environ["RISER_TRIAL_DIR"]).resolve(strict=True)
    binding = dict(simulation=True, trial_token=os.environ["RISER_TRIAL_TOKEN"],
                   source_digest=os.environ["RISER_SOURCE_DIGEST"])
    try:
        _stage(stage, root, binding)
    except Exception as error:
        from graph_rsi.backends.cpu.codebench import BaselineNoise, NumericalMismatch
        evidence = {}
        reason = "memory_limit" if isinstance(error, MemoryViolation) else f"{stage}_failed"
        if isinstance(error, BaselineNoise):
            reason = "baseline_noise"
            evidence["calibration"] = error.calibration
        if isinstance(error, NumericalMismatch):
            evidence["mismatch"] = error.mismatch
            if hasattr(error, "trace"):
                evidence["accuracy_trace"] = error.trace
        if str(error) in ("no_effect", "Candidate did not match the joint graph"):
            reason = "no_effect"
        if str(error) in ("numerical_mismatch", "FX rewrite changed loss, gradient or update"):
            reason = "numerical_mismatch"
        _write(root / "failure.json", dict(**binding, **evidence, reason=reason, detail=str(error),
               stage=stage, metrics=getattr(error, "metrics", {})))
        print(f"{stage}: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))
