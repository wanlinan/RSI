"""Execute a single Skill request inside an already locked DSV4.1 workspace."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import math
import os
from pathlib import Path
import re
import time
import traceback

from examples.hyperinfrarsi.dsv41 import experiment, verify
from .infra import source
from .judge import MIB, MemoryViolation
from .loop import save
from .npu_evidence import evidence
from .npu_review import review


def _guard():
    from .npu_guard import check
    check()


@contextmanager
def _settings(record_graph, min_gain, parent, parent_path):
    """Expose only this action's control, cutoff and optional graph dump to torchrun."""
    values = {"GRAPH_RSI_RECORD_FX": "1" if record_graph else "0",
              "GRAPH_RSI_MIN_GAIN": None if min_gain is None else str(min_gain),
              "GRAPH_RSI_PARENT_SHA256": parent if min_gain is not None else None,
              "GRAPH_RSI_PARENT": str(parent_path) if parent else ("" if min_gain is not None else None)}
    previous = {k: os.environ.get(k) for k in values}

    def apply(settings):
        for key, value in settings.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

    try:
        apply(values)
        yield
    finally:
        apply(previous)


def _reply(decision, **metrics):
    return dict(decision=decision, metrics=metrics)


def _rejected_measurement(root, stage, config, digest, parent):
    # Keep the timings of a completed preflight for learning, even on a
    # memory veto. No diagnostic code path can change the discard decision.
    if not stage.startswith("preflight/"):
        return {}
    from .judge import evaluate
    try:
        rows = experiment.records(root / stage, config)
        experiment.check_pass(rows, digest)
        original = experiment.records(root / "baseline", config)
        prior = original
        if parent:
            prior = experiment.records(root / "preflight" / parent, config)
            experiment.check_pass(prior, parent)
        def measure(values):
            return evaluate(values, experiment.baseline(), verify.CONTRACT, original)
        actual, control = measure(rows), measure(prior)
        return dict(step_ms=actual["step_ms"], total_ms=actual["total_ms"],
                    tokens_per_s=actual["tokens_per_s"], max_error=actual["max_error"],
                    gain=1 - actual["step_ms"] / control["step_ms"],
                    cumulative_gain=1 - actual["step_ms"] / measure(original)["step_ms"],
                    peak_allocated_mib=max(actual["allocated"]) / MIB,
                    peak_reserved_mib=max(actual["reserved"]) / MIB,
                    hits=[r["audit"]["python"]["hits"][0] for r in rows])
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return {}


def _failure(root, stage, exc):
    reason = "experiment_failed"
    if isinstance(exc, MemoryViolation):
        return _reply("discard", stage=stage, reason="memory_limit", memory=exc.metrics)
    if "超差" in str(exc):
        reason = "numerical_mismatch"
    elif "超时" in str(exc) or isinstance(exc, TimeoutError):
        reason = "timeout"
    elif "训练输入" in str(exc):
        reason = "inputs_changed"
    elif isinstance(exc, (KeyError, FileNotFoundError, ValueError)):
        reason = "invalid_evidence"
    items, lines = [], []
    if (root / stage).is_dir():
        items = evidence(root, stage, "failure")["items"]
        log = root / stage / "train.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 262144))
                data = stream.read().decode("utf8", errors="replace")
            pattern = r'File "(?:frozen_pass\.py|<graph_pass_[a-f0-9]{64}>)", line (\d{1,6})'
            lines = sorted(set(map(int, re.findall(pattern, data))))[:8]
        if reason == "experiment_failed":
            reason = next((issue for item in items for issue in item["issues"]), reason)
    return _reply("failed", stage=stage, reason=reason, errors=items[:8], pass_lines=lines)


def _measure(root, stage, config, digest, *, parent="", min_gain=None, restore=False):
    rows = experiment.records(root / stage, config)
    candidate = stage.startswith("preflight/")
    control = None
    if candidate:
        experiment.check_pass(rows, digest)
        control = experiment.records(root / "baseline", config)
    metrics = experiment.compare(rows, control)
    audits = [row["audit"]["python"] if candidate else row["audit"] for row in rows]
    hits = [audit["hits"][0] if candidate else 0 for audit in audits]
    prints = [{k: a[k] for k in ("before", "after")} for a in audits]
    if not all(re.fullmatch(verify.SHA, v) for pair in prints for v in pair.values()):
        raise ValueError("Invalid audit")
    metrics.update(peak_allocated_mib=max(metrics.pop("allocated")) / MIB,
                   peak_reserved_mib=max(metrics.pop("reserved")) / MIB,
                   hits=hits, audit=prints)
    if not candidate:
        return _reply("ok", **metrics)
    cutoff = verify.CONTRACT["min_gain"]
    if min_gain is not None:
        cutoff = 0 if restore else min_gain
        metrics.update(cumulative_gain=metrics["gain"], parent_sha256=parent,
                       layer_hits=[a.get("layer_hits", a["hits"]) for a in audits])
        if parent:
            incumbent = experiment.records(root / "preflight" / parent, config)
            experiment.check_pass(incumbent, parent)
            prior = [row["audit"]["python"] for row in incumbent]
            if any(a["before"] != b["before"] for a, b in zip(prior, prints, strict=True)):
                return _reply("failed", reason="graph_mismatch")
            # Original is the lifetime memory and numerical reference. Comparing
            # only to the latest parent would allow small changes to compound.
            incremental = experiment.compare(rows, incumbent)
            metrics.update(gain=incremental["gain"], parent_memory=incremental["memory"],
                           parent_max_error=incremental["max_error"])
            if all(a["after"] == b["after"] for a, b in zip(prior, prints, strict=True)):
                return _reply("discard", reason="no_effect", **metrics)
        if metrics["cumulative_gain"] <= 0:
            return _reply("discard", reason="insufficient_gain", **metrics)
    if metrics["gain"] <= cutoff:
        return _reply("discard", reason="insufficient_gain", **metrics)
    return _reply("keep", **metrics)


def _verify(root, path, config, digest, *, parent="", min_gain=None):
    options = {} if min_gain is None else dict(parent_sha256=parent, min_gain=min_gain)
    report = verify.verify(root, path, **options)
    if (report["status"] == "invalid" or report["config_sha256"] != config
            or (min_gain is not None and report.get("parent_sha256") != parent)
            or report["pass_sha256"] != digest):
        return _reply("failed", reason="invalid_verification")
    rows = experiment.records(root / "preflight" / digest, config)
    experiment.check_pass(rows, digest)
    changed = {}
    for stage in experiment.ORDER:
        current = experiment.records(root / stage, config)
        for i, (old, new) in enumerate(zip(rows, current, strict=True)):
            expected, actual = old["audit"]["python"], new["audit"]["comparison"]
            if (actual["before"] != expected["before"] or
                    (stage[0] == "B" and actual["after"] != expected["after"])):
                changed.setdefault(stage, []).append(i)
    if changed:
        report.update(status="rejected", reason="graph_mismatch", mismatched_ranks=changed)
    save(root / "verification.json", report)
    return _reply(report["status"], **report)


def run(root: Path, recipe: Path, request: dict) -> dict:
    """The caller owns device allocation, credentials, workspace exclusivity and trust."""
    action = request.get("stage")
    timeout, deadline = request.get("timeout"), request.get("deadline")
    digest, config = request.get("sha256", ""), request.get("config_sha256")
    candidate = request.get("candidate", "")
    profile_all_ranks = request.get("profile_all_ranks", False)
    continuous = "min_gain" in request
    min_gain = request.get("min_gain")
    parent, restore = request.get("parent_sha256", ""), request.get("restore", False)
    needs_source = action in ("preflight", "profile-pass", "verify")
    if (action not in ("baseline", "profile", "preflight", "profile-pass", "verify")
            or type(profile_all_ranks) is not bool
            or (profile_all_ranks and action not in ("profile", "profile-pass"))
            or type(timeout) is not int or timeout <= 0
            or type(deadline) not in (float, int) or not math.isfinite(deadline)
            or not isinstance(config, str) or not re.fullmatch(verify.SHA, config)
            or not isinstance(digest, str) or not isinstance(candidate, str)
            or (continuous and (type(min_gain) is not float or not 0 < min_gain < 1))
            or not isinstance(parent, str) or type(restore) is not bool
            or (parent and (not continuous or not needs_source or not re.fullmatch(verify.SHA, parent)
                            or (digest == parent and action != "profile-pass")))
            or (restore and (not continuous or action != "preflight" or parent))
            or bool(digest) != needs_source or (digest and not re.fullmatch(verify.SHA, digest))
            or bool(candidate) != (action == "preflight")):
        return _reply("blocked", reason="invalid_request")
    root = progress = root.resolve()
    config_file = (recipe / "config.yaml").resolve()
    path = root / "passes" / f"{digest}.py"
    parent_path = root / "passes" / f"{parent}.py"
    stages = experiment.ORDER if action == "verify" else (action,)
    stage = action
    try:
        root.mkdir(parents=True, exist_ok=True)
        if (action == "verify" and (continuous or request.get("separate_windows"))
                or continuous and action == "profile-pass"):
            # Each frozen candidate gets a fresh pair of windows. A failed comparison
            # cannot be replayed or combined with runs from a different candidate.
            window = root / ("comparisons" if action == "verify" else "profiles") / digest
            if window.exists():
                return _reply("blocked", reason="stage_exists")
            window.mkdir(parents=True)
            (window / "baseline").symlink_to(root / "baseline", target_is_directory=True)
            (window / "preflight").symlink_to(root / "preflight", target_is_directory=True)
            root = window
        if digest:
            raw = candidate.encode("utf8") if action == "preflight" else source.read(path, digest)
            if source.sha(raw) != digest:
                return _reply("blocked", reason="source_digest")
            if continuous:
                # Unpack validates the wrapper and reviews each original source.
                # Every ordinary trial may append exactly one layer to its control.
                from .npu_chain import pack, unpack
                layers = unpack(raw)
                if action != "profile-pass" and not restore:
                    prefix = source.sha(pack([v.decode() for v in layers[:-1]])) if len(layers) > 1 else ""
                    if parent != prefix:
                        return _reply("blocked", reason="parent_mismatch")
            else:
                review(raw)
        for name in stages:
            stage = f"preflight/{digest}" if name == "preflight" else name
            if (root / stage).exists() or (name == "preflight" and path.exists()):
                return _reply("blocked", reason="stage_exists", stage=stage)
            if source.sha(config_file.read_bytes()) != config:
                return _reply("blocked", reason="configuration_changed", stage=stage)
            args = ["--stage", name, "--config", str(config_file), "--hp", os.environ["HP_ROOT"],
                    "--out", str(root), "--timeout", str(timeout), "--deadline", str(deadline)]
            if profile_all_ranks:
                args.append("--profile-all-ranks")
            if digest:
                if name != "preflight":
                    source.read(path, digest)
                if parent:
                    source.read(parent_path, parent)
                args.extend(["--pass-py", str(path), "--trust-python"])
            if time.time() >= deadline:
                return _reply("blocked", stage=stage, reason="deadline")
            try:
                _guard()
            except RuntimeError:
                return _reply("blocked", stage=stage, reason="devices_busy")
            if time.time() >= deadline:
                return _reply("blocked", stage=stage, reason="deadline")
            if name == "preflight":
                path.parent.mkdir(exist_ok=True)
                with path.open("xb") as stream:
                    stream.write(raw)
            save(progress / "progress.json", dict(stage=stage))
            log = root / (stage.replace("/", "-") + ".log")
            with log.open("x", encoding="utf8") as out, redirect_stdout(out), redirect_stderr(out):
                try:
                    record = name == "profile" or (continuous and name == "profile-pass")
                    with _settings(record, min_gain, parent, parent_path):
                        experiment.main(args)
                except (Exception, SystemExit):
                    traceback.print_exc()
                    raise
            if digest:
                source.read(path, digest)
            if parent:
                source.read(parent_path, parent)
        if action == "verify":
            return _verify(root, path, config, digest, parent=parent, min_gain=min_gain)
        if action in ("profile", "profile-pass"):
            return _reply("ok", **evidence(root, action, "profile"))
        return _measure(root, stage, config, digest, parent=parent, min_gain=min_gain, restore=restore)
    except (Exception, SystemExit) as exc:
        result = _failure(root, stage, exc)
        if isinstance(exc, MemoryViolation):
            result["metrics"].update(_rejected_measurement(root, stage, config, digest, parent))
        return result
