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
def _record_graph(enabled):
    """Extra rank files would invalidate timed comparison receipts."""
    key = "GRAPH_RSI_RECORD_FX"
    previous = os.environ.get(key)
    os.environ[key] = "1" if enabled else "0"
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def _reply(decision, **metrics):
    return dict(decision=decision, metrics=metrics)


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


def _measure(root, stage, config, digest):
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
    if metrics["gain"] <= verify.CONTRACT["min_gain"]:
        return _reply("discard", reason="insufficient_gain", **metrics)
    return _reply("keep", **metrics)


def _verify(root, path, config, digest):
    report = verify.verify(root, path)
    if (report["status"] == "invalid" or report["config_sha256"] != config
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
    needs_source = action in ("preflight", "profile-pass", "verify")
    if (action not in ("baseline", "profile", "preflight", "profile-pass", "verify")
            or type(timeout) is not int or timeout <= 0
            or type(deadline) not in (float, int) or not math.isfinite(deadline)
            or not isinstance(config, str) or not re.fullmatch(verify.SHA, config)
            or not isinstance(digest, str) or not isinstance(candidate, str)
            or bool(digest) != needs_source or (digest and not re.fullmatch(verify.SHA, digest))
            or bool(candidate) != (action == "preflight")):
        return _reply("blocked", reason="invalid_request")
    root = progress = root.resolve()
    config_file = (recipe / "config.yaml").resolve()
    path = root / "passes" / f"{digest}.py"
    stages = experiment.ORDER if action == "verify" else (action,)
    stage = action
    try:
        root.mkdir(parents=True, exist_ok=True)
        if action == "verify" and request.get("separate_windows"):
            # Each frozen candidate gets a fresh pair of windows. A failed comparison
            # cannot be replayed or combined with runs from a different candidate.
            window = root / "comparisons" / digest
            if window.exists():
                return _reply("blocked", reason="stage_exists")
            window.mkdir(parents=True)
            (window / "baseline").symlink_to(root / "baseline", target_is_directory=True)
            (window / "preflight").symlink_to(root / "preflight", target_is_directory=True)
            root = window
        if action == "preflight":
            raw = candidate.encode("utf8")
            if source.sha(raw) != digest:
                return _reply("blocked", reason="source_digest")
            review(raw)
        for name in stages:
            stage = f"preflight/{digest}" if name == "preflight" else name
            if (root / stage).exists() or (name == "preflight" and path.exists()):
                return _reply("blocked", reason="stage_exists", stage=stage)
            if source.sha(config_file.read_bytes()) != config:
                return _reply("blocked", reason="configuration_changed", stage=stage)
            args = ["--stage", name, "--config", str(config_file), "--hp", os.environ["HP_ROOT"],
                    "--out", str(root), "--timeout", str(timeout), "--deadline", str(deadline)]
            if digest:
                if name != "preflight":
                    review(source.read(path, digest))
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
                    with _record_graph(name == "profile"):
                        experiment.main(args)
                except (Exception, SystemExit):
                    traceback.print_exc()
                    raise
            if digest:
                source.read(path, digest)
        if action == "verify":
            return _verify(root, path, config, digest)
        if action in ("profile", "profile-pass"):
            return _reply("ok", **evidence(root, action, "profile"))
        return _measure(root, stage, config, digest)
    except (Exception, SystemExit) as exc:
        return _failure(root, stage, exc)
