"""Execute one continuous experiment stage inside an already locked DSV4.1 workspace."""
from __future__ import annotations

import math
import os
import re
import shutil
import time
import traceback
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path

from graph_rsi.backends.npu import experiment, verify
from graph_rsi.backends.npu.ascend import check as _guard
from graph_rsi.backends.npu.evidence import evidence
from graph_rsi.experiment.judge import MIB, MemoryViolation, NumericalMismatch, evaluate, pressure
from graph_rsi.experiment.records import load, read_source, save, sha
from graph_rsi.tools.graph.review import pack, unpack


@contextmanager
def _settings(record_graph, min_gain, parent, parent_path):
    """Expose only this action's control, cutoff and optional graph dump to torchrun."""
    values = {"GRAPH_RSI_RECORD_FX": "1" if record_graph else "0",
              "GRAPH_RSI_MIN_GAIN": str(min_gain),
              "GRAPH_RSI_PARENT_SHA256": parent,
              "GRAPH_RSI_PARENT": str(parent_path) if parent else ""}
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


def _audit(rows, candidate):
    audits = [row["audit"]["python"] if candidate else row["audit"] for row in rows]
    hits = [audit["hits"][0] if candidate else 0 for audit in audits]
    prints = [{k: a[k] for k in ("before", "after")} for a in audits]
    if not all(re.fullmatch(verify.SHA, v) for pair in prints for v in pair.values()):
        raise ValueError("Invalid audit")
    for audit, pair in zip(audits, prints):
        if "hp" in audit:
            pair["hp"] = audit["hp"]
    return audits, hits, prints


def _rejected_measurement(root, stage, config, digest, parent):
    # Keep the timings of a completed preflight for learning, even on a
    # memory veto. No diagnostic code path can change the discard decision.
    if not stage.startswith("preflight/"):
        return {}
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
        _, hits, prints = _audit(rows, True)
        if parent:
            prior_prints = [r["audit"]["python"] for r in prior]
            if any(a["before"] != b["before"] for a, b in zip(prior_prints, prints, strict=True)):
                return {}
            evaluate(rows, experiment.baseline(), verify.CONTRACT, prior)
        return dict(step_ms=actual["step_ms"], total_ms=actual["total_ms"], compile_ms=actual["compile_ms"],
                    audit=prints, parent_sha256=parent,
                    tokens_per_s=actual["tokens_per_s"], max_error=actual["max_error"],
                    gain=1 - actual["step_ms"] / control["step_ms"],
                    cumulative_gain=1 - actual["step_ms"] / measure(original)["step_ms"],
                    peak_allocated_mib=max(actual["allocated"]) / MIB,
                    peak_reserved_mib=max(actual["reserved"]) / MIB,
                    pressure=pressure(rows, original, prior if parent else None),
                    hits=hits)
    except (OSError, ValueError, TypeError, KeyError, IndexError, ArithmeticError):
        return {}


def mismatch_diagnostic(root, config, digest, parent, mismatch):
    """Recover complete but numerically *invalid* timing for investigation only."""
    from graph_rsi.experiment.judge import mismatch_summary

    if not (isinstance(mismatch, dict) and re.fullmatch(verify.SHA, digest)
            and (not parent or re.fullmatch(verify.SHA, parent))):
        return None
    try:
        directory = root / "preflight" / digest
        contract = verify.request_contract(directory, profile=False)
        rows = experiment.records(directory, config)
        experiment.check_pass(rows, digest)
        _audit(rows, True)
        actual = evaluate(rows, experiment.baseline(), contract)
        # Check all inputs even though the first mismatch aborted the live comparator.
        for key in ("", parent) if parent else ("",):
            baseline = root / "preflight" / key if key else root / "baseline"
            ref = experiment.records(baseline, config)
            if key:
                experiment.check_pass(ref, key)
            prior = evaluate(ref, experiment.baseline(), contract)
            for rank, control in zip(rows, ref, strict=True):
                if (rank["sample_names"] != control["sample_names"]
                        or any(r["tokens"] != c["tokens"] or r["input_hash"] != c["input_hash"]
                               or len(r["sample"]) != len(c["sample"])
                               for r, c in zip(rank["steps"], control["steps"], strict=True))):
                    return None
            summary = mismatch_summary(rows, ref, contract)
            if not summary:
                continue
            # Only the original mismatch can bind this diagnostic to a receipt.
            errors = [item for item in summary.get(mismatch["field"], []) if item["rank"] == mismatch["rank"]]
            if not errors or any(errors[0][k] != mismatch[k] for k in ("step", "absolute_error", "tolerance")):
                return None
            return dict(diagnostic_only=True, numerically_valid=False, reference=key or "original",
                        observed_ms=actual["step_ms"], reference_ms=prior["step_ms"], first_by_rank=summary)
    except (OSError, ValueError, TypeError, ArithmeticError, KeyError, IndexError, AttributeError):
        pass
    return None


def _pass_diagnostic(data):
    """Extract only candidate line numbers and known failure classes, never log text."""
    pattern = r'File "(?:frozen_pass\.py|<graph_pass_[a-f0-9]{64}>)", line (\d{1,6})'
    frames = list(re.finditer(pattern, data))
    lines = sorted({int(frame[1]) for frame in frames})[:8]
    hints = {
        "NameError": "名称未定义。核对显式导入和局部变量，独立候选没有预置 torch。",
        "KeyError": "缺少键。核对当前父图节点、元数据及第二次改图时的节点状态。",
        "AttributeError": "属性不可用。核对 FX 对象类型与方法。",
        "TypeError": "核对调用签名、参数类型、重载和返回值。",
        "IndexError": "检查参数或节点序列的长度与索引。",
        "ValueError": "核对候选代码的前置条件以及各 Rank 的输入和图结构。",
    }
    # torchrun interleaves rank tracebacks. Associate the exception only with
    # the immediately preceding frame on the same rank, never with a peer.
    checks = {
        "ValueError: no_effect": "no_effect",
        "ValueError: Schedule changed FX operations, metadata or dependencies": "schedule_graph",
        "ValueError: Schedule changed collective launch or wait order": "schedule_order",
        "ValueError: Schedule crossed storage lifetime, phase, mutation or effect boundary": "schedule_boundary",
    }
    previous, groups = {}, {}
    for row in data.splitlines():
        tagged = re.fullmatch(r"\[rank([0-9]{1,4})\]:\s*(.*)", row)
        rank, text = (int(tagged[1]), tagged[2]) if tagged else (None, row.lstrip())
        line = previous.pop(rank, None)
        if frame := re.match(pattern, text):
            previous[rank] = int(frame[1])
        elif line is not None and (error := text.partition(":")[0]) in hints and ":" in text:
            groups.setdefault((error, line), set()).add(rank)
        elif text in checks:
            groups.setdefault((checks[text], None), set()).add(rank)
    if groups:
        error, line = next(iter(groups))
        if line is not None:
            note = dict(stage="pass", line=line, error=error, hint=hints[error])
        else:
            note = dict(stage="graph", error=error,
                        hint="逐卡核对命中和通信边界。替换通信的直接输入也可能触发调度检查。")
        details = [dict(error=kind, line=num, ranks=sorted(ranks - {None})[:64])
                   for (kind, num), ranks in groups.items() if ranks - {None}]
        if details:
            note["by_rank"] = details[:8]
        return lines, note
    from graph_rsi.backends.npu.contract_diagnostic import FIELDS, HINTS, MESSAGE
    if "ValueError: " + MESSAGE in data:
        note = dict(stage="hp_contract", error="GraphContractMismatch",
                    hint="HP 图接口、布局或通信签名变化。候选未进入有效计时，不能判定精度或性能。")
        match = re.search(re.escape("ValueError: " + MESSAGE) + r" \[([a-z]+):(\d{1,6}):([a-z_]+)\]", data)
        if match and match[1] in HINTS and match[3] in (*FIELDS, "metadata", "count", "structure"):
            note.update(section=match[1], index=int(match[2]), field=match[3], hint=HINTS[match[1]])
        return lines, note
    return lines, None


def _termination_progress(data):
    """Bounded progress from an interrupted launch. Never infer OOM or a valid measurement."""
    pattern = r"Training:\s*\d{1,3}%[^\r\n]{0,240}?\s(\d{1,5})/(\d{1,5})\s*\["
    progress = [(int(i), int(n)) for i, n in re.findall(pattern, data)
                if 0 < int(i) <= int(n)]
    note = {"diagnostic_only": True}
    if progress:
        note["last_logged_step"], note["total_steps"] = progress[-1]
    failure = re.search(r"failed \(exitcode: -9\) local_rank:\s*([0-7])\b", data)
    if failure:
        note["first_reported_local_rank"] = int(failure[1])
    return note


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
    items, lines, diagnostic, data = [], [], None, ""
    if (root / stage).is_dir():
        items = evidence(root, stage, "failure")["items"]
        log = root / stage / "train.log"
        if log.is_file():
            with log.open("rb") as stream:
                stream.seek(max(0, log.stat().st_size - 262144))
                data = stream.read().decode("utf8", errors="replace")
            lines, diagnostic = _pass_diagnostic(data)
        if reason == "experiment_failed":
            reason = next((issue for item in items for issue in item["issues"]), reason)
    details = dict(pass_diagnostic=diagnostic) if diagnostic else {}
    if reason == "process_killed":
        details["termination"] = _termination_progress(data)
    if isinstance(exc, NumericalMismatch) and exc.detail:
        details["mismatch"] = exc.detail
        if getattr(exc, "trace", None):
            details["accuracy_trace"] = exc.trace
    return _reply("failed", stage=stage, reason=reason, errors=items[:8], pass_lines=lines, **details)


def _measure(root, stage, config, digest, *, parent, min_gain, restore=False):
    rows = experiment.records(root / stage, config)
    candidate = stage.startswith("preflight/")
    control = None
    if candidate:
        experiment.check_pass(rows, digest)
        control = experiment.records(root / "baseline", config)
    metrics = experiment.compare(rows, control, continuous=not restore)
    audits, hits, prints = _audit(rows, candidate)
    metrics.update(peak_allocated_mib=max(metrics.pop("allocated")) / MIB,
                   peak_reserved_mib=max(metrics.pop("reserved")) / MIB,
                   hits=hits, audit=prints)
    if not candidate:
        return _reply("ok", **metrics)
    cutoff = 0 if restore else min_gain
    metrics.update(cumulative_gain=metrics["gain"], parent_sha256=parent,
                   layer_hits=[a.get("layer_hits", a["hits"]) for a in audits])
    incumbent = None
    if parent:
        incumbent = experiment.records(root / "preflight" / parent, config)
        experiment.check_pass(incumbent, parent)
        prior = [row["audit"]["python"] for row in incumbent]
        if any(a["before"] != b["before"] for a, b in zip(prior, prints, strict=True)):
            return _reply("failed", reason="graph_mismatch")
        # Original is the lifetime memory and numerical reference. Comparing
        # only to the latest parent would allow small changes to compound.
        incremental = experiment.compare(rows, incumbent, continuous=True)
        metrics.update(gain=incremental["gain"], parent_memory=incremental["memory"],
                       parent_max_error=incremental["max_error"])
    metrics["pressure"] = pressure(rows, control, incumbent)
    if parent:
        def identities(rows):
            return [(a["before"], a["after"], a.get("hp")) for a in rows]
        if not verify.changed_on_device(identities(prior), identities(prints)):
            return _reply("discard", reason="no_effect", **metrics)
    if metrics["cumulative_gain"] <= 0 or metrics["gain"] <= cutoff:
        return _reply("discard", reason="insufficient_gain", **metrics)
    return _reply("keep", **metrics)


def _verify(root, path, config, digest, *, parent, min_gain):
    report = verify.verify(root, path, parent_sha256=parent, min_gain=min_gain)
    if (report["status"] == "invalid" or report["config_sha256"] != config
            or report.get("parent_sha256") != parent or report["pass_sha256"] != digest):
        return _reply("failed", reason="invalid_verification")
    save(root / "verification.json", report)
    return _reply(report["status"], **report)


def _check_capture(folder, digest, control):
    """Verify a completed all-rank diagnostic against its unprofiled training audit."""
    from graph_rsi.tools.profiler.time import _exports
    if (folder.resolve() != folder or (folder / "exit.code").read_text().strip() != "0"
            or set(_exports(folder)) != set(range(8))):
        raise ValueError("Incomplete eight-rank capture")
    verify.request_contract(folder, profile=True)
    config = sha((folder / "config.yaml").read_bytes())
    if (folder / "config.sha256").read_text().split()[0] != config:
        raise ValueError("Profile configuration changed")
    for rank in range(8):
        row = load(folder / f"rank-{rank}.json")
        if row["rank"] != rank or row["world_size"] != 8 or len(row["steps"]) != 10:
            raise ValueError("Incomplete capture steps")
        if digest:
            experiment.check_pass([row], digest)
            actual = row["audit"]["python"]
            if any(actual.get(k) != control[rank].get(k) for k in ("before", "after", "hp")):
                raise ValueError("Profile graph does not match the timed graph")
    return config


def _candidate_profile(root, recipe, request, result):
    """Run outside the timing stage, leaving the incumbent and its profile untouched."""
    digest, parent = request["sha256"], request.get("parent_sha256", "")
    sample_memory = request.get("candidate_memory", False)
    detail = dict(available=False, sha256=digest, parent_sha256=parent, profile_memory=sample_memory)
    # Reserve the controller's minimum remaining budget for an ABBA or a new trial.
    cutoff = request["deadline"] - (1200 if result["decision"] == "keep" else 150)
    if cutoff - time.time() < 150:
        return dict(detail, reason="insufficient_profile_time")
    reference = root / "profiles" / parent / "profile-pass" if parent else root / "profile"
    if not reference.is_dir() or reference.resolve() != reference:
        return dict(detail, reason="missing_parent_profile")
    size = sum(p.stat().st_size for p in reference.rglob("*") if p.is_file() and not p.is_symlink())
    # Reserve space for the next timed jobs and temporary profiler exports.
    if shutil.disk_usage(root).free < (2 << 30) + 2 * size:
        return dict(detail, reason="insufficient_profile_space")
    control = []
    if parent:
        previous = experiment.records(root / "preflight" / parent, request["config_sha256"])
        experiment.check_pass(previous, parent)
        control = [row["audit"]["python"] for row in previous]
    try:
        reference_config = _check_capture(reference, parent, control)
    except (OSError, KeyError, TypeError, ValueError):
        return dict(detail, reason="unverified_parent_profile")
    sample = dict(request, stage="profile-pass", candidate="", deadline=cutoff,
                  profile_all_ranks=True, profile_memory=sample_memory,
                  profile_candidate=False, candidate_memory=False, diagnose_memory_veto=False)
    capture = run(root, recipe, sample, _diagnostic=True)
    if capture["decision"] != "ok":
        return dict(detail, reason=capture["metrics"].get("reason", "profile_failed"))
    folder = root / "candidate-profiles" / digest / "profile-pass"
    try:
        actual = _check_capture(folder, digest, result["metrics"]["audit"])
    except (OSError, KeyError, TypeError, ValueError):
        return dict(detail, reason="unverified_candidate_profile")
    if actual != reference_config:
        return dict(detail, reason="profile_settings_mismatch")
    detail.update(available=True, config_sha256=actual, metrics=capture["metrics"])
    return detail


def _attach_capture(root, recipe, request, result, checkpoint):
    """Capture only after validation. A diagnostic failure can never change the verdict."""
    try:
        if checkpoint:
            checkpoint(result)
        diagnostic = _candidate_profile(root, recipe, request, result)
    except (Exception, SystemExit):
        traceback.print_exc()
        diagnostic = dict(available=False, reason="profile_failed", sha256=request["sha256"],
                          parent_sha256=request.get("parent_sha256", ""),
                          profile_memory=request.get("candidate_memory", False))
    result["metrics"]["candidate_profile"] = diagnostic


def run(root: Path, recipe: Path, request: dict, *, checkpoint=None, _diagnostic=False) -> dict:
    """The caller owns device allocation, credentials, workspace exclusivity and trust."""
    action = request.get("stage")
    timeout, deadline = request.get("timeout"), request.get("deadline")
    digest, config = request.get("sha256", ""), request.get("config_sha256")
    candidate = request.get("candidate", "")
    profile_all_ranks = request.get("profile_all_ranks", False)
    profile_memory = request.get("profile_memory", False)
    profile_candidate = request.get("profile_candidate", False)
    candidate_memory = request.get("candidate_memory", False)
    diagnose_veto = request.get("diagnose_memory_veto", False)
    min_gain = request.get("min_gain")
    parent, restore = request.get("parent_sha256", ""), request.get("restore", False)
    needs_source = action in ("preflight", "profile-pass", "verify")
    if (action not in ("baseline", "profile", "preflight", "profile-pass", "verify")
            or type(profile_candidate) is not bool or type(candidate_memory) is not bool
            or type(diagnose_veto) is not bool or (diagnose_veto and not profile_candidate)
            or (candidate_memory and not profile_candidate)
            or (profile_candidate and (restore or action != "preflight"))
            or (_diagnostic and action != "profile-pass")
            or type(profile_memory) is not bool or (profile_memory and not profile_all_ranks)
            or type(profile_all_ranks) is not bool
            or (profile_all_ranks and action not in ("profile", "profile-pass"))
            or type(timeout) is not int or timeout <= 0
            or type(deadline) not in (float, int) or not math.isfinite(deadline)
            or not isinstance(config, str) or not re.fullmatch(verify.SHA, config)
            or not isinstance(digest, str) or not isinstance(candidate, str)
            or type(min_gain) is not float or not 0 < min_gain < 1
            or not isinstance(parent, str) or type(restore) is not bool
            or (parent and (not needs_source or not re.fullmatch(verify.SHA, parent)
                            or (digest == parent and action != "profile-pass")))
            or (restore and (action != "preflight" or parent))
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
        if action in ("verify", "profile-pass"):
            # Each frozen candidate gets a fresh pair of windows. A failed comparison
            # cannot be replayed or combined with runs from a different candidate.
            category = "comparisons" if action == "verify" else "profiles"
            window = root / ("candidate-profiles" if _diagnostic else category) / digest
            if window.exists():
                return _reply("blocked", reason="stage_exists")
            window.mkdir(parents=True)
            for reference in ("baseline", "preflight"):
                (window / reference).symlink_to(root / reference, target_is_directory=True)
            root = window
        if digest:
            raw = candidate.encode("utf8") if action == "preflight" else read_source(path, digest)
            if sha(raw) != digest:
                return _reply("blocked", reason="source_digest")
            # Unpack validates the wrapper and reviews each original source.
            # Every ordinary trial may append exactly one layer to its control.
            layers = unpack(raw)
            from graph_rsi.tools.graph.hp_patch import prepare
            try:
                prepare(Path(os.environ["HP_ROOT"]), layers)
            except (ValueError, SyntaxError) as exc:
                return _reply("failed", reason="hp_patch_invalid", errors=[str(exc)[:240]])
            if action != "profile-pass" and not restore:
                prefix = sha(pack([v.decode() for v in layers[:-1]])) if len(layers) > 1 else ""
                if parent != prefix:
                    return _reply("blocked", reason="parent_mismatch")
        for name in stages:
            stage = f"preflight/{digest}" if name == "preflight" else name
            if (root / stage).exists() or (name == "preflight" and path.exists()):
                return _reply("blocked", reason="stage_exists", stage=stage)
            if sha(config_file.read_bytes()) != config:
                return _reply("blocked", reason="configuration_changed", stage=stage)
            args = ["--stage", name, "--config", str(config_file), "--hp", os.environ["HP_ROOT"],
                    "--out", str(root), "--timeout", str(timeout), "--deadline", str(deadline)]
            if profile_all_ranks:
                args.append("--profile-all-ranks")
            if _diagnostic:
                args.append("--diagnostic-only")
            if profile_memory:
                args.append("--profile-memory")
            if digest:
                if name != "preflight":
                    read_source(path, digest)
                if parent:
                    read_source(parent_path, parent)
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
            save(progress / "progress.json", dict(stage="candidate-profile" if _diagnostic else stage))
            log = root / (stage.replace("/", "-") + ".log")
            with log.open("x", encoding="utf8") as out, redirect_stdout(out), redirect_stderr(out):
                try:
                    record = name in ("profile", "profile-pass")
                    with _settings(record, min_gain, parent, parent_path):
                        experiment.main(args)
                except (Exception, SystemExit):
                    traceback.print_exc()
                    raise
            if digest:
                read_source(path, digest)
            if parent:
                read_source(parent_path, parent)
        if action == "verify":
            return _verify(root, path, config, digest, parent=parent, min_gain=min_gain)
        if action in ("profile", "profile-pass"):
            return _reply("ok", **evidence(root, action, "profile"))
        measured = _measure(root, stage, config, digest, parent=parent, min_gain=min_gain, restore=restore)
        if profile_candidate and (measured["decision"] == "keep" or
                (measured["decision"] == "discard" and measured["metrics"].get("reason") == "insufficient_gain")):
            _attach_capture(root, recipe, request, measured, checkpoint)
        return measured
    except (Exception, SystemExit) as exc:
        result = _failure(root, stage, exc)
        if isinstance(exc, NumericalMismatch) and stage == f"preflight/{digest}":
            diagnostic = mismatch_diagnostic(root, config, digest, parent, exc.detail)
            if diagnostic:
                result["metrics"]["accuracy_diagnostic"] = diagnostic
        if isinstance(exc, MemoryViolation):
            verified = _rejected_measurement(root, stage, config, digest, parent)
            result["metrics"].update(verified)
            if diagnose_veto and verified:
                _attach_capture(root, recipe, request, result, checkpoint)
        return result
