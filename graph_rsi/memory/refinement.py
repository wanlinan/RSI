"""Read-only revision references. A rejected layer is never a new parent."""
from __future__ import annotations

import math
import re
from pathlib import Path

from graph_rsi.backends.npu.verify import CONTRACT, WINDOWS, known_contract
from graph_rsi.experiment import profiling as prof_lead, storage
from graph_rsi.experiment import scheduler as cont
from graph_rsi.experiment.judge import _finite
from graph_rsi.experiment.records import load, read_source, sha
from graph_rsi.experiment.session import DeviceTools
from graph_rsi.memory import bank
from graph_rsi.tools.graph import overlap

MAX_REVISIONS = 2
_INVALID = (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ArithmeticError, SyntaxError)


def _check(ok):
    if not ok:
        raise ValueError("Ineligible revision reference")


def _receipt(out, event):
    path = out / (event["id"] + ".json")
    _check(not path.is_symlink() and load(path) == event)
    return event["metrics"]


def _snapshot(out, status):
    """Bind even a resumed session to the controller's actual current parent."""
    tools = DeviceTools(out)
    state = load(tools.path)
    events = state["events"]
    _check(tools.config and events and not state["pending"] and
           all(re.fullmatch(r"t\d+-[0-9a-f]{8}", e["id"]) for e in events))
    actual = tools._status(state)  # local only, never invoke inspect or fetch missing evidence
    _check(all(status[k] == actual[k] for k in ("context_id", "history", "best_sha256", "analysis_parent")))
    if tools.spec.get("candidate_analysis"):
        _check(status["candidate_analyses"] == actual["candidate_analyses"])
    parent = cont.winner(events) or events[0]
    _check(parent["sha256"] == status["best_sha256"] == status["analysis_parent"])
    _receipt(tools.out, parent)
    return tools, state, parent


def _memory(data, contract=CONTRACT):
    cap = contract["memory_mib"]
    _check(not data.get("violations") and _finite(data["max_extra_mib"])
           and (cap is None or data["max_extra_mib"] <= cap)
           and all(_finite(data[k]) and -1 < data[k] <= contract["memory_slack"]
                   for k in ("allocated_growth", "reserved_growth")))


def _errors(errors):
    # Absolute + relative bounds are checked against each actual target in the
    # device worker. Its aggregate absolute errors alone cannot repeat that test.
    _check(all(_finite(errors[k]) and errors[k] >= 0 for k in ("loss", "grad_norm", "sample")))


def _rejected(tools, state, event):
    """Only a performance miss qualifies. Exclude incomplete or unsafe ABBA runs."""
    if event["decision"] == "discard":
        _check(event["metrics"]["reason"] == "insufficient_gain")
        return event
    _check(event["decision"] == "keep")
    check, = [e for e in state["events"] if e["stage"] == "verify" and e["sha256"] == event["sha256"]]
    data = _receipt(tools.out, check)
    _check(check["decision"] == data["status"] == "rejected" and not data.get("reason")
           and check["parent"] == data["parent_sha256"] == event["parent"]
           and data["pass_sha256"] == event["sha256"]
           and data["config_sha256"] == tools.device["identity"]["resources"][0]
           and known_contract(data["contract"]) and data["min_gain"] == tools.config["min_gain"]
           and any(not w["accepted"] for w in data["windows"]))
    for w, names in zip(data["windows"], WINDOWS, strict=True):
        _check(tuple(w["runs"]) == names and _finite(w["gain"]) and _finite(w["total_gain"])
               and set(w["reasons"]) <= {"steady_gain", "total_gain", "cumulative_gain", "cumulative_total_gain"}
               and w["accepted"] is (not w["reasons"]))
        _errors(w["max_error"])
        for name in names:
            _memory(w["cumulative_memory"][name], data["contract"])
            if name.startswith("B"):
                _memory(w["memory"][name], data["contract"])
    _check(_finite(data["gain"]) and data["gain"] == min(w["gain"] for w in data["windows"]))
    return check


def _submission(tools, event, layer):
    """Recover a measured candidate from its author, retaining historical approval checks."""
    from graph_rsi.tools import research
    from graph_rsi.tools.graph import hp_patch

    out, hypothesis = tools.out, event["hypothesis"]
    if tools.spec.get("autonomous") or "authorship" in hypothesis:
        doc = research.verify(tools, event["parent"], event["sha256"], layer,
                              hypothesis["overlap_anchor"], hypothesis["authorship"], direction=event["direction"],
                              report=hypothesis.get("report"))
        return doc["kind"], doc["anchor"]

    # Non-autonomous tasks have no authorship hash. Match the actual
    # submission to the measured layer and its parent, never to review comments.
    anchor = hypothesis.get("overlap_anchor") or hypothesis.get("operator_anchor")
    is_patch = hp_patch.source_only(layer.encode())
    for path in out.glob("api-*/sessions/optimizer/[0-9]*.json"):
        try:
            _check(path.resolve().is_relative_to(out.resolve()) and not path.is_symlink())
            record = load(path)
            view, proposal = record["view"], record["result"]
            if (not record.get("session_id") or view.get("autonomous") or view["parent"] != event["parent"]
                    or proposal.get("action") != "propose" or proposal["source"] != layer
                    or proposal["direction"] != event["direction"]
                    or proposal["kind"] not in ("schedule", "rewrite", "runtime", "hp_patch")
                    or is_patch != (proposal["kind"] == "hp_patch")):
                continue
            if view["task"] == "submit_pass":
                query = proposal["scope"]["anchor"]
            elif view["task"] == "propose" and view["plan"]["developer"] == "optimizer":
                query = view["plan"]["query"]
            else:
                continue
            if not anchor or anchor == query:
                return proposal["kind"], query
        except _INVALID:
            continue

    if is_patch:
        raise ValueError("Missing HyperParallel source submission")

    # Older campaigns without an optimizer still need their approved chain.
    for path in out.glob("api-*/sessions/reviewer/[0-9]*.json"):
        try:
            _check(path.resolve().is_relative_to(out.resolve()) and not path.is_symlink())
            record = load(path)
            view = record["view"]
            proposal = view["proposal"]
            if (record["result"]["verdict"] == "approve" and view["parent"] == event["parent"]
                    and view["chain_sha256"] == event["sha256"] and view["layer_sha256"] == sha(layer.encode())
                    and proposal["direction"] == event["direction"] and proposal["source"] == layer
                    and proposal["kind"] in ("schedule", "rewrite")):
                if "scope" in proposal:
                    _check(view["scope"] == proposal["scope"])
                    query = view["scope"]["anchor"]
                else:
                    query = view["plan"]["query"]
                if not anchor or query == anchor:
                    return proposal["kind"], query
        except _INVALID:
            continue
    raise ValueError("Missing candidate submission")


def _reference(snapshot, event, depth, next_test, notes=None, *, observation_only=False):
    tools, state, parent = snapshot
    out = tools.out
    data = _receipt(out, event)
    _check(event["stage"] == "preflight" and not event["restore"]
           and event["parent"] == data["parent_sha256"] == parent["sha256"])
    loss = _rejected(tools, state, event)
    control = parent["metrics"]
    _check(all(_finite(data[k]) and 0 < data[k] < 1e12 for k in ("step_ms", "total_ms", "tokens_per_s"))
           and _finite(control["step_ms"]) and 0 < control["step_ms"] < 1e12
           and _finite(data["gain"]) and math.isclose(data["gain"], 1 - data["step_ms"] / control["step_ms"],
                                                      rel_tol=0, abs_tol=1e-12))
    for prefix in ("", "parent_") if event["parent"] else ("",):
        _memory(data[prefix + "memory"])
        _errors(data[prefix + "max_error"])
    _check(len(data["audit"]) == CONTRACT["world_size"] and data["audit"] != control["audit"])
    for cand, ref in zip(data["audit"], control["audit"], strict=True):
        _check(all(re.fullmatch("[0-9a-f]{64}", cand[k]) for k in ("before", "after"))
               and (not event["parent"] or cand["before"] == ref["before"]))
    # A plain timing-only campaign can supply an outcome, never a revision or causal attribution.
    if not observation_only or tools.spec.get("profile_candidates") or "candidate_profile" in data:
        profile = data["candidate_profile"]
        key = "candidate-" + event["id"]
        report = out / ("prof-" + key + ".json")
        _check(profile["available"] is True and profile["sha256"] == event["sha256"]
               and profile["profile_memory"] is bool(tools.spec.get("profile_memory"))
               and profile["parent_sha256"] == event["parent"] and not report.is_symlink()
               and sha(report.read_bytes()) == state["report_sha256"][key])
    if notes is not None:
        note = notes[state["reflected"][loss["id"]]]
        _check(note["trial_id"] == loss["id"] and note["qualification"] == "negative"
               and note["pass_sha256"] == event["sha256"] and note["evidence_sha256"] == bank._digest(loss))
        next_test = next_test or note["limits"]
    layers = cont.best_source(out, event)
    _check(layers[:-1] == cont.best_source(out, parent if event["parent"] else None))
    kind, query = _submission(tools, event, layers[-1])
    return dict(trial_id=event["id"], parent=event["parent"], candidate=event["sha256"],
                direction=event["direction"], kind=kind, source=layers[-1], hypothesis=event["hypothesis"],
                gain=data["gain"], depth=depth, next_test=next_test, historical=notes is not None, query=query), loss


def _choose(snapshot, analyses, notes=None):
    tools, state, parent = snapshot
    events = {e["id"]: e for e in state["events"]}
    depths, latest, consumed = {}, {}, set()
    for row in analyses:
        if row["parent"] != parent["sha256"]:
            continue
        key, previous = row["trial_id"], row.get("revision_of")
        event = events[key]
        _check(event["stage"] == "preflight" and row["candidate"] == event["sha256"]
               and row["parent"] == event["parent"] and key not in depths)
        if tools.spec.get("candidate_analysis"):
            _check(row == state["candidate_diagnoses"][key]
                   and (previous or "") == event["hypothesis"].get("revision_of", ""))
        # A missing predecessor can be a read-only seed from the preceding campaign.
        depth = depths.get(previous, 0) + 1 if previous else 0
        # Newer tasks carry depth across campaigns. Never allow a receipt to reset it.
        recorded = event["hypothesis"].get("revision_depth", depth)
        _check(type(recorded) is int and recorded >= depth and (previous or not recorded))
        depths[key] = recorded
        consumed.add(previous)
        latest[event["direction"]] = row

    def rank(row):
        gain = events[row["trial_id"]]["metrics"].get("gain")
        return row["recommendation"] == "refine", gain if _finite(gain) else -math.inf

    for row in sorted(latest.values(), key=rank, reverse=True):
        key = row["trial_id"]
        if key in consumed or depths[key] >= MAX_REVISIONS:
            continue
        try:
            event = events[key]
            gain = event["metrics"]["gain"]
            if event["hypothesis"].get("overlap_anchor") and (
                    row["recommendation"] == "insufficient"
                    or overlap.saturated_only(row.get("target_comparison", {}))):
                continue
            # A keep diagnosed before ABBA can still miss the verification gate.
            fallback = ("insufficient", "promote") if event["decision"] == "keep" else ("insufficient",)
            if row["recommendation"] != "refine" and not (row["recommendation"] in fallback and gain > 0):
                continue
            reference, _ = _reference(snapshot, event, depths[key], row["next_test"], notes)
            return reference
        except _INVALID:
            continue
    return None


def select(out, status, analyses):
    """Return at most one unconsumed leaf, with at most two revisions per branch."""
    if not analyses:
        return None
    try:
        snapshot = _snapshot(Path(out), status)
        if snapshot[0].spec.get("candidate_analysis"):
            from graph_rsi.experiment import candidates
            _check(analyses == status["candidate_analyses"])
            candidates.verify(snapshot[0], snapshot[1])
        return _choose(snapshot, analyses)
    except _INVALID:
        return None


def _archives(snapshot, archive=None):
    """Yield only closed runs with the same scope, frozen chain and per-rank graph audit."""
    tools, _, parent = snapshot
    out = tools.out
    if parent["sha256"]:
        read_source(out / (parent["id"] + ".py"), parent["sha256"])
    paths = ([storage.ledger(archive)] if archive else
             [p.parent for p in sorted(storage.siblings(out, "summary.json"),
                                       key=lambda p: p.stat().st_mtime_ns, reverse=True)])
    for path in paths:
        try:
            _check(not path.is_symlink() and path.resolve() != out.resolve())
            archived = prof_lead.archive(path, tools.device, parent["sha256"])
            _check(archived["run"] != tools.device["run"] and Path(load(path / "mission.json")["memory"]) == tools.memory)
            summary = load(path / "summary.json")
            _check(summary["next_action"] == "closed" and summary["learning_complete"] is True)
            prior = _snapshot(path, summary)
            old, history, incumbent = prior
            _check(parent["sha256"] == incumbent["sha256"]
                   and parent["metrics"]["audit"] == incumbent["metrics"]["audit"])
            old._check_archive(history)  # archive() already established closed and no pending job
            yield prior, summary
        except _INVALID:
            continue


def _notes(tools):
    rows = bank._read(bank._file(tools.memory, tools.scope), tools.scope)
    return {note["id"]: note for note in rows}


def seed(out, status, archive=None):
    """Suggest one positive near miss from the last compatible, closed device run."""
    try:
        snapshot = _snapshot(Path(out), status)
        tools, state, _ = snapshot
        if any(e["stage"] == "preflight" and not e["restore"] for e in state["events"]):
            return None
        notes = _notes(tools)
        for prior, summary in _archives(snapshot, archive):
            old, history, _ = prior
            if old.spec.get("candidate_analysis"):
                analyses = summary["candidate_analyses"]
            else:
                # Earlier versions have device receipts but no per-candidate Profiler.
                analyses = [dict(trial_id=e["id"], parent=e["parent"], candidate=e["sha256"],
                                 recommendation="insufficient", next_test="")
                            for e in history["events"] if e["stage"] == "preflight" and not e["restore"]]
            return _choose(prior, analyses, notes)
    except _INVALID:
        return None
    return None


def performance_misses(out, status):
    """Read-only evidence for interaction hypotheses. Never promotes or returns a failed layer."""
    results = []
    try:
        current = _snapshot(Path(out), status)
        tools, state, _ = current
        notes = _notes(tools)
        if not notes:
            return []
        from graph_rsi.experiment import candidates
        candidates.verify(tools, state)
        previous = next(_archives(current), None)
        seen = set()
        for snapshot in [current] + ([previous[0]] if previous else []):
            owner, history, parent = snapshot
            for event in reversed(history["events"]):
                if (event["stage"] != "preflight" or event.get("restore")
                        or event["parent"] != parent["sha256"] or event["sha256"] in seen):
                    continue
                try:
                    ref, loss = _reference(snapshot, event, 0, "", notes, observation_only=True)
                except _INVALID:
                    continue
                seen.add(event["sha256"])
                item = dict(trial_id=event["id"], parent=event["parent"], failed_at=loss["stage"],
                            preflight_gain=ref["gain"], min_gain=owner.config["min_gain"],
                            profiled="candidate_profile" in event["metrics"])
                if loss["stage"] == "verify":
                    item.update(verification_id=loss["id"], verified_gain=loss["metrics"]["gain"])
                if not tools.spec.get("autonomous"):
                    item.update(direction=ref["direction"], query=ref["query"])
                results.append(item)
                if len(results) == 6:
                    return results
    except _INVALID:
        return []
    return results
