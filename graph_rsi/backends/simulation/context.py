"""Portable evidence for the next Codex turn, separate from raw training artifacts."""
from __future__ import annotations

import hashlib
import json

from graph_rsi.legacy.generated_passes import REGISTRY
from graph_rsi.experiment.records import load
from graph_rsi.legacy.policy import baseline, designs, label


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def context_for(manifest, state):
    experience = state["history"]
    feedback = state["feedback"]
    capacity = manifest["agent"]["max_rounds"]
    data = dict(
        simulation=manifest["system"]["backend"] == "simulation",
        scenario=manifest["system"].get("scenario"),
        remaining_rounds=max(0, capacity - len(experience)),
        stopped=state["invalid"] >= 2,
        limits=manifest["contract"], baseline=baseline(),
        registered={name: ext.OP for name, ext in REGISTRY.items()},
        best=state["champion"], best_gain=state["best_gain"], best_round=state["best_round"],
        history=experience[-12:], history_count=len(experience),
        tight=state["tight"], **feedback,
        prior_experience=manifest["agent"].get("experience", []),
    )
    data["context_id"] = digest([digest(manifest), digest(state)])
    return data


def previous_experience(directory, simulation):
    """Copy observations for human interpretation, never inherit a decision or configuration."""
    old = load(directory / "manifest.json")
    state = load(directory / "state.json")
    previous = load(directory / "context.json")
    if ("agent" not in old or previous.get("simulation") is not simulation
            or (old["system"]["backend"] == "simulation") != simulation
            or previous.get("context_id") != digest([digest(old), digest(state)])):
        raise ValueError("仅允许参考同一模式且记录完整的 Agent 实验")
    fields = ("round", "hypothesis", "evidence", "reflection", "status", "screen", "failure",
              "confirmed_gain", "reason")
    return [{k: entry.get(k) for k in fields} for entry in state["history"][-12:]]


def _sites(campaign, state):
    audit = campaign.reference[0]["audit"]
    sites = {label(s): s for s in audit["opportunities"]}
    for site in state.get("best_sites", []):
        sites.setdefault(label(site), site)
    return dict(sites=list(sites.values()), suggested_rules=designs(campaign.profile, sites.values()))


def observe(campaign, state):
    """The profile can describe a previous champion. Always label its actual source."""
    prof = campaign.profile
    audit = campaign.reference[0]["audit"]
    if campaign.prof:
        target = "external"
    elif campaign.demo:
        target = "synthetic"
    else:
        target = state["best_round"] or "baseline"
    state["feedback"] = dict(
        round=campaign.folder.name, baseline_ms=campaign.base_ms, gate=campaign.gate,
        profile=dict(ops=prof["ops"][:16], comm_fraction=prof["comm_fraction"],
                     steps=prof["steps"], target=target),
        graph=audit.get("graph"), **_sites(campaign, state),
    )


def record(campaign, state, proposal, screen, decision):
    """Keep the best *confirmed* relative gain. A failed child never erases its parent."""
    metrics = screen.get("metrics", {})
    outcome = decision.get("failure", screen["status"])
    state["invalid"] = state["invalid"] + 1 if outcome == "invalid" else 0
    state["tight"] |= outcome == "memory"
    if state["invalid"] >= 2:
        decision.update(status="stopped", reason="连续两轮无效，停止实验并检查日志", spec=None)
    promoted = decision["status"] == "accepted" and decision["gain"] > state["best_gain"]
    if promoted:
        audit = load(campaign.folder / screen["name"] / "rank-0.json")["audit"]
        state.update(champion=screen["spec"], best_gain=decision["gain"],
                     best_round=campaign.folder.name, best_sites=audit.get("remaining", []))
        state["feedback"].update(_sites(campaign, state))
    state["feedback"]["gate"] = campaign.gate
    entry = dict(
        round=campaign.folder.name, parent=proposal["parent"], evidence=proposal["evidence"],
        hypothesis=proposal["hypothesis"], reflection=proposal.get("reflection"),
        spec=screen["spec"], screen=screen["status"], baseline_ms=campaign.base_ms,
        step_ms=metrics.get("step_ms"), screen_gain=screen.get("gain"), hits=screen.get("hits"),
        max_error=metrics.get("max_error"), memory=screen.get("memory"),
        failed_memory=decision.get("failed_memory"),
        status=decision["status"], failure=decision.get("failure"), reason=decision["reason"][:600],
        confirmed_gain=decision.get("gain"), promoted=promoted, windows=decision.get("windows", []),
    )
    state["history"].append(entry)
    decision.update(promoted=promoted, best_round=state["best_round"])
    return entry
