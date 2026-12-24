"""Read-only reuse of exact same-parent trials. Nothing here selects or applies a change."""
from __future__ import annotations

from difflib import unified_diff
import re
import subprocess

from graph_rsi.agents import worktree
from graph_rsi.experiment.records import load, read_source
from graph_rsi.experiment.storage import publish_bytes
from graph_rsi.tools.graph import hp_patch
from graph_rsi.tools.hp_reader import _sources


def proposal_index(out):
    try:
        return {r["id"]: r for r in load(out / "rounds.json")["rounds"]}
    except (OSError, KeyError, ValueError, TypeError):
        return {}


def effects(status, indexed=None):
    """One row per candidate, in submission order. Keep A/B/A and ABBA separate."""
    events = [e for e in status.get("history", ()) if not e.get("restore")
              and e.get("parent") == status["analysis_parent"]]
    checks = {e["sha256"]: e for e in events if e["stage"] == "verify" and e.get("sha256")}
    rows = []
    for e in events:
        if e["stage"] != "preflight":
            continue
        check = checks.get(e.get("sha256"), {})
        result = check or e
        row = dict(id=e["id"], change=e.get("direction"), outcome=result.get("decision"),
                   reason=result.get("reason") or result.get("failure"))
        # Even a unique anchor like div_363 does not identify the underlying algorithm.
        # Use only the public proposal bound to this exact parent and candidate.
        entry = (indexed or {}).get(e["id"])
        if (entry and e.get("sha256")
                and entry.get("parent_sha256") == e.get("parent") and entry.get("sha256") == e["sha256"]):
            proposal = entry.get("hypothesis")
            if isinstance(proposal, dict) and proposal.get("report"):
                row["report_ref"] = f"/records/rounds.json → {e['id']} → hypothesis.report"
            elif isinstance(proposal, dict) and isinstance(proposal.get("mechanism"), str):
                row["proposed_change"] = proposal["mechanism"]  # Legacy index.
        if e.get("decision") in ("keep", "discard") and e.get("reason") != "no_effect":
            ms, control = e.get("step_ms"), e.get("contemporary_parent") or {}
            if control.get("available") and all(type(t) in (int, float) for t in
                                                (ms, control.get("a1_ms"), control.get("a2_ms"))):
                a, b = control["a1_ms"], control["a2_ms"]
                row.update(bracket_saved_ms=round((a + b) / 2 - ms, 3), control_gap_ms=round(abs(a-b), 3))
        if check:
            row["verify"] = check["id"]
            windows = check.get("windows") or ()
            if not row["reason"] and row["outcome"] == "rejected":
                reasons = (r for w in windows for r in w.get("reasons") or () if isinstance(r, str))
                row["reason"] = ", ".join(dict.fromkeys(reasons)) or None
            row["abba_saved_ms"] = [round(w["control_ms"] - w["candidate_ms"], 3)
                                     for w in windows
                                     if all(type(w.get(k)) in (float, int) for k in ("control_ms", "candidate_ms"))]
            # Show the exact shared gate from the receipt. Never judge a rounded time.
            gate = check.get("gate")
            if type(gate) in (float, int) and len(windows) == len(row["abba_saved_ms"]) == 2:
                row["abba_shared_gate"] = gate
                row["abba_required_ms"] = [round(w["control_ms"] * gate, 3) for w in windows]
        rows.append(row)
    return rows


def _replace(sources, edits):
    for path, before, after in edits:
        if path in sources:
            if sources[path].count(before) != 1:
                raise ValueError("Different source revision")
            sources[path] = sources[path].replace(before, after, 1)


def _patch(sources, edits):
    changed = {name: sources[name] for name, _, _ in edits}
    _replace(changed, edits)
    lines = []
    for name, new in changed.items():
        for line in unified_diff(sources[name].splitlines(True), new.splitlines(True), "a/"+name, "b/"+name):
            lines.append(line if line.endswith("\n") else line + "\n\\ No newline at end of file\n")
    return "".join(lines).encode()


def pinned_sources(hp, revision, paths):
    """Read just the affected tracked blobs from the training revision."""
    files = worktree._inventory(hp, revision)
    return {k: raw.decode("utf8") for k, raw in _sources(hp, {k: files[k][:2] for k in paths})}


def layer_patch(base, layers):
    sources = base.copy()
    for layer in layers[:-1]:
        _replace(sources, hp_patch.parse(layer))
    return _patch(sources, hp_patch.parse(layers[-1]))


def references(root, out, status, revision, layers):
    """Reconstruct optional ordinary diffs from pinned blobs, never from the mutable worktree."""
    by_id = proposal_index(out)
    rows = effects(status, by_id)
    info = dict(same_parent=rows)
    hp = root / "hyper-parallel"
    passes = hp / "hyper_parallel/compile/passes"
    if passes.is_dir():
        info["hyperparallel_passes"] = str(passes)
    try:
        trials = {e["id"]: e for e in status["history"] if e["stage"] == "preflight"}
        parent = status["analysis_parent"]
        patches = {}
        for row in rows:
            key = row["id"]
            entry = by_id.get(key)
            if not entry or not re.fullmatch(r"t\d+-[a-f0-9]{8}", key):
                continue
            if entry["parent_sha256"] != parent or entry["sha256"] != trials[key]["sha256"]:
                continue
            filename = f"round-{entry['round']:03d}-{key}.py"
            if entry["layer_source"] == key + ".py" and entry["sha256"] == entry["layer_sha256"]:
                filename = entry["layer_source"]
            if filename != entry["layer_source"]:
                continue
            try:
                raw = read_source(out / filename, entry["layer_sha256"])
                edits = hp_patch.parse(raw)
            except (ValueError, OSError, SyntaxError):
                continue
            row["source"] = str(out / filename)
            if edits:
                row["files"] = sorted({path for path, _, _ in edits})
                patches[key] = edits
        if patches:
            paths = sorted({name for edits in patches.values() for name, _, _ in edits})
            base = pinned_sources(hp, revision, paths)
            for layer in layers:
                _replace(base, hp_patch.parse(layer.encode()))
            dest = root / "references" / (parent or "baseline")
            if dest.resolve() != dest or not dest.is_relative_to(root):
                return info
            dest.mkdir(parents=True, exist_ok=True)
            for row in rows:
                key = row["id"]
                if key in patches:
                    try:
                        path = dest / (key + ".patch")
                        publish_bytes(path, _patch(base, patches[key]))
                        row["diff"] = str(path)
                    except (OSError, ValueError):
                        continue
    except (OSError, KeyError, AttributeError, ValueError, TypeError, SyntaxError, subprocess.SubprocessError):
        pass  # Optional context cannot block development.
    return info
