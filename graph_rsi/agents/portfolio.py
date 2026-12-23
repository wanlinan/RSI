"""Read-only reuse of exact same-parent trials. Nothing here selects or applies a change."""
from __future__ import annotations

from difflib import unified_diff
from pathlib import Path
import re
import subprocess

from graph_rsi.agents import worktree
from graph_rsi.experiment.records import load, read_source
from graph_rsi.experiment.rounds import publish_layer
from graph_rsi.tools.graph import hp_patch
from graph_rsi.tools.hp_reader import _sources


def effects(status):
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
        if e.get("decision") in ("keep", "discard") and e.get("reason") != "no_effect":
            ms, control = e.get("step_ms"), e.get("contemporary_parent") or {}
            if control.get("available") and all(type(t) in (int, float) for t in
                                                (ms, control.get("a1_ms"), control.get("a2_ms"))):
                a, b = control["a1_ms"], control["a2_ms"]
                row.update(bracket_saved_ms=round((a + b) / 2 - ms, 3), control_gap_ms=round(abs(a-b), 3))
        if check:
            row["verify"] = check["id"]
            row["abba_saved_ms"] = [round(w["control_ms"] - w["candidate_ms"], 3)
                                     for w in check.get("windows") or ()
                                     if all(type(w.get(k)) in (float, int) for k in ("control_ms", "candidate_ms"))]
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


def references(root, out, status, revision, layers):
    """Reconstruct optional ordinary diffs from pinned blobs, never from the mutable worktree."""
    rows = effects(status)
    info = dict(same_parent=rows)
    hp = root / "hyper-parallel"
    passes = hp / "hyper_parallel/compile/passes"
    if passes.is_dir():
        info["hyperparallel_passes"] = str(passes)
    examples = Path(__file__).resolve().parents[2] / "examples/dsv41"
    if examples.is_dir():
        info["rsi_examples"] = str(examples)
    try:
        by_id = {r["id"]: r for r in load(out / "rounds.json")["rounds"]}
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
            files = worktree._inventory(hp, revision)
            paths = sorted({name for edits in patches.values() for name, _, _ in edits})
            base = {k: raw.decode("utf8") for k, raw in _sources(hp, {k: files[k][:2] for k in paths})}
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
                        publish_layer(path, _patch(base, patches[key]))
                        row["diff"] = str(path)
                    except (OSError, ValueError):
                        continue
    except (OSError, KeyError, AttributeError, ValueError, TypeError, SyntaxError, subprocess.SubprocessError):
        pass  # Optional context cannot block development.
    return info
