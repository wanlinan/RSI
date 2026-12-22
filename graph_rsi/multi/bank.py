"""Verified CPU Pass chains and bounded reflection recall for trusted local runs.

Checksums guard against changed files, not a malicious writer. History is data.
Only controller receipts can publish code. The caller must review and remeasure
each restored layer under a fresh context before using it.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import platform
import re
from importlib import metadata
from tempfile import NamedTemporaryFile

from ..infra import adapter, planner, source, upstream
from ..loop import load
from ..npu_lead import _exclusive
from ..npu_memory import _UNSAFE, _digest, _hash


def _require(ok):
    if not ok:
        raise ValueError("CPU 经验库、负载、复测证据或 Pass 链不一致")


def _version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def _scope(workload):
    # Keep machine names and paths local. A new speed target does not change the work.
    return _digest(dict(version=1, revision=upstream.REVISION, threads=1,
                        trainer=adapter.workload(trainer=True, workload_sha256=workload),
                        limits=adapter.LIMITS, python=platform.python_version(), system=platform.system(),
                        machine=platform.machine(), cpu=platform.processor(), host=platform.node(),
                        packages={k: _version(k) for k in ("torch", "torchdata", "transformers")}))


def _text(value):
    if not isinstance(value, str) or not value.isprintable():
        return None
    # Keep quoted operator names, but never forward arbitrary code or paths.
    value = re.sub(r"`([\w.:]{1,46})`", r"\1", value)
    # A mismatch index is a numeric observation, not executable code.
    value = re.sub(r"\[(\d{1,10}(?:, *\d{1,10}){0,31})\]", r"(\1)", value)
    if _UNSAFE.search(value):
        return None
    return value[:360]


def _number(x):
    return type(x) in (float, int) and math.isfinite(x)


def _note(record, folder):
    obs = record["observed"]
    digest = _hash(obs["pass_sha256"])
    reflection = record.get("reflection") or {}
    note = dict(trial=_text(obs.get("id")), decision=_text(obs["decision"]), failure=_text(obs.get("failure")),
                pass_sha256=digest, next_focus=_text(reflection.get("next_focus")),
                lesson=_text(reflection.get("lesson")))
    if "layer" in obs:
        note.update(restored_layer=obs["layer"], name=_text(obs.get("pass_name")), parent=_text(obs.get("parent")))
    if folder is not None:
        binding = load(Path(folder) / "binding.json")
        _require(binding["sha256"] == digest)
        source.read(Path(folder) / "draft.py", digest)
        note.update({k: _text(binding[k]) for k in ("name", "hotspot", "node")})
        note["parent"] = _text(binding["parent"])
        proposal = Path(folder) / "proposal.json"
        if proposal.is_file() and not proposal.is_symlink():
            note["mechanism"] = _text(load(proposal).get("mechanism"))
    # Never send logs, exception detail or candidate source to another task.
    pair = obs.get("paired_cpu") or {}
    for key in ("original_us", "edited_us", "speedup"):
        if _number(pair.get(key)):
            note[key] = round(pair[key], 5)
    diff = obs.get("mismatch") or {}
    if diff:
        note["mismatch"] = {k: diff[k] if _number(diff[k]) else _text(diff[k]) for k in
                            ("stage", "field", "reason", "step", "seed", "mismatch_count", "max_absolute_error")
                            if k in diff}
        first = diff.get("first_index")
        if isinstance(first, list) and len(first) <= 32 and all(type(i) is int and i >= 0 for i in first):
            note["mismatch"]["first_index"] = first
    growth = (obs.get("memory") or {}).get("cpu_allocation_growth")
    if _number(growth):
        note["allocation_growth"] = round(growth, 6)
    checks = obs.get("confirmations", [])
    note["confirmations"] = [_text(r["decision"]) for r in checks]
    note["confirmation_speedups"] = [round(r["paired_cpu"]["speedup"], 5) for r in checks
                                     if _number((r.get("paired_cpu") or {}).get("speedup"))]
    note["target_confirmed"] = obs.get("target_confirmed") is True
    return note


def _measurement(row, ids):
    # Validate the replayed chain, not just the last Pass of a composition.
    parity, pair = row["parity"], row["paired_cpu"]
    _require(not row["failure"] and parity["checked_seeds"] == [1337, 2026]
             and all(parity[k] is True for k in ("passed", "loss_equal", "grad_equal",
                                                 "input_grad_equal", "update_equal"))
             and row["trainer"]["entry"] == "TextTrainer.train_step"
             and [e["sha256"] for e in row["edits"]] == ids
             and row["pass_sha256"] == ids[-1] and len(row["hits"]) == len(ids)
             and all(type(n) is int and n > 0 for n in row["hits"]))
    extra = pair["edited_bytes"] - pair["original_bytes"]
    _require(not row["memory"]["violations"]
             and extra <= adapter.LIMITS["memory_mib"] * 2**20
             and extra / pair["original_bytes"] <= adapter.LIMITS["memory_slack"])
    return pair["speedup"]


def _winner(ctl, run, cfg, state, workload):
    """Recheck upstream result hashes, graph evidence, source lineage and confirmation."""
    _require(cfg["workload_sha256"] == workload and cfg["revision"] == upstream.REVISION
             and cfg["workload"] == adapter.workload(trainer=True, workload_sha256=workload)
             and cfg["trainer"] is True and not state["pending"])
    rows, _ = planner._receipts(ctl, run, state, workload)
    _require(len(rows) >= 3)
    baseline, confirm = rows[0], rows[-1]
    _require(baseline["decision"] == "baseline" and (baseline.get("calibration") or {}).get("accepted") is True
             and confirm["kind"] == "confirm" and confirm["decision"] == "confirmed"
             and confirm["parent"] == state["best"])
    best = ctl.best_result(run, state)
    rules = best["plan"]["candidate"]["rules"]
    _, sources = source.prior_files(run, best, workload)
    layers, ids = [], []
    previous, screen = baseline["id"], 1.0
    for row in rows:
        if row["decision"] != "keep":
            continue
        _require(row["kind"] == "candidate" and row["parent"] == previous and len(ids) < len(rules))
        previous = row["id"]
        plan = load(run / "trials" / previous / "result.json")["plan"]
        item = rules[len(ids)]
        ids.append(_hash(item["sha256"]))
        _require(plan["candidate"]["rules"] == rules[:len(ids)])
        proposal = {k: item[k] for k in source.CODE_FIELDS}
        proposal.update({k: plan[k] for k in planner.FIELDS})
        layers.append(dict(sha256=ids[-1], proposal=proposal, source=sources[len(ids)-1].decode("utf8")))
        ratio = _measurement(row, ids)
        _require(ratio / screen > 1 + cfg["noise_fraction"])
        screen = ratio
    _require(layers and previous == state["best"] and len(layers) == len(rules))
    result = load(run / "trials" / confirm["id"] / "result.json")
    _require(result["target_met"] is True and result["source_digest"] == best["source_digest"]
             and result["plan"]["candidate"] == best["plan"]["candidate"])
    verified = _measurement(confirm, ids)
    _require(abs(verified / screen - 1) <= cfg["noise_fraction"]
             and min(verified, screen) >= cfg["target_speedup"] > 1)
    return dict(layers=layers, speedup=min(verified, screen), screen=screen, confirmed=verified,
                trial=previous, confirmation=confirm["id"], evidence=state["result_hashes"][confirm["id"]])


class Bank:
    def __init__(self, memory: Path | None, workload_sha256: str):
        self.workload = _hash(workload_sha256)
        self.scope = _scope(self.workload)
        self.path = None
        if memory is not None:
            root = Path(memory)
            _require(not (root / "graph-rsi-npu-v1").exists())
            folder = root / "graph-rsi-cpu-v1"
            path = folder / (self.scope + ".json")
            _require(not any(p.is_symlink() for p in (root, folder, path, path.with_suffix(".lock"))))
            folder.mkdir(parents=True, exist_ok=True)
            self.path = path

    def _read(self):
        if self.path is None:
            return dict(scope=self.scope, notes=[], best=None)
        _require(not self.path.is_symlink())
        if not self.path.exists():
            return dict(scope=self.scope, notes=[], best=None)
        data = load(self.path)
        _require(isinstance(data, dict) and data.pop("checksum", None) == _digest(data)
                 and data["scope"] == self.scope and set(data) == {"scope", "notes", "best"})
        return data

    def _write(self, data):
        tmp = NamedTemporaryFile(dir=self.path.parent, delete=False, mode="w", encoding="utf8")
        try:
            with tmp:
                json.dump(dict(data, checksum=_digest(data)), tmp, ensure_ascii=False, allow_nan=False, indent=2)
            os.replace(tmp.name, self.path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)

    def record(self, record, folder=None):
        if self.path is None:
            return None
        note = _note(record, folder)
        with _exclusive(self.path.parent, self.path.with_suffix(".lock").name):
            data = self._read()
            notes = data["notes"]
            if note in notes:
                return note
            for i, old in enumerate(notes):
                if "restored_layer" in note and "restored_layer" in old and all(
                        old.get(k) == note.get(k) for k in ("pass_sha256", "decision", "failure", "target_confirmed")):
                    notes.pop(i)
                    break
                if (note.get("lesson") and not old.get("lesson") and note.get("trial")
                        and old["trial"] == note["trial"] and old["pass_sha256"] == note["pass_sha256"]):
                    # Re-index the same receipt after a missing explanation was recovered.
                    notes[i] = note
                    self._write(data)
                    return note
            notes.append(note)
            self._write(data)
        return note

    def recall(self, limit=6):
        """Newest first, bounded. Do not treat an unconfirmed keep as a winner."""
        _require(type(limit) is int and 0 <= limit <= 32)
        return list(reversed(self._read()["notes"][-limit:])) if limit else []

    def layers(self):
        best = self._read()["best"]
        if best is None:
            return []
        result = []
        _require(best["layers"] and best["speedup"] == min(best["screen"], best["confirmed"]) > 1)
        _hash(best["evidence"])
        seen = set()
        for entry in best["layers"]:
            raw = entry["source"].encode("utf8")
            digest = source.sha(raw)
            _require(digest == entry["sha256"] and digest not in seen and 0 < len(raw) <= 24 * 1024
                     and set(entry["proposal"]) == {*source.CODE_FIELDS, *planner.FIELDS})
            seen.add(digest)
            result.append((entry["proposal"], raw))
        return result

    def promote(self, ctl, run):
        """A mere export, a lesson or an unconfirmed keep cannot publish a Pass."""
        if self.path is None:
            return False
        cfg, state = ctl.load_run(run)
        if state["target_confirmed"] is not True:
            return False
        best = _winner(ctl, run, cfg, state, self.workload)
        with _exclusive(self.path.parent, self.path.with_suffix(".lock").name):
            data = self._read()
            old = data["best"]
            if old:
                before, after = ([r["sha256"] for r in b["layers"]] for b in (old, best))
                if before == after or best["speedup"] <= old["speedup"]:
                    return False
            data["best"] = best
            self._write(data)
        return True
