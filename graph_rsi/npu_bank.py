"""Local verified Pass chains, isolated by device scope.

Only trusted runs may supply receipts. Digests detect changes to the local
archive. They do not authenticate an untrusted publisher or sandbox a Pass.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from . import npu_memory
from .infra import source
from .loop import load
from .npu_chain import pack


class StaleParent(ValueError):
    """Another campaign has already advanced the same lineage."""


def _require(ok):
    if not ok:
        raise ValueError("最优 Pass 的源码、作用域、父版本或复测证据不匹配")


def _file(memory, scope):
    path = npu_memory._file(memory, scope).with_suffix(".best.json")
    _require(not path.is_symlink())
    return path


def _validate(scope, chain, event, parent):
    from examples.hyperinfrarsi.dsv41.verify import WINDOWS
    _require(isinstance(chain, list) and chain and all(isinstance(s, str) for s in chain))
    _require((source.sha(pack(chain[:-1])) if len(chain) > 1 else "") == parent)
    digest = source.sha(pack(chain))
    try:
        data = event["metrics"]
        windows = data["windows"]
        _require(event["stage"] == "verify" and event["decision"] == "accepted"
                 and event.get("scope", scope) == scope and event.get("parent", parent) == parent
                 and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", event["id"])
                 and data["status"] == "accepted" and data["pass_sha256"] == event["sha256"] == digest
                 and data.get("parent_sha256", "") == parent
                 and re.fullmatch("[a-f0-9]{64}", data["config_sha256"])
                 and len(windows) == len(WINDOWS) and data["gain"] == min(w["gain"] for w in windows)
                 and all(tuple(w["runs"]) == expected and w["accepted"] is True and not w["reasons"]
                         and w["total_gain"] > 0 and 0 <= data["gate"] < w["gain"] < 1
                         for w, expected in zip(windows, WINDOWS)))
        if "parent_sha256" in data:
            _require(0 <= data["min_gain"] <= data["gate"])
            for key in ("cumulative_gain", "cumulative_total_gain"):
                _require(0 < data[key] == min(w[key] for w in windows))
        else:
            _require(data["gate"] >= 0.02)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("缺少最优 Pass 复测证据") from exc
    return dict(chain=chain, sha256=digest, evidence=data, trial_id=event["id"])


def load_best(memory: Path, scope: str) -> dict | None:
    path = _file(memory, scope)
    if not path.exists():
        return None
    data = load(path)
    _require(isinstance(data, dict) and data.get("scope") == scope)
    checksum = data.pop("checksum", None)
    _require(checksum == npu_memory._digest(data) and set(data) == {"scope", "chain", "event", "parent"})
    return _validate(**data)


def save_best(memory: Path, scope: str, chain: list[str], event: dict, parent: str) -> dict:
    """Compare-and-swap after verification, allowing a replay of the same receipt."""
    from .npu_lead import _exclusive
    path = _file(memory, scope)
    winner = _validate(scope, chain, event, parent)
    data = dict(scope=scope, chain=chain, event=event, parent=parent)
    data["checksum"] = npu_memory._digest(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _exclusive(path.parent, path.with_suffix(".lock").name):
        current = load_best(memory, scope)
        if current == winner:
            return current
        if (current and (current["sha256"] != parent or current["chain"] != chain[:-1]
                         or current["evidence"]["config_sha256"] != winner["evidence"]["config_sha256"])
                or not current and parent):
            raise StaleParent("最优版本已改变，请重新载入并基于当前版本复测")
        tmp = NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf8")
        try:
            with tmp:
                json.dump(data, tmp, ensure_ascii=False, allow_nan=False)
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return winner


def import_best(memory: Path, scope: str, folder: Path) -> dict:
    """Bootstrap a fresh scope from a closed v1 run and a matching validated note."""
    from .npu_lead import _hash
    folder = Path(folder)

    def receipt(name):
        path = folder / name
        _require(path.is_file() and not path.is_symlink())
        return load(path)

    spec, state, summary = (receipt(name + ".json") for name in ("mission", "campaign", "summary"))
    try:
        events = state["events"]
        _require(spec["device"]["scope"] == scope and state["closed"] is True and state["pending"] is None
                 and summary["learning_complete"] is True and summary["next_action"] == "closed"
                 and summary["pending"] is None and summary["context_id"] == _hash([spec, events, True])
                 and len(summary["history"]) == len(events) and len({e["id"] for e in events}) == len(events))
        kept, accepted = {}, []
        for e, row in zip(events, summary["history"]):
            _require(re.fullmatch(r"t[0-9]+-[0-9a-f]{8}", e["id"])
                     and all(e[k] == row[k] for k in ("id", "stage", "decision", "sha256"))
                     and receipt(e["id"] + ".json") == e)
            if e["stage"] == "preflight" and e["decision"] == "keep":
                kept[e["sha256"]] = e["id"]
            if e["stage"] == "verify" and e["decision"] == "accepted":
                _require(e["sha256"] in kept and row["gain"] == e["metrics"]["gain"])
                accepted.append(e)
        _require(accepted)
        event = max(accepted, key=lambda e: e["metrics"]["gain"])
        digest = event["sha256"]
        _require(event["metrics"]["config_sha256"] == spec["device"]["identity"]["resources"][0]
                 and "parent_sha256" not in event["metrics"])
        notes = npu_memory._read(npu_memory._file(memory, scope), scope)
        _require(any(n["qualification"] == "validated" and n["pass_sha256"] == digest
                     and n["trial_id"] == event["id"] and n["evidence_sha256"] == npu_memory._digest(event)
                     and n in summary["lessons"] and n["id"] in state["learned"] for n in notes))
        raw = source.read(folder / (kept[digest] + ".py"), digest)
    except (KeyError, TypeError, AttributeError, IndexError) as exc:
        raise ValueError("历史设备任务或复测证据不完整") from exc
    return save_best(memory, scope, [raw.decode("utf8")], event, "")
