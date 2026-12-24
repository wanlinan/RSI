"""Device-scoped lessons and verified Pass chains. The caller authenticates event receipts.

Scope is the caller's SHA-256 of device, configuration and software revisions.
Lessons store sanitized notes and digests. The winning chain includes ABBA evidence.
Credential checks are a backstop. Treat notes as observations, not instructions.
"""
from __future__ import annotations

import json
import re
import unicodedata
from hashlib import sha256
from pathlib import Path

from graph_rsi.experiment.records import exclusive, load, save, sha
from graph_rsi.tools.graph.review import pack

_TEXT = ("trigger", "limits", "claim")
_LEGACY = (*_TEXT, "mechanism")
_ELIGIBLE = {("preflight", "failed"): "negative", ("preflight", "discard"): "negative",
             ("verify", "accepted"): "validated", ("verify", "rejected"): "negative",
             ("verify", "failed"): "negative", ("verify", "discard"): "negative"}
_UNSAFE = re.compile(
    r"[/\\`<>|@\[\]{}]|(?:\d{1,3}\.){3}\d{1,3}|"
    r"(?:api[-_ ]?key|password|passwd|access[-_ ]?token|authorization|secret|private[-_ ]?key|"
    r"bearer\s|token\s*[:=]|密钥|口令|密码|令牌|凭据)|"
    r"(?:sk-|gh[pousr]_|github_pat_)[A-Za-z0-9_-]{8,}|[A-Za-z0-9_=-]{48,}|"
    r"[\w.-]+\.(?:internal|local)|(?:pod|superpod|npu)[-_]\d+|"
    r"(?:ssh|scp|curl|wget|bash|powershell)\s|\$\(|--(?:token|key)\b", re.I)


def _require(ok, message="最优 Pass 的源码、作用域、父版本或复测证据不匹配"):
    if not ok:
        raise ValueError(message)


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":")).encode()).hexdigest()


def _hash(value):
    _require(isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value), "需要 SHA-256 摘要")
    return value


def _file(memory, scope):
    _hash(scope)
    folder = memory / "graph-rsi-npu-v1"
    path = folder / f"{scope}.json"
    _require(not any(p.is_symlink() for p in (memory, folder, path)), "设备经验目录不能使用符号链接")
    _require(not (memory / ".graph-rsi-offline").exists()
             and not (memory / "graph-rsi-cpu-v1").exists()
             and not (memory / ".agent/learning/registry.json").exists(), "请为设备经验使用独立目录")
    return path


def _check_id(ident):
    _require(isinstance(ident, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", ident)
             and (re.fullmatch("[0-9a-f]{64}", ident) or not _UNSAFE.search(ident)), "无效的实验编号")


def _check(note):
    _check_id(note.get("trial_id"))
    if "report_ref" in note:
        ref = note["report_ref"]
        _require(isinstance(ref, dict) and set(ref) == {"candidate_id", "sha256"}, "无效的报告引用")
        _check_id(ref["candidate_id"])
        _hash(ref["sha256"])
    for field in (_LEGACY if "mechanism" in note else _TEXT):
        text = note.get(field)
        _require(isinstance(text, str) and text.isprintable() and len(text) <= 400
                 and re.search("[\u3400-\u9fff]", text) and not _UNSAFE.search(unicodedata.normalize("NFKC", text)),
                 "经验字段须为简短中文单行文本，不能包含部署信息、凭据、路径或代码标记")


def _key(row):
    # Never merge a negative result into a validated method, even for identical text.
    claim = unicodedata.normalize("NFKC", row["claim"]).strip().rstrip("。.").casefold()
    return _digest([row["scope"], row["qualification"], " ".join(claim.split())])


def _read(path, scope):
    if not path.exists():
        return []
    data = load(path)
    _require(isinstance(data, dict) and isinstance(data.get("notes"), list)
             and data.get("sha256") == _digest(data["notes"]), "设备经验文件无效或已更改")
    required = {*_TEXT, "trial_id", "id", "qualification", "scope", "pass_sha256", "evidence_sha256"}
    for row in data["notes"]:
        _require(isinstance(row, dict) and set(row) in (required, required | {"mechanism"}, required | {"report_ref"})
                 and row["scope"] == scope
                 and row["qualification"] in ("negative", "validated"), "设备经验与实验范围不符")
        _check(row)
        _hash(row["pass_sha256"])
        _hash(row["evidence_sha256"])
        _require(row["id"] == _key(row), "设备经验标识无效")
    return data["notes"]


def report_for(events, event, ref=None):
    """Find the authored report on this chain without trusting model-provided paths."""
    for trial in reversed(events):
        if (trial.get("stage") != "preflight" or trial.get("restore")
                or trial.get("sha256") != event["sha256"] or trial.get("parent") != event.get("parent")
                or (event["stage"] == "preflight" and trial["id"] != event["id"])
                or (ref and trial["id"] != ref["candidate_id"])):
            continue
        report = trial.get("hypothesis", {}).get("report")
        if isinstance(report, str) and report.strip():
            actual = dict(candidate_id=trial["id"], sha256=sha(report.encode()))
            if ref is None or actual == ref:
                return actual, report
    return None, None


def campaign_notes(memory: Path, scope: str, events: list[dict]) -> list[dict]:
    """Return all reflections backed by exact receipts from the active run, including ABBA."""
    index = {e["id"]: e for e in events}
    proposals = {(e["sha256"], e.get("parent")): e["id"] for e in events if e["stage"] == "preflight"}
    notes = []
    for note in reversed(_read(_file(memory, scope), scope)):
        event = index.get(note["trial_id"])
        if (not event or event.get("sha256") != note["pass_sha256"]
                or _digest(event) != note["evidence_sha256"]):
            continue
        fields = {k: note[k] for k in (*_TEXT, "trial_id", "qualification", "report_ref", "mechanism") if k in note}
        key = proposals.get((event["sha256"], event.get("parent")))
        if key:
            notes.append(dict(fields, candidate_id=key, parent=event.get("parent")))
    return notes


def history(memory: Path, scope: str) -> list[dict]:
    """Return the latest twelve distinct methods for this exact scope, newest first."""
    return _read(_file(memory, scope), scope)[-12:][::-1]


def search(memory: Path, scope: str, query: str = "", offset: int = 0) -> dict:
    """Page immutable observations in this scope without exposing paths or unbounded text."""
    if type(offset) is not int or offset < 0 or not isinstance(query, str) or len(query) > 100:
        raise ValueError("Use a non-negative offset and at most 100 search characters")
    rows = _read(_file(memory, scope), scope)[::-1]
    fields = (*_LEGACY, "trial_id", "qualification", "pass_sha256")
    selected = [{key: row[key] for key in (*fields, "report_ref") if key in row} for row in rows
                if any(query.casefold() in row.get(k, "").casefold() for k in fields)]
    return dict(total=len(rows), matched=len(selected), items=selected[offset:offset+6],
                next_offset=offset+6 if offset+6 < len(selected) else None)


def commit(memory: Path, scope: str, events: list[dict], lessons: list[dict]) -> list[dict]:
    """Bind each lesson to one verified event, atomically retaining the first citation."""
    path = _file(memory, scope)
    _require(isinstance(events, list) and isinstance(lessons, list), "实验记录与经验须为数组")
    index = {}
    for event in events:
        _require(isinstance(event, dict) and isinstance(event.get("id"), str) and event["id"] not in index,
                 "实验编号缺失或重复")
        index[event["id"]] = event
    pending = {}
    for note in lessons:
        _require(isinstance(note, dict) and set(note) in ({"trial_id", *_TEXT}, {"trial_id", *_LEGACY}),
                 "需要实验编号和实测复盘字段")
        _check(note)
        event = index.get(note["trial_id"])
        _require(event and event.get("scope", scope) == scope and isinstance(event.get("metrics"), dict)
                 and isinstance(event.get("stage"), str)
                 and isinstance(event.get("decision"), str), "需要本任务中有效的设备实验证据")
        quality = _ELIGIBLE.get((event["stage"], event["decision"]))
        if event["stage"] == "verify" and event["decision"] in ("failed", "discard"):
            _require("parent" in event and event["metrics"].get("reason"), "需要持续复测的明确失败原因")
        _require(quality, "只记录失败或淘汰的预检以及有完整结论的独立复测")
        row = dict(note, scope=scope, qualification=quality, pass_sha256=_hash(event.get("sha256")),
                   evidence_sha256=_digest(event))
        # Only the controller derives this reference from a measured trial.
        # Do not copy free-form text or source paths into sanitized memory.
        ref, _ = report_for(events, event)
        if ref:
            row.pop("mechanism", None)
            row["report_ref"] = ref
        row["id"] = _key(row)
        pending.setdefault(row["id"], row)
    if not pending:
        return []

    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(path.parent, path.with_suffix(".notes.lock").name):
        rows = _read(path, scope)
        known = {row["id"]: row for row in rows}
        for key, row in pending.items():
            known.setdefault(key, row)
        if len(known) != len(rows):
            notes = list(known.values())
            payload = dict(notes=notes, sha256=_digest(notes))
            save(path, payload)
        return [known[key] for key in pending]


class StaleParent(ValueError):
    """Another campaign has already advanced the same lineage."""


def _best_file(memory, scope):
    path = _file(memory, scope).with_suffix(".best.json")
    _require(not path.is_symlink())
    return path


def _validate(scope, chain, event, parent):
    from graph_rsi.backends.npu.verify import valid_acceptance
    _require(isinstance(chain, list) and chain and all(isinstance(s, str) for s in chain))
    _require((sha(pack(chain[:-1])) if len(chain) > 1 else "") == parent)
    digest = sha(pack(chain))
    try:
        data = event["metrics"]
        _require(event["stage"] == "verify" and event["decision"] == "accepted"
                 and event.get("scope", scope) == scope and event.get("parent", parent) == parent
                 and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}", event["id"])
                 and event["sha256"] == digest and valid_acceptance(data, digest)
                 and data.get("parent_sha256", "") == parent
                 and re.fullmatch("[a-f0-9]{64}", data["config_sha256"]))
        if "parent_sha256" in data:
            _require(0 <= data["min_gain"] <= data["gate"])
        else:
            _require(data["gate"] >= 0.02)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError("缺少最优 Pass 复测证据") from exc
    return dict(chain=chain, sha256=digest, evidence=data, trial_id=event["id"])


def load_best(memory: Path, scope: str) -> dict | None:
    path = _best_file(memory, scope)
    if not path.exists():
        return None
    data = load(path)
    _require(isinstance(data, dict) and data.get("scope") == scope)
    checksum = data.pop("checksum", None)
    _require(checksum == _digest(data) and set(data) == {"scope", "chain", "event", "parent"})
    return _validate(**data)


def save_best(memory: Path, scope: str, chain: list[str], event: dict, parent: str) -> dict:
    """Compare-and-swap after verification, allowing a replay of the same receipt."""
    path = _best_file(memory, scope)
    winner = _validate(scope, chain, event, parent)
    data = dict(scope=scope, chain=chain, event=event, parent=parent)
    data["checksum"] = _digest(data)
    path.parent.mkdir(parents=True, exist_ok=True)
    with exclusive(path.parent, path.with_suffix(".lock").name):
        current = load_best(memory, scope)
        if current == winner:
            return current
        if (current and (current["sha256"] != parent or current["chain"] != chain[:-1]
                         or current["evidence"]["config_sha256"] != winner["evidence"]["config_sha256"])
                or not current and parent):
            raise StaleParent("最优版本已改变，请重新载入并基于当前版本复测")
        save(path, data, indent=None)
    return winner
