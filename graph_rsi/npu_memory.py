"""Local, device-only Agent reflections. The caller authenticates event receipts.

Scope is the caller's SHA-256 of device, configuration and software revisions.
Only persist short, sanitized notes and digests, not the original metrics or logs.
Credential checks are a backstop. Treat notes as observations, not instructions.
"""
from __future__ import annotations

from hashlib import sha256
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
import unicodedata


_TEXT = ("trigger", "mechanism", "limits", "claim")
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


def _require(ok, message):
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


def _check(note):
    ident = note.get("trial_id")
    _require(isinstance(ident, str) and re.fullmatch("[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", ident)
             and (re.fullmatch("[0-9a-f]{64}", ident) or not _UNSAFE.search(ident)), "无效的实验编号")
    for field in _TEXT:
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
    data = json.loads(path.read_text(encoding="utf-8"))
    _require(isinstance(data, dict) and isinstance(data.get("notes"), list)
             and data.get("sha256") == _digest(data["notes"]), "设备经验文件无效或已更改")
    for row in data["notes"]:
        _require(isinstance(row, dict) and set(row) == {*_TEXT, "trial_id", "id", "qualification",
                 "scope", "pass_sha256", "evidence_sha256"} and row["scope"] == scope
                 and row["qualification"] in ("negative", "validated"), "设备经验与实验范围不符")
        _check(row)
        _hash(row["pass_sha256"])
        _hash(row["evidence_sha256"])
        _require(row["id"] == _key(row), "设备经验标识无效")
    return data["notes"]


def history(memory: Path, scope: str) -> list[dict]:
    """Return the latest twelve distinct methods for this exact scope, newest first."""
    return _read(_file(memory, scope), scope)[-12:][::-1]


def search(memory: Path, scope: str, query: str = "", offset: int = 0) -> dict:
    """Page immutable observations in this scope without exposing paths or unbounded text."""
    if type(offset) is not int or offset < 0 or not isinstance(query, str) or len(query) > 100:
        raise ValueError("Use a non-negative offset and at most 100 search characters")
    rows = _read(_file(memory, scope), scope)[::-1]
    fields = (*_TEXT, "trial_id", "qualification", "pass_sha256")
    selected = [{key: row[key] for key in fields} for row in rows
                if any(query.casefold() in row[k].casefold() for k in fields)]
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
        _require(isinstance(note, dict) and set(note) == {"trial_id", *_TEXT}, "只接收实验编号和四个复盘字段")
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
        row["id"] = _key(row)
        pending.setdefault(row["id"], row)
    if not pending:
        return []

    path.parent.mkdir(parents=True, exist_ok=True)
    from .npu_lead import _exclusive
    with _exclusive(path.parent, path.with_suffix(".notes.lock").name):
        rows = _read(path, scope)
        known = {row["id"]: row for row in rows}
        for key, row in pending.items():
            known.setdefault(key, row)
        if len(known) != len(rows):
            notes = list(known.values())
            payload = dict(notes=notes, sha256=_digest(notes))
            with NamedTemporaryFile(dir=path.parent, delete=False, mode="w", encoding="utf-8") as tmp:
                json.dump(payload, tmp, ensure_ascii=False, indent=2, allow_nan=False)
            try:
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)
        return [known[key] for key in pending]
