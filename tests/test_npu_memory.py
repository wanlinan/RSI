"""The device memory is a local store and never loads or runs a Pass."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.memory.experience import commit, history


SCOPE = "a" * 64
OTHER = "b" * 64
FAILED = dict(id="round-01", stage="preflight", decision="failed", sha256="1" * 64,
              metrics={"raw_log": "/private/raw.log"})
DISCARD = dict(id="round-02", stage="preflight", decision="discard", sha256="2" * 64, metrics={})
ACCEPT = dict(id="round-03", stage="verify", decision="accepted", sha256="3" * 64, metrics={"gain": .05})


def note(event, **fields):
    return dict(trial_id=event["id"], trigger="两条分支都计算同一乘积", mechanism="中间结果可以共享",
                claim="核对相同输入和反向依赖", limits="包含原地写入时不得复用") | fields


class DeviceMemoryTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / "memory"

    def test_receipts_and_separation_of_qualifications(self):
        self.assertEqual(history(self.root, SCOPE), [])
        self.assertFalse(self.root.exists())
        events = [FAILED, DISCARD, ACCEPT]
        drafts = [note(FAILED), note(DISCARD, claim="先检查相邻节点"), note(ACCEPT)]
        rows = commit(self.root, SCOPE, events, drafts)
        self.assertEqual([n["qualification"] for n in rows], ["negative", "negative", "validated"])
        self.assertEqual([n["pass_sha256"] for n in rows], [e["sha256"] for e in events])
        self.assertEqual(len({n["id"] for n in rows}), 3)
        for row in rows:
            self.assertRegex(row["evidence_sha256"], "^[a-f0-9]{64}$")
            self.assertEqual(row["scope"], SCOPE)
        self.assertEqual(history(self.root, SCOPE), rows[::-1])
        self.assertEqual(history(self.root, OTHER), [])
        stored, = self.root.rglob("*.json")
        self.assertNotIn("private", stored.read_text(encoding="utf-8"))
        self.assertNotIn("raw_log", stored.read_text(encoding="utf-8"))

    def test_idempotent_retries_and_another_task_deduplicate_claims(self):
        first = commit(self.root, SCOPE, [FAILED], [note(FAILED), note(FAILED)])
        self.assertEqual(len(first), 1)
        with patch("graph_rsi.experiment.records.os.replace") as replace:
            self.assertEqual(commit(self.root, SCOPE, [FAILED], [note(FAILED)]), first)
            duplicate = note(DISCARD, claim=first[0]["claim"] + "。")
            self.assertEqual(commit(self.root, SCOPE, [DISCARD], [duplicate]), first)
            replace.assert_not_called()
        self.assertEqual(history(self.root, SCOPE), first)

    def test_latest_twelve_with_per_scope_separation(self):
        notes = [note(ACCEPT, claim=f"核对第 {i} 个分支") for i in range(14)]
        rows = commit(self.root, SCOPE, [ACCEPT], notes)
        self.assertEqual(history(self.root, SCOPE), rows[-12:][::-1])
        commit(self.root, SCOPE, [ACCEPT], notes[:1])
        self.assertEqual(history(self.root, SCOPE), rows[-12:][::-1])
        other = commit(self.root, OTHER, [ACCEPT], notes[:1])
        self.assertNotEqual(rows[0]["id"], other[0]["id"])
        self.assertEqual(history(self.root, OTHER), other)

    def test_unsupported_decisions_stale_and_duplicate_receipts_are_atomic(self):
        for event in (dict(ACCEPT, decision="blocked"), dict(ACCEPT, stage="preflight"),
                      dict(ACCEPT, decision="failed"), dict(ACCEPT, scope=OTHER),
                      dict(ACCEPT, sha256="forged"), dict(ACCEPT, metrics={"bad": float("nan")}),
                      dict(ACCEPT, metrics=None), dict(ACCEPT, id=FAILED["id"])):
            with self.subTest(event=event), self.assertRaises(ValueError):
                commit(self.root, SCOPE, [FAILED, event], [note(FAILED), note(event)])
        self.assertFalse(self.root.exists())

    def test_only_portable_text_may_enter_memory(self):
        for bad in (dict(trial_id="unknown"), dict(qualification="validated"), dict(command="run"),
                    dict(trigger="读取 /private/log"), dict(claim="写入 C:\\temp"), dict(claim="令牌 abcdefghijkl"),
                    dict(mechanism="调用 curl example.com"), dict(limits="检查 10.1.2.3"),
                    dict(claim="复用 sk-abcdefghijk"), dict(trigger="查看服务器@域名"), dict(claim="长" * 401),
                    dict(trigger=""), dict(limits="changed\n多行"), dict(mechanism="English only")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                commit(self.root, SCOPE, [FAILED], [note(FAILED, **bad)])
        self.assertFalse(self.root.exists())

    def test_cpu_memory_and_bad_scope_rejected(self):
        with self.assertRaises(ValueError):
            history(self.root, "../other")
        self.root.mkdir()
        (self.root / ".graph-rsi-offline").touch()
        with self.assertRaises(ValueError):
            commit(self.root, SCOPE, [FAILED], [note(FAILED)])
        with self.assertRaises(ValueError):
            history(self.root, SCOPE)

    def test_write_failure_preserves_previous_data_and_tampering_is_detected(self):
        rows = commit(self.root, SCOPE, [ACCEPT], [note(ACCEPT)])
        with patch("graph_rsi.experiment.records.os.replace", side_effect=OSError), self.assertRaises(OSError):
            commit(self.root, SCOPE, [FAILED], [note(FAILED)])
        self.assertEqual(history(self.root, SCOPE), rows)
        path, = self.root.rglob("*.json")
        data = json.loads(path.read_text(encoding="utf-8"))
        data["notes"][0]["claim"] = "被篡改"
        path.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            history(self.root, SCOPE)
