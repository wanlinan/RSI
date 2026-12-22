"""No model, SSH or generated code execution is required to test the local bank."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu.verify import WINDOWS
from graph_rsi.memory import best as npu_bank, experience as npu_memory
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.session import _hash, _short


SCOPE = "1" * 64
OTHER = "2" * 64
CONFIG = "3" * 64
BASE = "def rewrite(gm):\r\n    gm.graph.lint()\r\n"
DELTA = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
BASE_SHA = sha(BASE.encode())


def verified(digest=BASE_SHA, parent=""):
    windows = [dict(runs=list(names), gain=.04, total_gain=.02, throughput_gain=.041,
                    accepted=True, reasons=[]) for names in WINDOWS]
    metrics = dict(windows=windows, gate=.02, gain=.04, pass_sha256=digest,
                   status="accepted", config_sha256=CONFIG)
    if parent:
        cumulative = dict(cumulative_gain=.07, cumulative_total_gain=.03)
        metrics.update(parent_sha256=parent, gate=.005, min_gain=.005, **cumulative)
        for window in windows:
            window.update(cumulative)
    return dict(id="t04-a7b64e50", stage="verify", sha256=digest, decision="accepted", metrics=metrics)


class BankTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.memory = Path(tmp.name) / "memory"
        self.archive = Path(tmp.name) / "run"

    def legacy(self):
        self.archive.mkdir()
        spec = dict(device=dict(scope=SCOPE, identity=dict(resources=[CONFIG])))
        event = verified()
        pre = dict(id="t03-1005abcd", stage="preflight", decision="keep", sha256=BASE_SHA, metrics={})
        events = [pre, event]
        draft = dict(trial_id=event["id"], trigger="汇总查表耗时", mechanism="分散热点",
                     claim="本次复测有效", limits="只验证了四层")
        notes = npu_memory.commit(self.memory, SCOPE, events, [draft])
        summary = dict(context_id=_hash([spec, events, True]), next_action="closed", pending=None,
                       learning_complete=True, history=[_short(e) for e in events], lessons=notes)
        state = dict(events=events, closed=True, pending=None, learned=[notes[0]["id"]])
        for key, data in (("mission", spec), ("campaign", state), ("summary", summary)):
            save(self.archive / (key + ".json"), data)
        for e in events:
            save(self.archive / (e["id"] + ".json"), e)
        self.source = self.archive / (pre["id"] + ".py")
        self.source.write_bytes(BASE.encode())

    def test_import_and_exact_byte_replay(self):
        self.legacy()
        self.assertIsNone(npu_bank.load_best(self.memory, SCOPE))
        best = npu_bank.import_best(self.memory, SCOPE, self.archive)
        self.assertEqual(best["chain"], [BASE])
        self.assertEqual(best["sha256"], BASE_SHA)
        self.assertEqual(best["trial_id"], verified()["id"])
        self.assertEqual(npu_bank.import_best(self.memory, SCOPE, self.archive), best)
        self.assertEqual(npu_bank.load_best(self.memory, SCOPE), best)
        self.assertIsNone(npu_bank.load_best(self.memory, OTHER))

    def test_new_candidate_must_extend_current_winner(self):
        from graph_rsi.tools.graph.chain import pack
        chain = [BASE, DELTA]
        digest = sha(pack(chain))
        event = verified(digest, BASE_SHA)
        with self.assertRaises(ValueError):
            npu_bank.save_best(self.memory, SCOPE, chain, event, BASE_SHA)
        first = npu_bank.save_best(self.memory, SCOPE, [BASE], verified(), "")
        with self.assertRaises(ValueError):
            npu_bank.save_best(self.memory, SCOPE, chain, verified(digest), BASE_SHA)
        bad = verified(digest, BASE_SHA)
        bad["metrics"]["windows"][0]["cumulative_gain"] = -.01
        with self.assertRaises(ValueError):
            npu_bank.save_best(self.memory, SCOPE, chain, bad, BASE_SHA)
        with self.assertRaises(ValueError):
            npu_bank.save_best(self.memory, SCOPE, chain, event, "")
        with patch("graph_rsi.experiment.records.os.replace", side_effect=OSError), self.assertRaises(OSError):
            npu_bank.save_best(self.memory, SCOPE, chain, event, BASE_SHA)
        self.assertEqual(npu_bank.load_best(self.memory, SCOPE), first)
        second = npu_bank.save_best(self.memory, SCOPE, chain, event, BASE_SHA)
        self.assertEqual(second["sha256"], digest)
        self.assertEqual(npu_bank.save_best(self.memory, SCOPE, chain, event, BASE_SHA), second)
        with self.assertRaises(ValueError):
            npu_bank.save_best(self.memory, SCOPE, [BASE], verified(), "")
        self.assertEqual(npu_bank.load_best(self.memory, SCOPE), second)

    def test_bad_receipts_and_unreviewed_source(self):
        invalid = verified()
        invalid["metrics"]["windows"][1]["accepted"] = False
        for e in (dict(verified(), stage="preflight"), dict(verified(), decision="rejected"),
                  verified("0" * 64), dict(verified(), scope=OTHER), invalid):
            with self.assertRaises(ValueError):
                npu_bank.save_best(self.memory, SCOPE, [BASE], e, "")
        unsafe = "import os\n" + BASE
        with self.assertRaises(ValueError):
            npu_bank.save_best(self.memory, SCOPE, [unsafe], verified(sha(unsafe.encode())), "")
        self.assertIsNone(npu_bank.load_best(self.memory, SCOPE))

    def test_archive_tampering_and_missing_note(self):
        self.legacy()
        for memory, scope in ((self.memory, OTHER), (self.archive / "empty", SCOPE)):
            with self.assertRaises(ValueError):
                npu_bank.import_best(memory, scope, self.archive)
        for name, patch_data in (("campaign", {"closed": False}), ("summary", {"context_id": OTHER}),
                                 ("summary", {"lessons": []}), (verified()["id"], {"decision": "rejected"})):
            path = self.archive / (name + ".json")
            data = load(path)
            save(path, data | patch_data)
            with self.assertRaises(ValueError):
                npu_bank.import_best(self.memory, SCOPE, self.archive)
            save(path, data)
        self.source.write_bytes(DELTA.encode())
        with self.assertRaises(ValueError):
            npu_bank.import_best(self.memory, SCOPE, self.archive)
        self.assertIsNone(npu_bank.load_best(self.memory, SCOPE))

    def test_bank_tampering_is_detected(self):
        npu_bank.save_best(self.memory, SCOPE, [BASE], verified(), "")
        path, = self.memory.rglob("*.best.json")
        save(path, load(path) | {"chain": [DELTA]})
        with self.assertRaises(ValueError):
            npu_bank.load_best(self.memory, SCOPE)
