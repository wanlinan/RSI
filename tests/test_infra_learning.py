"""Exercise the upstream learning engine against a disposable mfu-riser ledger."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.backends.cpu.learning import MARKER, history, prepare, review


@skipUnless(os.environ.get("HP_ROOT"), "Set HP_ROOT to the pinned HyperParallel checkout")
class LearningTest(TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(os.environ["HP_ROOT"]) / ".agent/scripts/rsi_learning.py"
        spec = importlib.util.spec_from_file_location("hp_learning_tests", source)
        cls.hp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hp)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "memory"
        prepare(self.repo)
        self.start("run")

    def start(self, name):
        self.run = self.root / name
        config = dict(simulation=True, validator_files=[])
        self.hp.save(self.run / "config.json", config)
        self.state = dict(attempts=[], result_hashes={}, config_digest=self.hp.digest(config))
        self.trial("base", "baseline")

    def trial(self, key, decision, *, overflow=False, parity=True):
        hp = self.hp
        path = self.run / "trials" / key
        plan = dict(workspace=str(self.run / "candidate"), source_paths=["candidate.json"])
        binding = dict(source_digest="a" * 64, trial_token=key)
        hp.save(path / "context.json", dict(plan=plan, **binding))
        audit = dict(hits=[1], before="initial", after="rewritten")
        numerics = dict(passed=True, checked_seeds=[1337, 2026], loss_equal=True, grad_equal=parity,
                        input_grad_equal=parity,
                        update_equal=True)
        if decision != "baseline":
            hp.save(path / "audit.json", dict(**binding, simulation=True, audit=audit, numerics=numerics))
        if overflow:
            hp.save(path / "failure.json", dict(**binding, simulation=True, reason="memory_limit",
                    stage="validate", metrics={"violations": [dict(rank=1, metric="allocated")]}))
        hashes = {p.name: hp.file_hash(p) for p in path.iterdir()}
        result = dict(id=key, decision=decision, graph_evidence=hashes, simulation=True,
                      source_digest=binding["source_digest"])
        hp.save(path / "result.json", result)
        self.state["attempts"].append(key)
        self.state["result_hashes"][key] = hp.file_hash(path / "result.json")
        hp.save(self.run / "controller.json", self.state)

    @staticmethod
    def draft(**changes):
        note = dict(id="signed-boundaries", event_ids=["kept"], title="比较有符号零",
                    trigger="检查一元算子链", mechanism="零的符号可影响后续运算",
                    claim="单独比较有符号零与梯度。", applicability="一元算子", limits="本地用例",
                    keywords=["positive", "negative", "signed"])
        return {**note, **changes}

    def finish(self, lessons=None):
        report = review(self.hp, self.repo, self.run, lessons)
        self.assertEqual(report["state"], "COMPLETE", report.get("reason"))
        self.assertEqual(report["reviewed_experiments"], len(self.state["attempts"]))
        return report

    def test_native_coverage_reuse_and_replay(self):
        for index in range(2):
            if index:
                self.start("again")
            self.trial("crash", "crash", overflow=True)
            self.trial("kept", "keep")
            self.trial("confirmed", "confirmed")
            self.assertEqual(self.hp.synchronize(self.repo, self.run)["state"], "QUEUED")
            report = self.finish()
            self.assertEqual({x["decision"] for x in report["lessons"]}, {"reuse" if index else "new"})
            self.assertEqual(self.finish()["review_digest"], report["review_digest"])
            review_file = self.hp.read(self.run / "rsi/review.json")
            self.assertEqual([c["event_id"] for c in review_file["coverage"]], self.state["attempts"])
            self.assertEqual(review_file["coverage"][1]["lesson_ids"], ["graph-memory-veto"])
            self.assertEqual({x["id"]: x["qualification"] for x in history(self.repo)},
                             {"graph-fx-equivalence": "validated", "graph-memory-veto": "negative"})
            prepare(self.repo)
            skill = (self.repo / ".agent/skills/graph-rsi/SKILL.md").read_text(encoding="utf-8")
            self.assertEqual(skill.count("graph-memory-veto.md"), 1)

    def test_no_promotions_still_includes_failures(self):
        self.trial("broken", "crash")
        self.trial("too-small", "discard")
        self.trial("kept", "keep", parity=False)
        self.assertEqual(self.finish()["lessons"], [])
        self.assertEqual(history(self.repo), [])

    def test_limitations_do_not_block_a_method_or_publish_performance_claims(self):
        self.trial("kept", "keep")
        note = self.draft(limits="复测步时有波动，设备端收益需独立测量。")
        result = self.finish([note])
        self.assertEqual(result["lessons"][-1]["decision"], "new")
        review = self.hp.read(self.run / "rsi/review.json")
        self.assertEqual(review["drafts"][0]["limits"], note["limits"])
        self.assertNotIn("步时", review["lessons"][-1]["limits"])
        self.assertEqual(self.finish()["review_digest"], result["review_digest"])

    def test_agent_notes_are_evidence_bound(self):
        self.trial("kept", "keep")
        report = self.finish([self.draft()])
        self.assertEqual(self.finish()["review_digest"], report["review_digest"])
        note = report["lessons"][-1]
        self.assertEqual(note["decision"], "new")
        self.assertIn(dict(path="trials/kept/audit.json",
                           sha256=self.hp.file_hash(self.run / "trials/kept/audit.json")), note["evidence"])
        self.start("new")
        self.trial("kept", "keep")
        deferred = [
            self.draft(id="unchecked-data", event_ids=["base"]),
            self.draft(id="unsupported-claim", claim="NPU 提速"),
            self.draft(id="overlap", claim="存疑", keywords=["allocated", "reserved"]),
        ]
        self.trial("crash", "crash", overflow=True)
        self.finish()
        self.start("third")
        self.trial("kept", "keep")
        self.assertEqual([x["decision"] for x in self.finish(deferred)["lessons"][-3:]], ["defer"] * 3)

    def test_untrusted_reviews_and_commands_rejected(self):
        self.trial("kept", "keep")
        with self.assertRaises(ValueError):
            self.finish([self.draft(), self.draft(id="same-claim")])
        for item in [dict(changes=[]), dict(validation=[dict(argv=["python", "-V"])]),
                     dict(event_ids=["fake"]), dict(event_ids=[]), dict(id="graph-memory-veto"),
                     dict(title="link](file://untrusted)"), dict(claim="multi\nline")]:
            with self.subTest(item=item), self.assertRaises(ValueError):
                self.finish([self.draft(**item)])
        file = self.run / "rsi/review.json"
        self.hp.save(file, {"lessons": [{"validation": [{"argv": ["python", "-V"]}]}]})
        with patch.object(self.hp, "synchronize", side_effect=AssertionError), self.assertRaises(ValueError):
            self.finish()

    def test_evidence_checked_even_on_rereview(self):
        self.trial("kept", "keep")
        self.finish()
        self.hp.save(self.run / "trials/kept/audit.json", {})
        with self.assertRaises(ValueError):
            self.finish()

    def test_foreign_workspace_rejected(self):
        with self.assertRaises(ValueError):
            prepare(self.root)
        (self.repo / MARKER).unlink()
        with self.assertRaises(ValueError):
            prepare(self.repo)
