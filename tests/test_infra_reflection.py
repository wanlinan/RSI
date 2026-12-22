"""Agent-authored reflections over HyperInfraRSI's sealed trial records."""
import importlib.util
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from graph_rsi.backends.cpu.learning import history, prepare, review


@skipUnless(os.environ.get("HP_ROOT"), "Set HP_ROOT to the pinned HyperParallel checkout")
class ReflectionTest(TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(os.environ["HP_ROOT"]) / ".agent/scripts/rsi_learning.py"
        spec = importlib.util.spec_from_file_location("hp_reflection_tests", path)
        cls.hp = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hp)

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.repo = self.root / "knowledge"
        prepare(self.repo)
        self.run = self.root / "run"
        config = dict(simulation=True, validator_files=[])
        self.hp.save(self.run / "config.json", config)
        self.state = dict(attempts=[], result_hashes={}, config_digest=self.hp.digest(config))

    def trial(self, key, decision, reason=None, *, stale=False):
        hp = self.hp
        path = self.run / "trials" / key
        rule = dict(name="reuse_" + key, sha256=hp.digest(key))
        plan = dict(kind="candidate", candidate=dict(scope="python", rules=[rule]), mechanism="核对分支",
                    workspace=str(self.run / "candidate"), source_paths=["candidate.json"])
        binding = dict(source_digest=hp.digest(plan), trial_token=key, simulation=True)
        hp.save(path / "context.json", dict(plan=plan, **binding))
        if reason:
            hp.save(path / "failure.json", dict(reason=reason, stage="precheck", **binding))
        else:
            audit = dict(hits=[1], before="original", after="edited")
            numerics = dict(passed=True, loss_equal=True, grad_equal=True, input_grad_equal=True,
                            update_equal=True, checked_seeds=[1337, 2026])
            hp.save(path / "audit.json", dict(audit=audit, numerics=numerics, **binding))
            if decision == "discard":
                hp.save(path / "benchmark.json", dict(**binding, profiler_during_benchmark=False,
                        paired_cpu=dict(original_us=70, edited_us=71, speedup=70 / 71),
                        audit_sha256="stale" if stale else hp.file_hash(path / "audit.json")))
        hashes = {p.name: hp.file_hash(p) for p in path.iterdir()}
        hp.save(path / "result.json", dict(id=key, plan=plan, decision=decision, graph_evidence=hashes, **binding))
        self.state["attempts"].append(key)
        self.state["result_hashes"][key] = hp.file_hash(path / "result.json")
        hp.save(self.run / "controller.json", self.state)

    @staticmethod
    def note(key, events, claim):
        return dict(id=key, keywords=["branch", "projection"], event_ids=events, title="复查分支",
                    trigger="两条分支生产相同形状的张量", mechanism="同形状的张量可能来自不同输入",
                    claim=claim, applicability="双分支投影", limits="输入顺序不一致时保留原图")

    def test_negative_and_validated_notes_survive_reopening_memory(self):
        self.trial("first", "crash", "numerical_mismatch")
        self.trial("second", "keep")
        drafts = [self.note("check-inputs", ["first"], "检查消费者是否引用同一对输入"),
                  self.note("guard-shared", ["second"], "为共享投影保留布局检查")]
        result = review(self.hp, self.repo, self.run, drafts)
        self.assertTrue(result["complete"], result)
        self.assertEqual(review(self.hp, self.repo, self.run)["review_digest"], result["review_digest"])
        prepare(self.repo)
        notes = {row["id"]: row for row in history(self.repo)}
        for draft, filename, qualification in zip(drafts, ("failure.json", "audit.json"), ("negative", "validated")):
            note = notes[draft["id"]]
            self.assertEqual(note["qualification"], qualification)
            for field in ("trigger", "mechanism", "limits", "claim"):
                self.assertEqual(note[field], draft[field])
            trial = self.run / "trials" / draft["event_ids"][0]
            self.assertIn(self.hp.file_hash(trial / filename), note["evidence_sha256"])
        self.assertIn("numerical_mismatch", notes["check-inputs"]["applicability"])
        path = self.repo / ".agent/skills/graph-rsi/references/experience/check-inputs.md"
        path.write_text(path.read_text(encoding="utf-8").replace(drafts[0]["claim"], "改写正文"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "索引"):
            history(self.repo)

    def test_discard_is_diagnostic_only_with_bound_paired_measurements(self):
        self.trial("paired", "discard")
        self.trial("stale", "discard", stale=True)
        drafts = [self.note("compare-pair", ["paired"], "减少一次调用仍要核对完整训练步"),
                  self.note("stale-data", ["stale"], "检查前向调用")]
        report = review(self.hp, self.repo, self.run, drafts)
        self.assertTrue(report["complete"], report)
        self.assertEqual([r["decision"] for r in report["lessons"]], ["new", "defer"])
        note, = history(self.repo)
        self.assertEqual(note["qualification"], "negative")
        self.assertIn("discard", note["applicability"])
        self.assertEqual(len(note["evidence_sha256"]), 3)
        self.hp.save(self.run / "trials/paired/benchmark.json", {})
        with self.assertRaisesRegex(ValueError, "改动"):
            review(self.hp, self.repo, self.run)

    def test_mixed_results_unsupported_errors_and_performance_claims_deferred(self):
        self.trial("miss", "crash", "no_effect")
        self.trial("broken", "crash", "precheck_failed")
        self.trial("kept", "keep")
        drafts = [self.note("mixed-evidence", ["miss", "kept"], "混合判断"),
                  self.note("unknown-error", ["broken"], "未定位的异常"),
                  self.note("device-claim", ["miss"], "NPU 提速")]
        report = review(self.hp, self.repo, self.run, drafts)
        self.assertTrue(report["complete"], report)
        self.assertEqual([r["decision"] for r in report["lessons"][-3:]], ["defer"] * 3)
        self.assertFalse({row["id"] for row in history(self.repo)} & {row["id"] for row in drafts})
