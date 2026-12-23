"""Exercise continuous device actions using eight synthetic rank receipts."""
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import job
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.scheduler import DEFAULT_MIN_GAIN
from graph_rsi.tools.graph.chain import pack
from graph_rsi.experiment.contract import baseline


class ContinuousJobTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recipe = Path(tmp.name)
        self.root = self.recipe / "job"
        self.config = job.source.sha(b"recipe")
        (self.recipe / "config.yaml").write_bytes(b"recipe")
        self.parent = "def rewrite(gm):\n    pass\n"
        self.child = pack([self.parent, self.parent + "# extra pass\n"]).decode()
        self.digest = job.source.sha(self.parent.encode())
        self.child_digest = job.source.sha(self.child.encode())
        self.times = {"": 100, self.digest: 90, self.child_digest: 89}
        self.peaks = {"": 1000, self.digest: 1020, self.child_digest: 1025}
        self.effects = {"": "0" * 64, self.digest: "1" * 64, self.child_digest: "2" * 64}
        self.drift = False
        # Windows without symlink permissions can test the same directory layout.
        def copy(path, target, **kwargs):
            shutil.copytree(target, path)

        for guard in (patch.dict(os.environ, HP_ROOT=tmp.name, GRAPH_RSI_MIN_GAIN="old"),
                      patch.object(job, "_guard"),
                      patch.object(job.experiment, "main", side_effect=self.fake_run),
                      patch.object(Path, "symlink_to", copy)):
            guard.start()
            self.addCleanup(guard.stop)
        self.assertEqual(self.submit("baseline")["decision"], "ok")

    def submit(self, stage, code="", parent="", **changes):
        request = dict(stage=stage, min_gain=.005, parent_sha256=parent, restore=False,
                       sha256=job.source.sha(code.encode()) if code else "",
                       candidate=code if stage == "preflight" else "", timeout=10,
                       deadline=time.time() + 500, config_sha256=self.config)
        result = job.run(self.root, self.recipe, request | changes)
        self.assertEqual(os.environ["GRAPH_RSI_MIN_GAIN"], "old")
        return result

    def fake_run(self, argv):
        name = argv[argv.index("--stage") + 1]
        folder = Path(argv[argv.index("--out") + 1]) / name
        parent = os.environ["GRAPH_RSI_PARENT_SHA256"]
        self.assertEqual(os.environ["GRAPH_RSI_RECORD_FX"], "1" if name == "profile-pass" else "0")
        self.assertEqual(os.environ["GRAPH_RSI_PARENT"],
                         str(self.root / "passes" / (parent + ".py")) if parent else "")
        cutoff = float(os.environ["GRAPH_RSI_MIN_GAIN"])
        digest = ""
        if name != "baseline":
            path = Path(argv[argv.index("--pass-py") + 1])
            digest = job.source.sha(path.read_bytes())
        if name == "preflight":
            folder /= digest
        folder.mkdir(parents=True)
        if name == "profile-pass":
            raw = b"sample_memory" if "--profile-memory" in argv else b"sample"
            (folder / "config.yaml").write_bytes(raw)
            (folder / "config.sha256").write_text(job.source.sha(raw) + "  config.yaml\n")
            (folder / "exit.code").write_text("0\n")
            save(folder / "request.json", dict(spec=baseline(), contract=job.verify.CONTRACT, profile=True))
            for i in range(8 if "--profile-all-ranks" in argv else 1):
                rank = folder / f"sampling/profile/rank_{i}"
                rank.mkdir(parents=True)
                (rank / "op_statistic.csv").write_text("OP Type,Total Time(us),Count\nAdd,10,8\n")
                row = load(self.root / f"preflight/{digest}/rank-{i}.json")
                if getattr(self, "profile_drift", False) and i == 7:
                    row["audit"]["python"]["after"] = "f" * 64
                save(folder / f"rank-{i}.json", dict(row, steps=row["steps"][:10]))
            return
        self.assertNotIn("--profile-memory", argv)
        self.assertNotIn("--profile-all-ranks", argv)
        (folder / "exit.code").write_text("0\n")
        (folder / "config.sha256").write_text(self.config + "  config.yaml\n")
        save(folder / "request.json", dict(spec=baseline(), contract=job.verify.CONTRACT, profile=False))
        active = parent if name.startswith("A") else digest
        for rank in range(8):
            before, after = self.effects[""], self.effects[active]
            if self.drift and rank == 3:
                before = "f" * 64
            audit = dict(before=before, after=before)
            if name == "preflight":
                audit["python"] = dict(before=before, after=after, hits=[1], edits=[dict(sha256=digest)])
                if digest == self.child_digest:
                    audit["python"].update(hits=[5], layer_hits=[1, 4])
            elif name != "baseline":
                audit["comparison"] = dict(variant=name[0], sha256=digest, parent_sha256=parent,
                                           min_gain=cutoff, before=before, after=after)
            steps = [dict(step=i + 1, ms=self.times[active], loss=1., grad_norm=1.,
                          sample=[1.], input_hash="8" * 64, tokens=100, peak_bytes=self.peaks[active] * job.MIB,
                          reserved_bytes=2000 * job.MIB, captures=0, replays=0) for i in range(30)]
            save(folder / f"rank-{rank}.json", dict(rank=rank, world_size=8, spec=baseline(),
                 steps=steps, compile_ms=20, sample_names=["sample"], audit=audit))

    def restore(self):
        self.assertEqual(self.submit("preflight", self.parent, restore=True)["decision"], "keep")

    def test_small_gain_still_has_to_beat_both_control_windows(self):
        self.restore()
        self.times[self.child_digest] = 89.64
        result = self.submit("preflight", self.child, self.digest, min_gain=DEFAULT_MIN_GAIN)
        self.assertEqual(result["decision"], "keep")
        self.assertAlmostEqual(result["metrics"]["gain"], .004)
        result = self.submit("verify", self.child, self.digest, min_gain=DEFAULT_MIN_GAIN)
        self.assertEqual(result["decision"], "accepted")
        self.assertAlmostEqual(result["metrics"]["gain"], .004)
        root = self.root / "comparisons" / self.child_digest
        # Only one rank in the second window fluctuates. The shared gate must rise.
        path = root / "A4/rank-7.json"
        rank = load(path)
        for step in rank["steps"]:
            step["ms"] = 90.45
        save(path, rank)
        report = job.verify.verify(root, self.root / "passes" / (self.child_digest + ".py"),
                                   parent_sha256=self.digest, min_gain=DEFAULT_MIN_GAIN)
        self.assertEqual(report["status"], "rejected")
        self.assertAlmostEqual(report["gate"], .005)
        self.assertEqual(report["windows"][0]["reasons"], ["steady_gain"])

    def test_explicit_higher_threshold_still_controls_preflight(self):
        self.restore()
        self.times[self.child_digest] = 89.64
        result = self.submit("preflight", self.child, self.digest, min_gain=.005)
        self.assertAlmostEqual(result["metrics"]["gain"], .004)
        self.assertEqual(result["decision"], "discard")
        self.assertEqual(result["metrics"]["reason"], "insufficient_gain")

    def test_preflight_requires_strictly_more_than_default_gain(self):
        self.times[self.digest] = 99.7
        result = self.submit("preflight", self.parent, min_gain=DEFAULT_MIN_GAIN)
        self.assertAlmostEqual(result["metrics"]["gain"], .003)
        self.assertEqual(result["decision"], "discard")
        self.assertEqual(result["metrics"]["reason"], "insufficient_gain")

    def test_lifetime_and_parent_gains_and_independent_profiles(self):
        self.restore()
        result = self.submit("preflight", self.child, self.digest)
        self.assertEqual(result["decision"], "keep")
        self.assertAlmostEqual(result["metrics"]["cumulative_gain"], .11)
        self.assertAlmostEqual(result["metrics"]["gain"], 1 / 90)
        self.assertEqual(result["metrics"]["memory"]["max_extra_mib"], 25)
        self.assertEqual(result["metrics"]["parent_memory"]["max_extra_mib"], 5)
        self.assertEqual(result["metrics"]["layer_hits"], [[1, 4]] * 8)
        for code, key in ((self.parent, self.digest), (self.child, self.child_digest)):
            self.assertEqual(self.submit("profile-pass", code)["decision"], "ok")
            self.assertTrue((self.root / "profiles" / key / "profile-pass" / "sampling").is_dir())
            self.assertEqual(self.submit("profile-pass", code)["decision"], "blocked")
        result = self.submit("verify", self.child, self.digest)
        self.assertEqual(result["decision"], "accepted", result)
        receipt = load(self.root / "comparisons" / self.child_digest / "verification.json")
        self.assertEqual(receipt["parent_sha256"], self.digest)
        self.assertAlmostEqual(receipt["gain"], 1 / 90)
        self.assertAlmostEqual(receipt["cumulative_gain"], .11)

    def test_insufficient_increment_cannot_reuse_earlier_gain(self):
        self.restore()
        self.times[self.child_digest] = 89.9
        result = self.submit("preflight", self.child, self.digest)
        self.assertEqual(result["decision"], "discard")
        self.assertEqual(result["metrics"]["reason"], "insufficient_gain")
        self.assertGreater(result["metrics"]["cumulative_gain"], .10)

    def profile_parent(self):
        space = patch.object(job.shutil, "disk_usage", return_value=SimpleNamespace(free=64 << 30))
        space.start()
        self.addCleanup(space.stop)
        self.restore()
        result = self.submit("profile-pass", self.parent, profile_all_ranks=True, profile_memory=True)
        self.assertEqual(result["decision"], "ok")

    def profile_child(self, **opts):
        options = dict(profile_candidate=True, candidate_memory=True, deadline=time.time() + 3000)
        return self.submit("preflight", self.child, self.digest, **(options | opts))

    def test_diagnose_discard_preserves_timing_and_parent(self):
        self.profile_parent()
        self.times[self.child_digest] = 91
        result = self.profile_child()
        self.assertEqual(result["decision"], "discard")
        self.assertEqual(result["metrics"]["reason"], "insufficient_gain")
        self.assertEqual(result["metrics"]["step_ms"], 91)
        capture = result["metrics"]["candidate_profile"]
        self.assertTrue(capture["available"], capture)
        self.assertEqual(capture["sha256"], self.child_digest)
        self.assertEqual(capture["parent_sha256"], self.digest)
        self.assertEqual(capture["metrics"]["op_count"], 1)
        folder = self.root / "candidate-profiles" / self.child_digest / "profile-pass"
        self.assertTrue((folder / "sampling/profile/rank_7").is_dir())
        self.assertFalse((self.root / "profiles" / self.child_digest).exists())

    def test_independent_diagnostic_does_not_block_abba_or_promotion_profile(self):
        self.profile_parent()
        result = self.profile_child()
        self.assertEqual(result["decision"], "keep")
        self.assertTrue(result["metrics"]["candidate_profile"]["available"])
        self.assertEqual(self.submit("verify", self.child, self.digest)["decision"], "accepted")
        self.assertEqual(self.submit("profile-pass", self.child, profile_all_ranks=True)["decision"], "ok")

    def test_disallow_profile_after_memory_veto(self):
        self.profile_parent()
        self.peaks[self.child_digest] = 1040
        result = self.profile_child()
        self.assertEqual(result["metrics"]["reason"], "memory_limit")
        self.assertNotIn("candidate_profile", result["metrics"])
        self.assertFalse((self.root / "candidate-profiles").exists())

    def test_optional_veto_capture_does_not_change_admission(self):
        self.profile_parent()
        self.peaks[self.child_digest] = 1040
        result = self.profile_child(diagnose_memory_veto=True)
        self.assertEqual(result["decision"], "discard")
        actual = result["metrics"]
        self.assertEqual(actual["reason"], "memory_limit")
        self.assertTrue(actual["candidate_profile"]["available"])
        self.assertEqual(len(actual["audit"]), 8)
        self.assertEqual(actual["compile_ms"], 20)
        root = self.root / "candidate-profiles" / self.child_digest
        job.experiment.plan(root, "profile-pass", self.config, self.child_digest, diagnostic=True)
        with self.assertRaises(job.MemoryViolation):
            job.experiment.plan(root, "profile-pass", self.config, self.child_digest)
        with self.assertRaises(ValueError):
            job.experiment.plan(root, "A1", self.config, self.child_digest, diagnostic=True)

    def test_veto_followup_must_be_validated(self):
        self.profile_parent()
        self.drift = True
        self.peaks[self.child_digest] = 1040
        result = self.profile_child(diagnose_memory_veto=True)
        self.assertEqual(result["decision"], "discard")
        self.assertNotIn("candidate_profile", result["metrics"])
        self.assertFalse((self.root / "candidate-profiles").exists())

    def test_backfill_old_memory_veto_is_isolated(self):
        self.profile_parent()
        self.peaks[self.child_digest] = 1040
        self.assertEqual(self.profile_child()["decision"], "discard")
        opts = dict(diagnostic_replay=True, profile_all_ranks=True, profile_memory=True)
        data = self.submit("profile-pass", self.child, self.digest, **opts)
        self.assertEqual(data["decision"], "ok", data)
        self.assertTrue(data["metrics"]["diagnostic_only"])
        self.assertEqual(len(data["metrics"]["timed_audit"]), 8)
        self.assertFalse((self.root / "profiles" / self.child_digest).exists())
        self.assertEqual(self.submit("verify", self.child, self.digest, **opts)["decision"], "blocked")
        self.assertEqual(self.submit("profile-pass", self.parent, **opts)["decision"], "blocked")

    def test_diagnostic_rejects_single_rank_graph_drift(self):
        self.profile_parent()
        self.profile_drift = True
        result = self.profile_child()
        self.assertEqual(result["decision"], "keep")
        self.assertEqual(result["metrics"]["candidate_profile"]["reason"], "unverified_candidate_profile")

    def test_diagnostic_rejects_changed_profiler_settings(self):
        self.profile_parent()
        result = self.profile_child(candidate_memory=False)
        self.assertEqual(result["decision"], "keep")
        self.assertEqual(result["metrics"]["candidate_profile"]["reason"], "profile_settings_mismatch")

    def test_diagnostic_preserves_verification_budget(self):
        self.profile_parent()
        result = self.profile_child(deadline=time.time() + 1210)
        self.assertEqual(result["decision"], "keep")
        self.assertEqual(result["metrics"]["candidate_profile"]["reason"], "insufficient_profile_time")
        self.assertFalse((self.root / "candidate-profiles").exists())

    def test_diagnostic_preserves_disk_budget(self):
        self.profile_parent()
        with patch.object(job.shutil, "disk_usage", return_value=SimpleNamespace(free=1 << 20)):
            result = self.profile_child()
        self.assertEqual(result["decision"], "keep")
        self.assertEqual(result["metrics"]["candidate_profile"]["reason"], "insufficient_profile_space")
        self.assertFalse((self.root / "candidate-profiles").exists())

    def test_device_guard_runs_again_before_diagnostic(self):
        self.profile_parent()
        with patch.object(job, "_guard", side_effect=[None, RuntimeError("busy")]):
            result = self.profile_child()
        self.assertEqual(result["decision"], "keep")
        self.assertEqual(result["metrics"]["candidate_profile"]["reason"], "devices_busy")

    def test_only_explicit_continuous_candidate_may_request_diagnostic(self):
        for override in (dict(restore=True), dict(profile_candidate=1), dict(candidate_memory="0"),
                         dict(profile_candidate=False), dict(profile_memory=True)):
            self.assertEqual(self.profile_child(**override)["metrics"]["reason"], "invalid_request")
        self.assertEqual(self.submit("baseline", profile_candidate=True)["metrics"]["reason"], "invalid_request")

    def test_cumulative_memory_cap(self):
        self.restore()
        self.peaks[self.child_digest] = 1040
        result = self.submit("preflight", self.child, self.digest)
        self.assertEqual(result["decision"], "discard")
        self.assertEqual(result["metrics"]["reason"], "memory_limit")

    def test_repeated_graph_rejected_even_with_apparent_gain(self):
        self.restore()
        self.effects[self.child_digest] = self.effects[self.digest]
        result = self.submit("preflight", self.child, self.digest)
        self.assertEqual(result["decision"], "discard")
        self.assertEqual(result["metrics"]["reason"], "no_effect")

    def test_base_graph_drift_on_one_rank(self):
        self.restore()
        self.drift = True
        result = self.submit("preflight", self.child, self.digest)
        self.assertEqual(result["decision"], "failed")
        self.assertEqual(result["metrics"]["reason"], "graph_mismatch")

    def test_bad_parent_and_restore_requests(self):
        self.times[self.digest] = 99.9
        self.restore()
        job.experiment.main.reset_mock()
        for override in (dict(min_gain=float("nan")), dict(min_gain=0), dict(restore=True),
                         dict(parent_sha256=".."), dict(parent_sha256=self.child_digest)):
            self.assertEqual(self.submit("preflight", self.child, self.digest, **override)["decision"], "blocked")
        (self.root / "passes" / (self.digest + ".py")).write_bytes(b"changed")
        self.assertEqual(self.submit("preflight", self.child, self.digest)["decision"], "failed")
        job.experiment.main.assert_not_called()

    def test_stacked_restore_and_prefix_check(self):
        self.assertEqual(self.submit("preflight", self.child)["metrics"]["reason"], "parent_mismatch")
        self.assertEqual(self.submit("preflight", self.child, restore=True)["decision"], "keep")
        self.assertEqual(self.submit("preflight", self.parent, self.child_digest)["metrics"]["reason"],
                         "parent_mismatch")
