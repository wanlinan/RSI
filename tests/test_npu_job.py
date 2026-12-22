"""Synthetic receipts exercise the server job without an NPU or model."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import json
import os
import time

from graph_rsi.backends.npu import job
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.contract import baseline


class JobTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recipe = Path(tmp.name)
        self.root = self.recipe / "run"
        (self.recipe / "config.yaml").write_bytes(b"config")
        self.config = job.source.sha(b"config")
        self.code = "def rewrite(gm):\n    return None\n"
        self.digest = job.source.sha(self.code.encode())
        self.changed = False
        self.speed = 90
        for mock in (patch.dict(os.environ, HP_ROOT=tmp.name),
                     patch.object(job, "_guard"),
                     patch.object(job.experiment, "main", side_effect=self.trial)):
            mock.start()
            self.addCleanup(mock.stop)

    def submit(self, action, **values):
        request = dict(stage=action, timeout=10, deadline=time.time() + 1000,
                       sha256="" if action in ("baseline", "profile") else self.digest,
                       candidate=self.code if action == "preflight" else "", config_sha256=self.config)
        return job.run(self.root, self.recipe, request | values)

    def trial(self, argv):
        name = argv[argv.index("--stage") + 1]
        self.assertEqual(os.environ["GRAPH_RSI_RECORD_FX"], "1" if name == "profile" else "0")
        directory = Path(argv[argv.index("--out") + 1]) / name
        if name == "preflight":
            directory /= self.digest
        if name not in ("profile", "baseline"):
            self.assertEqual(Path(argv[argv.index("--pass-py") + 1]).read_text(), self.code)
        current = directory.relative_to(self.root).as_posix() if name == "preflight" else name
        self.assertEqual(load(self.root / "progress.json")["stage"], current)
        directory.mkdir(parents=True)
        print("local-only diagnostics")
        if name.startswith("profile"):
            rank = directory / "sampling/profile/rank_0"
            rank.mkdir(parents=True)
            (rank / "op_statistic.csv").write_text("OP Type,Total Time(us),Count\nGatherV3,12,3\n")
            return
        (directory / "exit.code").write_text("0\n")
        (directory / "config.sha256").write_text(self.config + "  config.yaml\n")
        save(directory / "request.json", dict(spec=baseline(), contract=job.verify.CONTRACT, profile=False))
        candidate = name == "preflight" or name.startswith("B")
        for rank in range(8):
            before, after = f"{rank:064x}", "a" * 64
            if self.changed and name == "B4" and rank == 7:
                after = "b" * 64
            audit = dict(before=before, after=before)
            if name == "preflight":
                audit["python"] = dict(before=before, after=after, hits=[1], edits=[dict(sha256=self.digest)])
            elif name != "baseline":
                audit["comparison"] = dict(variant=name[0], sha256=self.digest,
                                           before=before, after=after if candidate else before)
            steps = [dict(step=i + 1, ms=self.speed if candidate else 100, loss=1., grad_norm=1.,
                          sample=[1.], input_hash="8" * 64, tokens=100, peak_bytes=1000 * job.MIB,
                          reserved_bytes=2000 * job.MIB, captures=0, replays=0) for i in range(30)]
            save(directory / f"rank-{rank}.json", dict(rank=rank, world_size=8, spec=baseline(),
                 steps=steps, compile_ms=20, sample_names=["secret"], audit=audit))

    def test_preflight_profile_and_two_verified_windows(self):
        self.assertEqual(self.submit("baseline")["metrics"]["step_ms"], 100)
        self.assertEqual(self.submit("profile")["metrics"]["ops"][0]["count"], 3)
        result = self.submit("preflight")
        self.assertEqual(result["decision"], "keep")
        self.assertEqual(result["metrics"]["hits"], [1] * 8)
        self.assertEqual(self.submit("profile-pass")["metrics"]["op_count"], 1)
        job._guard.reset_mock()
        result = self.submit("verify")
        self.assertEqual(result["decision"], "accepted")
        self.assertEqual(job._guard.call_count, 8)
        self.assertEqual(len(result["metrics"]["windows"]), 2)
        self.assertNotIn("secret", json.dumps(result))
        self.assertEqual(self.submit("verify")["decision"], "blocked")

    def test_memory_veto_preserves_valid_preflight_timing_only(self):
        self.submit("baseline")
        def excess(argv):
            self.trial(argv)
            path = self.root / "preflight" / self.digest / "rank-7.json"
            data = load(path)
            data["steps"][-1]["reserved_bytes"] += 800 * job.MIB
            save(path, data)
        with patch.object(job.experiment, "main", side_effect=excess):
            result = self.submit("preflight")
        self.assertEqual(result["decision"], "discard")
        details = result["metrics"]
        self.assertEqual(details["reason"], "memory_limit")
        self.assertEqual(details["memory"]["violations"][0]["rank"], 7)
        self.assertEqual(details["step_ms"], 90)
        self.assertAlmostEqual(details["gain"], .1)
        self.assertNotIn("secret", json.dumps(result))
        self.assertEqual(job._rejected_measurement(self.root, "preflight/bad", self.config, "", ""), {})

    def test_reject_rank_mismatch_even_with_speedup(self):
        self.submit("baseline")
        self.submit("preflight")
        self.changed = True
        result = self.submit("verify")
        self.assertEqual(result["decision"], "rejected")
        self.assertEqual(result["metrics"]["mismatched_ranks"], {"B4": [7]})

    def test_independent_windows_after_rejection(self):
        self.submit("baseline")
        self.submit("preflight")
        self.changed = True
        # Avoid platform symlink permissions on Windows by creating a real
        # copy in the fake workspace. The Linux job uses read-only inputs.
        import shutil
        def link(path, target, **kwargs):
            shutil.copytree(target, path)
        with patch.object(Path, "symlink_to", link):
            self.assertEqual(self.submit("verify", separate_windows=True)["decision"], "rejected")
            self.assertEqual(self.submit("verify", separate_windows=True)["decision"], "blocked")
            old = self.root / "comparisons" / self.digest / "verification.json"
            self.changed = False
            self.code += "# revised\n"
            self.digest = job.source.sha(self.code.encode())
            self.assertEqual(self.submit("preflight")["decision"], "keep")
            self.assertEqual(self.submit("verify", separate_windows=True)["decision"], "accepted")
            self.assertEqual(load(old)["status"], "rejected")

    def test_guard_deadline_and_source(self):
        for opts in (dict(timeout=True), dict(deadline=0), dict(sha256="1" * 64),
                     dict(config_sha256="2" * 64)):
            self.assertEqual(self.submit("preflight", **opts)["decision"], "blocked")
        job.experiment.main.assert_not_called()
        self.submit("baseline")
        self.submit("preflight")
        job._guard.side_effect = [None, RuntimeError("private resource path")]
        result = self.submit("verify")
        self.assertEqual(result["decision"], "blocked")
        self.assertTrue((self.root / "A1").exists())
        self.assertFalse((self.root / "B1").exists())
        self.assertNotIn("private", str(result))

    def test_no_gain_and_digest_tampering(self):
        self.submit("baseline")
        self.speed = 100
        self.assertEqual(self.submit("preflight")["decision"], "discard")
        (self.root / "passes" / (self.digest + ".py")).write_text("bad")
        self.assertEqual(self.submit("verify")["decision"], "failed")
        self.assertFalse((self.root / "A1").exists())

    def test_log_diagnostics_exclude_traceback_and_path(self):
        def fail(argv):
            folder = self.root / "preflight" / self.digest
            folder.mkdir(parents=True)
            (folder / "train.log").write_text(
                f'File "<graph_pass_{self.digest}>", line 52, in rewrite\nRuntimeError: no_effect secret')
            raise RuntimeError(str(self.root))
        job.experiment.main.side_effect = fail
        result = self.submit("preflight")
        self.assertEqual(result["decision"], "failed")
        self.assertEqual(result["metrics"]["pass_lines"], [52])
        self.assertEqual(result["metrics"]["reason"], "no_effect")
        self.assertNotIn("secret", str(result))
        self.assertNotIn(str(self.root), str(result))
