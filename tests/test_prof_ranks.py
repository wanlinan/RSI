"""Exercise the DSV4.1 profiler switch without launching torchrun."""
from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import experiment
from graph_rsi.backends.npu import job
from graph_rsi.experiment.records import load
from graph_rsi.tools.profiler.time import build


class ProfileRanksTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.recipe = Path(tmp.name)
        self.root = self.recipe / "run"
        self.hp = self.recipe / "hp"
        self.hp.mkdir()
        self.config = self.recipe / "config.yaml"
        self.raw = b'{"training":{"max_steps":30},"profiler":{"enable":false}}'
        self.config.write_bytes(self.raw)
        raw = b"def rewrite(gm):\n    return None\n"
        self.digest = job.source.sha(raw)
        (self.root / "passes").mkdir(parents=True)
        (self.root / "passes" / (self.digest + ".py")).write_bytes(raw)
        self.launches = []

        # A JSON subset of YAML keeps this test independent of the remote runtime.
        yaml = SimpleNamespace(safe_load=json.loads, safe_dump=json.dumps)
        for mock in (patch.dict(sys.modules, yaml=yaml), patch.dict(os.environ, HP_ROOT=str(self.hp)),
                     patch.object(Path, "symlink_to"), patch.object(job, "_guard"), patch.object(experiment, "recipe"),
                     patch.object(experiment, "environment", side_effect=lambda hp: {}),
                     patch.object(experiment, "plan", side_effect=lambda root, stage, *_: (root / stage, None)),
                     patch.object(experiment, "_run", side_effect=self.fake_launch)):
            mock.start()
            self.addCleanup(mock.stop)

    def submit(self, stage, **options):
        request = dict(stage=stage, timeout=30, min_gain=.005, deadline=time.time() + 500, config_sha256=job.source.sha(self.raw))
        if stage not in ("baseline", "profile"):
            request.update(sha256=self.digest)
        if stage == "preflight":
            request.update(candidate="def rewrite(gm):\n    return None\n")
        return job.run(self.root, self.recipe, request | options)

    def fake_launch(self, command, directory, env, *args):
        if "torch.distributed.run" not in command:
            return
        self.launches.append((command, env))
        cfg = load(directory / "config.yaml")
        for rank in cfg["profiler"].get("rank_ids", []):
            export = directory / f"sampling/profile/rank_{rank}/capture/ASCEND_PROFILER_OUTPUT"
            export.mkdir(parents=True)
            (export / "op_statistic.csv").write_text("OP Type,Total Time(us),Count\nAdd,12,3\n")
            (export / "step_trace_time.csv").write_text(
                f"Step,Stage,Communication(Not Overlapped)\n9,{50+rank},3\n10,{60+rank},4\n")

    def test_profile_and_profile_pass_collect_all_ranks(self):
        for stage in ("profile", "profile-pass"):
            result = self.submit(stage, profile_all_ranks=True)
            window = self.root / "profiles" / self.digest if stage == "profile-pass" else self.root
            self.assertEqual(result, dict(decision="ok", metrics=job.evidence(window, stage, "profile")))
            directory = window / stage
            config = load(directory / "config.yaml")
            self.assertEqual(config["training"]["max_steps"], 10)
            self.assertEqual(config["profiler"], dict(enable=True, start_step=9, stop_step=10,
                output_path="./sampling", rank_ids=list(range(8)), level=1,
                analysis=dict(enable=True, async_mode=False)))
            imbalance = build(directory)["rank_imbalance"]
            self.assertEqual(imbalance["ranks"], list(range(8)))
            self.assertEqual(imbalance["common_steps"], 2)
            self.assertEqual(imbalance["steps"][0]["slowest_rank"], 7)
            self.assertEqual(self.config.read_bytes(), self.raw)
            self.assertNotIn("--profile-all-ranks", self.launches[-1][0])
            self.assertFalse(any("PROFILE_ALL" in k for k in self.launches[-1][1]))

    def test_memory_capture_is_opt_in_and_never_changes_measured_runs(self):
        self.assertEqual(self.submit("profile", profile_all_ranks=True, profile_memory=True)["decision"], "ok")
        self.assertIs(load(self.root / "profile/config.yaml")["profiler"]["memory"], True)
        self.assertEqual(self.config.read_bytes(), self.raw)
        for stage in ("baseline", "verify", "preflight", "profile-pass"):
            self.assertEqual(self.submit(stage, profile_memory=True)["metrics"]["reason"], "invalid_request")
        self.assertEqual(len(self.launches), 1)

    def test_all_rank_steps_not_clipped_to_visible_rows(self):
        for rank in range(9):
            p = self.root / f"rank_{rank}"
            p.mkdir(parents=True)
            # The only overlap is outside both display budgets. A step
            # observed only by rank zero must not enter the aggregate.
            rows = [f"{s},200,1,{81 if (rank, s) == (8, 9) else 0}" for s in range(1, 10)]
            if rank == 0:
                rows.append("10,200,1,150")
            (p / "step_trace_time.csv").write_text(
                "Step,Stage,Communication(Not Overlapped),Overlapped\n" + "\n".join(rows))
        stats = build(self.root)["rank_imbalance"]
        self.assertTrue(stats["steps_truncated"] and stats["ranks_truncated"])
        self.assertEqual(stats["common_steps"], 9)
        self.assertEqual(len(stats["steps"]), 8)
        self.assertEqual(len(stats["steps"][0]["by_rank"]), 8)
        pooled = stats["all_rank_steps"]
        self.assertEqual(pooled["rank_steps"], 81)
        self.assertEqual(pooled["mean_overlap_us"], 1)
        self.assertEqual(pooled["mean_exposed_us"], 1)
        self.assertEqual(pooled["overlap_pct"], 50)
        self.assertIsNone(pooled["mean_compute_us"])
        trace = self.root / "rank_8/step_trace_time.csv"
        trace.write_text(trace.read_text().replace("9,200,1,81", "9,200,1,NA"))
        partial = build(self.root)["rank_imbalance"]["all_rank_steps"]
        self.assertEqual(partial["mean_exposed_us"], 1)
        self.assertIsNone(partial["mean_overlap_us"])
        self.assertIsNone(partial["overlap_pct"])

    def test_nonzero_rank_cannot_impersonate_rank_zero(self):
        for name in ("rank_0", "rank_7", "legacy"):
            export = self.root / name / "capture/ASCEND_PROFILER_OUTPUT"
            export.mkdir(parents=True)
            (export / "step_trace_time.csv").write_text("Step,Stage\n9,200\n")
        self.assertEqual(build(self.root)["rank_imbalance"]["ranks"], [0, 7])
        for name in ("rank_0", "legacy"):
            self.assertEqual(build(self.root / name)["step_breakdown"]["rank"], 0)
        for suffix in ("", "capture", "capture/ASCEND_PROFILER_OUTPUT"):
            with self.assertRaisesRegex(ValueError, "parent containing rank_0"):
                build(self.root / "rank_7" / suffix)
        (export / "ascend_pytorch_profiler_7.db").touch()
        with self.assertRaisesRegex(ValueError, "parent containing rank_0"):
            build(export)

    def test_default_capture_and_control_are_unchanged(self):
        self.assertEqual(self.submit("profile")["decision"], "ok")
        self.assertEqual(load(self.root / "profile/config.yaml")["profiler"]["rank_ids"], [0])
        with patch.object(experiment, "records", return_value=[]), patch.object(experiment, "compare", return_value={}), \
                patch.object(job, "_measure", return_value={"decision": "ok"}):
            self.assertEqual(self.submit("baseline", profile_all_ranks=False)["decision"], "ok")
        self.assertEqual((self.root / "baseline/config.yaml").read_bytes(), self.raw)
        self.assertEqual(load(self.root / "baseline/request.json"),
                         dict(spec=experiment.baseline(), contract=experiment.CONTRACT, profile=False))

    def test_refuse_wrong_stage_or_non_boolean_before_execution(self):
        for stage in ("baseline", "preflight", "verify"):
            self.assertEqual(self.submit(stage, profile_all_ranks=True)["metrics"]["reason"], "invalid_request")
        for value in (None, "true", 1):
            self.assertEqual(self.submit("profile", profile_all_ranks=value)["metrics"]["reason"], "invalid_request")
        for stage in ("baseline", "preflight", *experiment.ORDER):
            with redirect_stderr(StringIO()) as stderr, self.assertRaises(SystemExit):
                experiment.main(["--stage", stage, "--hp", str(self.hp), "--config", str(self.config),
                                 "--out", str(self.root), "--profile-all-ranks"])
            self.assertIn("--profile-all-ranks requires", stderr.getvalue())
        self.assertEqual(self.launches, [])
