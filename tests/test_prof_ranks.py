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

from examples.hyperinfrarsi.dsv41 import experiment
from graph_rsi import npu_job as job
from graph_rsi.loop import load
from graph_rsi.prof_time import build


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
                     patch.object(job, "_guard"), patch.object(experiment, "recipe"),
                     patch.object(experiment, "environment", side_effect=lambda hp: {}),
                     patch.object(experiment, "plan", side_effect=lambda root, stage, *_: (root / stage, None)),
                     patch.object(experiment, "_run", side_effect=self.fake_launch)):
            mock.start()
            self.addCleanup(mock.stop)

    def submit(self, stage, **options):
        request = dict(stage=stage, timeout=30, deadline=time.time() + 500, config_sha256=job.source.sha(self.raw))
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
            self.assertEqual(result, dict(decision="ok", metrics=job.evidence(self.root, stage, "profile")))
            directory = self.root / stage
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
