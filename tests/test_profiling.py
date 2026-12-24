"""Test the actual Ascend CSV layout without a device or a live training job."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_rsi.profiling import profile_baseline, summarize


class ProfileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.recipe = self.root / "recipe.yaml"
        self.recipe.write_text("training: {max_steps: 30}\n", encoding="utf-8")
        self.out = self.root / "sample"

    def make_trace(self):
        (self.out / "rank-0.fx.py").write_text("joint graph", encoding="utf-8")
        for rank in range(8):
            directory = self.out / "profile" / f"rank_{rank}" / "worker" / "ASCEND_PROFILER_OUTPUT"
            directory.mkdir(parents=True)
            self.csv = directory / "kernel_details.csv"
            self.csv.write_text(
                "Step Id,Type,Accelerator Core,Start Time(us),Duration(us)\n"
                "8,Warmup,AI_CORE,50,90000\n"
                "9,MatMul,AI_CORE,1798059351599506.945\t,1000\n"
                "9,Other,AI_CORE,1798059351599507.945,100\n"
                "9,HCCL,COMMUNICATION,1798059351600006.945,1000\n"
                "10,hcom_allGather_,,0,2000\n"
                f"10,MatMul,AI_CORE,3000,{1000 if rank != 7 else 9000}\n",
                encoding="utf-8-sig")

    def test_baseline_profile_only_and_rank_step_averages(self):
        def launch(cmd, **kwargs):
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertEqual(Path(cmd[1]).name, "measure.py")
            self.assertEqual(cmd[-3:], [str(self.recipe.resolve()), str(self.out.resolve()), "--profile"])
            self.make_trace()
            return subprocess.CompletedProcess(cmd, 0)

        with patch("graph_rsi.profiling.subprocess.run", side_effect=launch):
            data = profile_baseline(self.root, self.recipe, self.out)
        self.assertEqual(data, json.loads((self.out / "summary.json").read_text(encoding="utf-8")))
        self.assertEqual(data["steps"], [9, 10])
        self.assertEqual(data["samples"], 16)
        self.assertEqual(data["compute"][0], dict(op="MatMul", mean_ms=1.5, calls_per_rank_step=1))
        self.assertEqual(data["communication"][0]["op"], "hcom_allGather_")
        self.assertEqual(data["mean_timeline_ms"],
                         dict(gap=0.5, compute_only=1.25, communication_only=1.25, overlap=0.25, span=3.25))
        self.assertNotIn("Warmup", str(data))
        self.assertEqual(self.recipe.read_text(encoding="utf-8"), "training: {max_steps: 30}\n")

    def test_incomplete_or_invalid_traces_cannot_drive_planning(self):
        self.out.mkdir()
        with self.assertRaisesRegex(ValueError, "联合图"):
            summarize(self.out)
        self.make_trace()
        header = "Step Id,Type,Start Time(us),Duration(us)\n"
        for body in ("", header + "9,MatMul,1,2\n",
                     header + "9,MatMul,1,2\n10,MatMul,3,nan\n",
                     header + "9,MatMul,1,-1\n10,MatMul,3,2\n"):
            with self.subTest(body=body), self.assertRaisesRegex(ValueError, "rank_7"):
                self.csv.write_text(body, encoding="utf-8")
                summarize(self.out)
        self.csv.unlink()
        with self.assertRaisesRegex(ValueError, "rank_7"):
            summarize(self.out)

    def test_failed_capture_leaves_log_without_summary(self):
        with (patch("graph_rsi.profiling.subprocess.run", return_value=subprocess.CompletedProcess([], 1)),
              self.assertRaisesRegex(RuntimeError, "train.log")):
            profile_baseline(self.root, self.recipe, self.out)
        self.assertTrue((self.out / "train.log").exists())
        self.assertFalse((self.out / "summary.json").exists())
