"""Check the raw eight-rank capture contract without devices or training."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_rsi.profiling import profile_baseline


class ProfileTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.recipe = self.root / "recipe.yaml"
        self.recipe.write_text("training: {max_steps: 30}\n", encoding="utf-8")
        self.out = self.root / "sample"

    def capture(self, fault=None):
        def launch(cmd, **kwargs):
            self.assertEqual(kwargs["cwd"], self.root)
            self.assertEqual(kwargs["config"], self.recipe)
            self.assertIsNone(kwargs["devices"])
            self.assertNotIn("--quick-ranks", cmd)
            self.assertEqual(Path(cmd[1]).name, "measure.py")
            self.assertEqual(cmd[-3:], [str(self.recipe.resolve()), str(self.out.resolve()), "--profile"])
            graph = self.out / "rank-0.fx.py"
            if fault == "graph-link":
                graph.symlink_to(self.recipe)
            elif fault != "missing-graph":
                graph.write_bytes(b"" if fault == "empty-graph" else b"joint graph")

            profile = self.out / "profile"
            if fault == "profile-link":
                target = self.root / "external"
                target.mkdir()
                profile.symlink_to(target, target_is_directory=True)
            for rank in range(8):
                root = profile / f"rank_{rank}"
                if rank == 7 and fault == "missing-rank":
                    continue
                if rank == 7 and fault == "rank-link":
                    root.symlink_to(profile / "rank_0", target_is_directory=True)
                    continue
                root.mkdir(parents=True)
                if rank == 7 and fault == "nested-link":
                    (root / "worker").symlink_to(profile / "rank_0", target_is_directory=True)
                    continue
                output = root / "worker" / "raw"
                output.mkdir(parents=True)
                if rank == 7 and fault == "file-link":
                    (output / "trace").symlink_to(self.recipe)
                elif rank == 7 and fault == "empty-rank":
                    (output / "trace").touch()
                else:
                    # Arbitrary binary formats and multiple files are valid.
                    (output / f"trace-{rank}").write_bytes(b"\xff\x00")
                    (output / "unparsed.db").write_bytes(b"\x80")
            return subprocess.CompletedProcess(cmd, 0)

        with (patch("graph_rsi.profiling.lease") as lease,
              patch("graph_rsi.sandbox.train", side_effect=launch)):
            data = profile_baseline(self.root, self.recipe, self.out)
        lease.assert_called_once_with(None)
        return data

    def test_raw_manifest_has_no_controller_analysis(self):
        data = self.capture()
        self.assertEqual(data, dict(ranks=8, steps=[9, 10], graph="rank-0.fx.py",
                                    rank_dirs=[f"profile/rank_{i}" for i in range(8)]))
        self.assertEqual(data, json.loads((self.out / "manifest.json").read_bytes()))
        self.assertFalse((self.out / "summary.json").exists())
        self.assertEqual(self.recipe.read_text(encoding="utf-8"), "training: {max_steps: 30}\n")

    def test_missing_empty_and_linked_artifacts_cannot_satisfy_capture(self):
        for fault in ("missing-graph", "empty-graph", "graph-link", "missing-rank", "empty-rank",
                      "profile-link", "rank-link", "nested-link", "file-link"):
            with self.subTest(fault=fault):
                self.out = self.root / fault
                with self.assertRaises(ValueError):
                    self.capture(fault)
                self.assertFalse((self.out / "manifest.json").exists())

    def test_failed_capture_leaves_log_without_manifest(self):
        with (patch("graph_rsi.profiling.lease"),
              patch("graph_rsi.sandbox.train", return_value=subprocess.CompletedProcess([], 1)),
              self.assertRaisesRegex(RuntimeError, "train.log")):
            profile_baseline(self.root, self.recipe, self.out)
        self.assertTrue((self.out / "train.log").exists())
        self.assertFalse((self.out / "manifest.json").exists())
