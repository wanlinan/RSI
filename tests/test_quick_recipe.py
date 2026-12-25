"""Verify private developer recipes and the handoff of the winning implementation."""

import hashlib
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from graph_rsi import quick
from graph_rsi.agents import save


class DeveloperRecipeTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        self.src = self.out / "work/feature-1"
        self.trial = self.out / "public/feature-1/try-1"
        self.trial.mkdir(parents=True)
        self.folder = self.out / "developer-npu/feature-1/try-1/run-001"
        self.folder.mkdir(parents=True)
        (self.folder / "check.requested").touch()
        (self.out / "recipe.yaml").write_text("training: {max_steps: 30}\n")
        self.recipe = "training: {max_steps: 5}\nmodel: {note: private-sentinel}\n"
        self.config = self.folder / "recipe.yaml"
        self.config.write_bytes(self.recipe.encode())
        self.request = dict(base=False, script="", argv=["--check"], timeout=0, recipe=self.recipe, warmup=2)
        save(self.folder / "request.json", self.request)
        self.change = b"the winning patch"

    def train(self, cmd, *, config, assets_config, output, cwd, **kwargs):
        self.assertEqual(config, self.config)
        self.assertEqual(assets_config, self.out / "recipe.yaml")
        self.assertEqual(config.read_bytes(), self.recipe.encode())
        self.assertEqual(cwd, self.out / "best" if output.name == "A" else self.src)
        self.assertEqual(cmd[-2:], [str(config), str(output)])
        for rank in range(4):
            ms = 100 if output.name == "A" else 95
            rows = [dict(step=i, ms=500 if i <= 2 else ms, loss=1, grad_norm=1, sample=[2],
                         peak_bytes=10, reserved_bytes=12, input="same", fx=output.name)
                    for i in range(1, 6)]
            save(output / f"rank-{rank}.json", rows)
        return SimpleNamespace(returncode=0)

    def compare(self, warmup=2):
        with (patch.object(quick, "head", return_value="base"),
              patch.object(quick, "snapshot", return_value=self.change),
              patch.object(quick, "scope_error", return_value=""),
              patch.object(quick, "quick_devices", return_value=("0", "1", "2", "3")),
              patch.object(quick, "lease", return_value=nullcontext()),
              patch.object(quick.sandbox, "train", side_effect=self.train) as self.training):
            return quick.compare(self.out, self.src, self.folder, 4, 900, warmup)

    def screen(self):
        result = quick.screen(self.out, self.src, self.trial, self.change, "base", 4, True)
        public = (self.trial / "quick.json").read_text(encoding="utf-8")
        for private in ("private-sentinel", str(self.folder), "the winning patch"):
            self.assertNotIn(private, public)
        return result

    def test_custom_recipe_is_bound_to_both_arms_and_submission(self):
        result = self.compare()
        self.assertEqual(self.training.call_count, 2)
        self.assertEqual((self.folder / "change.patch").read_bytes(), self.change)
        self.assertEqual(result["recipe_sha256"], hashlib.sha256(self.recipe.encode()).hexdigest())
        self.assertEqual((result["steps"], result["warmup"]), (5, 2))
        self.assertEqual(result["times_ms"], [100, 95])
        self.assertTrue(result["passed"])
        self.assertEqual(self.screen(), result)
        self.assertFalse((self.out / "quick.yaml").exists())

    def test_replay_rejects_changed_request_config_or_patch(self):
        self.assertTrue(self.compare()["passed"])
        for name, value in (("recipe", self.recipe + "\n"), ("warmup", 1), ("patch", "candidate")):
            with self.subTest(name=name):
                save(self.folder / "request.json", {**self.request, name: value})
                self.assertFalse(self.screen()["passed"])
        save(self.folder / "request.json", self.request)
        self.config.write_text(self.recipe + "\n")
        self.assertFalse(self.screen()["passed"])
        self.config.write_bytes(self.recipe.encode())
        (self.folder / "change.patch").write_bytes(b"other")
        self.assertFalse(self.screen()["passed"])

    def test_empty_window_does_not_launch_any_measurement(self):
        self.assertFalse(self.compare(warmup=5)["passed"])
        self.training.assert_not_called()

    def test_incomplete_rank_does_not_leak_private_log_path(self):
        self.assertTrue(self.compare()["passed"])
        (self.folder / "B/rank-3.json").unlink()
        self.assertFalse(self.screen()["passed"])

    def test_incomplete_latest_check_never_falls_back_to_prior_pass(self):
        self.assertTrue(self.compare()["passed"])
        last = self.folder.with_name("run-1001")
        last.mkdir()
        (last / "check.requested").touch()
        self.assertFalse(self.screen()["passed"])
