"""Controller-selected NPU visibility, with mocked training devices and launchers."""

import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from graph_rsi import sandbox, wln_device


ALLOCATED = ("10", "9", "7", "4", "6", "8", "13", "11")
ROOT = Path(sandbox.__file__).resolve().parent


class DeviceSubsetTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        mock = stack.enter_context
        mock(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(ALLOCATED),
                        ASCEND_VISIBLE_DEVICES="all", ASCEND_DEVICE_ID="10", RSI_TRAIN_BACKEND="bwrap"))
        self.recipe = {"model": {}, "dataset": {
            "data_path": str(ROOT / "data"), "model_assets": {
                "tokenizer": {"pretrained_model_name_or_path": str(ROOT / "tokenizer")}}}}
        mock(patch.dict(sys.modules, yaml=SimpleNamespace(safe_load=lambda _: self.recipe)))
        self.read_config = mock(patch.object(Path, "read_text", autospec=True, return_value="recipe"))
        mock(patch.object(Path, "rglob", return_value=[]))
        mock(patch.object(sandbox, "_tools", return_value=("codex", "bwrap")))
        mock(patch.object(sandbox, "_box", side_effect=lambda *args: ["bwrap"]))
        mock(patch.object(os, "getgroups", return_value=[], create=True))
        mock(patch.object(os, "geteuid", return_value=0, create=True))
        self.missing = None
        mock(patch.object(Path, "exists", autospec=True, side_effect=lambda p: p.name != self.missing))
        mock(patch.object(Path, "is_symlink", return_value=False))
        mock(patch.object(Path, "stat", return_value=SimpleNamespace(st_gid=20)))
        self.bwrap = mock(patch.object(subprocess, "run"))
        self.wln = mock(patch.object(wln_device, "run"))

    def launch(self, script="npu_worker.py", executable=sys.executable, **options):
        cmd = [executable, str(ROOT / script), "config", "output"]
        return sandbox.train(cmd, cwd=ROOT / "work", config=ROOT / "recipe.yaml",
                             output=ROOT / "output", **options)

    def assert_devices(self, launcher, ids):
        argv, = launcher.call_args.args
        mounted = [Path(argv[i + 1]).name for i, op in enumerate(argv) if op == "--dev-bind"]
        self.assertEqual(mounted, ["davinci_manager", "devmm_svm", "hisi_hdc", *("davinci" + i for i in ids)])
        env = launcher.call_args.kwargs["env"]
        self.assertEqual(env["ASCEND_RT_VISIBLE_DEVICES"], ",".join(ids))
        self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], ",".join(ALLOCATED))
        if len(ids) < 8:
            self.assertNotIn("ASCEND_VISIBLE_DEVICES", env)
            self.assertNotIn("ASCEND_DEVICE_ID", env)

    def test_developer_yaml_cannot_request_new_host_mounts(self):
        trusted = ROOT / "recipe.yaml"
        experiment = ROOT / "probe/recipe.yaml"
        sandbox.train([sys.executable, str(ROOT / "measure.py")], cwd=ROOT / "work",
                      config=experiment, assets_config=trusted, output=ROOT / "output",
                      devices=ALLOCATED[:4])
        self.read_config.assert_called_once_with(trusted, encoding="utf-8")
        _, protected, mounted, _ = sandbox._box.call_args.args
        self.assertEqual(protected, trusted.parent / "private")
        self.assertIn(experiment, mounted)
        self.assertIn(ROOT / "data", mounted)
        self.assertNotIn(trusted, mounted)

    def test_one_to_seven_cards_and_formal_eight_are_independent(self):
        for script in ("measure.py", "npu_worker.py"):
            for count in range(1, 8):
                with self.subTest(script=script, count=count):
                    ids = ALLOCATED[1:count + 1]
                    self.launch(script, devices=ids)
                    self.assert_devices(self.bwrap, ids)
                    self.assertNotIn("devices", self.bwrap.call_args.kwargs)
        self.launch("measure.py")
        self.assert_devices(self.bwrap, ALLOCATED)
        self.wln.assert_not_called()

    def test_wln_authorization_is_explicit_and_preserves_rank_order(self):
        ids = ("9", "6", "13")
        with patch.dict(os.environ, RSI_TRAIN_BACKEND="wln"):
            self.launch(devices=ids)
            self.assert_devices(self.wln, ids)
            self.assertEqual(self.wln.call_args.kwargs["devices"], ids)
            self.launch("measure.py")
            self.assert_devices(self.wln, ALLOCATED)
            self.assertIsNone(self.wln.call_args.kwargs.get("devices"))
        self.bwrap.assert_not_called()

    def test_invalid_requests_do_not_launch(self):
        for ids in ((), ALLOCATED, "10", ["10"], (10,), ("",), ("9", "9"), ("6", "9"), ("1",)):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.launch(devices=ids)
        for script, executable in (("work/npu_worker.py", sys.executable), ("work/measure.py", sys.executable),
                                   ("npu_worker.py", "/bin/sh")):
            with self.subTest(script=script, executable=executable), self.assertRaises(ValueError):
                self.launch(script, executable=executable, devices=("10",))
        self.bwrap.assert_not_called()
        self.wln.assert_not_called()

    def test_invalid_controller_allocation_blocks_measurement_and_subset(self):
        for allocation in ("", "10", "10,9,7,4,6,8,10,11", "10,9,7,4,6,8,010,11", "10,9,7,4,6,8,x,11"):
            with self.subTest(allocation=allocation), patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=allocation):
                with self.assertRaises(ValueError):
                    self.launch("measure.py")
                with self.assertRaises(ValueError):
                    self.launch(devices=("10",))
        self.bwrap.assert_not_called()
        self.wln.assert_not_called()

    def test_missing_device_aborts_both_launchers(self):
        self.missing = "davinci7"
        for backend in ("wln", "bwrap"):
            with self.subTest(backend=backend), patch.dict(os.environ, RSI_TRAIN_BACKEND=backend):
                with self.assertRaisesRegex(RuntimeError, "davinci7"):
                    self.launch(devices=("9", "7"))
                with self.assertRaisesRegex(RuntimeError, "davinci7"):
                    self.launch("measure.py")
        self.bwrap.assert_not_called()
        self.wln.assert_not_called()

    def test_bwrap_cpu_probe_can_run_without_accelerators(self):
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=""):
            self.launch()
        self.assertEqual(self.bwrap.call_args.kwargs["env"]["ASCEND_RT_VISIBLE_DEVICES"], "")
        self.assertNotIn("davinci10", str(self.bwrap.call_args.args))
