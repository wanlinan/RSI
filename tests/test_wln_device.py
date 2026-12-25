"""Exercise the WLN training launcher without root permissions or real device nodes."""

import os
import subprocess
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from graph_rsi import sandbox, wln_device


IDS = "1,3,4,5,6,7,9,11"
CWD = "/data/work/candidate"
SCRIPT = "/data/controller/trusted_runner.py"
WORKER = "/data/controller/npu_worker.py"
OUTPUT = "/data/experiments/one"
PYTHON = "/usr/bin/python3"


def training_argv(ids=IDS, script=SCRIPT):
    args = ["bwrap", "--die-with-parent", "--new-session", "--unshare-pid", "--unshare-ipc",
            "--cap-drop", "ALL", "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    for path in (CWD, script, "/data/run/recipe.yaml", "/usr", "/sys"):
        args.extend(["--ro-bind", path, path])
    args.extend(["--bind", OUTPUT, OUTPUT])
    for name in ["davinci_manager", "devmm_svm", "hisi_hdc", *("davinci" + i for i in ids.split(","))]:
        args.extend(["--dev-bind", "/dev/" + name, "/dev/" + name])
    return args + ["--chdir", CWD, "--", PYTHON, script, "--output", OUTPUT]


class WlnDeviceTest(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.mock = stack.enter_context
        self.mock(patch.dict(os.environ, {"ASCEND_RT_VISIBLE_DEVICES": IDS,
                                        "CODEX_HOME": "/data/cli-login"}, clear=True))
        self.mock(patch.object(sys, "platform", "linux"))
        self.mock(patch.object(sys, "executable", PYTHON))
        self.uid = self.mock(patch.object(os, "geteuid", return_value=0, create=True))
        self.launch = self.mock(patch.object(subprocess, "run"))

    def test_nonconsecutive_devices_filtered_environment_and_timeout(self):
        env = dict(os.environ, PATH="/usr/bin", HOME="/data/cli-login",
                   OPENAI_API_KEY="redacted", CODEX_SQLITE_HOME="/data/cli-login",
                   ASCEND_CACHE_PATH="/tmp/cache")
        args = training_argv()
        result = wln_device.run(args, env=env, stdin=subprocess.DEVNULL, timeout=27,
                                capture_output=True, extra_groups=[10, 20])
        self.assertIs(result, self.launch.return_value)
        self.launch.assert_called_once()
        cmd, = self.launch.call_args.args
        self.assertEqual(cmd[:7], ["/usr/bin/unshare", "--mount", "--ipc", "--pid",
                                   "--fork", "--kill-child", "--mount-proc"])
        self.assertEqual(cmd[7:10], [PYTHON, "-I", "-S"])
        self.assertEqual(cmd[11:], args[1:])
        options = self.launch.call_args.kwargs
        self.assertEqual(options["timeout"], 27)
        self.assertEqual(options["extra_groups"], [10, 20])
        self.assertTrue(options["capture_output"])
        self.assertEqual(options["env"], dict(ASCEND_RT_VISIBLE_DEVICES=IDS, PATH="/usr/bin",
                                              ASCEND_CACHE_PATH="/tmp/cache", HOME="/tmp", TMPDIR="/tmp"))
        self.assertEqual(env["HOME"], "/data/cli-login")

    def test_seed_and_collective_require_explicit_configuration(self):
        os.environ.update(RSI_TORCH_EXTENSIONS_SEED="/data/cache/ops",
                          HYPER_PARALLEL_COLLECTIVE_COMPILE="0")
        wln_device.run(training_argv(), env={})
        env = self.launch.call_args.kwargs["env"]
        self.assertEqual(env["RSI_TORCH_EXTENSIONS_SEED"], "/data/cache/ops")
        self.assertEqual(env["HYPER_PARALLEL_COLLECTIVE_COMPILE"], "0")

    def test_invalid_device_allocation_never_launches(self):
        for ids in ("", "1,2", "1,1,2,3,4,5,6,7", "1,01,2,3,4,5,6,7", "0,1,2,3,4,5,6,7", "1,2,3,4,5,6,7,x"):
            with self.subTest(ids=ids), patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=ids):
                with self.assertRaises(ValueError):
                    wln_device.run(training_argv())
        with self.assertRaises(ValueError):
            wln_device.run(training_argv(), env={"ASCEND_RT_VISIBLE_DEVICES": "0,1,2,3,4,5,6,7"})
        self.launch.assert_not_called()

    def test_subset_reaches_namespace_without_remaining_device_ids(self):
        self.mock(patch.object(sandbox, "_DEVELOPER_RUNNERS", (Path(WORKER),)))
        self.mock(patch.object(Path, "exists", return_value=True))
        argv = training_argv("3,7", WORKER)
        wln_device.run(argv, devices=("3", "7"), env={"ASCEND_VISIBLE_DEVICES": IDS})
        child_env = self.launch.call_args.kwargs["env"]
        self.assertEqual(child_env, dict(ASCEND_RT_VISIBLE_DEVICES="3,7", HOME="/tmp", TMPDIR="/tmp"))
        self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], IDS)
        self.mock_namespace()
        with patch.dict(os.environ, child_env, clear=True):
            wln_device._start(self.launch.call_args.args[0][11:])
        self.bind.assert_any_call(self.path, "/dev/davinci3", False)
        self.bind.assert_any_call(self.path, "/dev/davinci7", False)
        self.assertNotIn("/dev/davinci11", str(self.bind.call_args_list))
        self.execute.assert_called_once_with(PYTHON, [PYTHON, WORKER, "--output", OUTPUT])

    def test_subset_rejects_spoofed_env_devs_runner_or_mounts(self):
        self.mock(patch.object(sandbox, "_DEVELOPER_RUNNERS", (Path(WORKER),)))
        self.mock(patch.object(Path, "exists", return_value=True))
        ids = ("3", "7")
        for requested in (None, (), ("3", "3"), ("7", "3"), ("0",), tuple(IDS.split(","))):
            with self.subTest(requested=requested), self.assertRaises(ValueError):
                wln_device.run(training_argv("3,7", WORKER), devices=requested)
        for mounted in ("3", "3,7,9", "3,7,7", "3,7,12"):
            with self.subTest(mounted=mounted), self.assertRaises(ValueError):
                wln_device.run(training_argv(mounted, WORKER), devices=ids)
        with self.assertRaises(ValueError):
            wln_device.run(training_argv("3,7", WORKER), devices=ids, env={"ASCEND_RT_VISIBLE_DEVICES": IDS})
        with self.assertRaises(ValueError):
            wln_device.run(training_argv("3,7", "/data/work/npu_worker.py"), devices=ids)
        with patch.object(Path, "exists", return_value=False), self.assertRaisesRegex(RuntimeError, "设备节点"):
            wln_device.run(training_argv("3,7", WORKER), devices=ids)
        self.launch.assert_not_called()

    def test_rejects_unknown_mounts_wrong_entrypoint_and_unsafe_locations(self):
        for index, value in ((1, "--invalid"), (-4, "/bin/sh"), (-3, "/data/another.py"), (-6, "/usr/bin")):
            argv = training_argv()
            argv[index] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                wln_device.run(argv)
        for op, source, target in (("--ro-bind", "/", "/"), ("--ro-bind", "/tmp/x", "/tmp/x"),
                                   ("--ro-bind", "/data/a", "/data/b"),
                                   ("--bind", "/data/b", "/data/b"),
                                   ("--ro-bind", "/data/cli-login", "/data/cli-login"),
                                   ("--ro-bind", "/dev", "/dev"),
                                   ("--dev-bind", "/dev/davinci0", "/dev/davinci0")):
            argv = training_argv()
            i = argv.index("--chdir")
            argv[i:i] = [op, source, target]
            with self.subTest(source=source), self.assertRaises(ValueError):
                wln_device.run(argv)
        self.uid.return_value = 1000
        with self.assertRaises(RuntimeError):
            wln_device.run(training_argv())
        self.launch.assert_not_called()

    def test_timeout_propagates_without_retry(self):
        self.launch.side_effect = subprocess.TimeoutExpired("unshare", 5)
        with self.assertRaises(subprocess.TimeoutExpired):
            wln_device.run(training_argv(), timeout=5)
        self.launch.assert_called_once()

    def mock_namespace(self):
        self.mock(patch.object(os, "getpid", return_value=1))
        self.mock(patch.object(os, "chdir"))
        self.mock(patch.object(os, "chroot", create=True))
        self.execute = self.mock(patch.object(os, "execv"))
        self.seccomp = self.mock(patch.object(wln_device, "_seccomp"))
        self.mock(patch.object(wln_device, "_mount"))
        self.bind = self.mock(patch.object(wln_device, "_bind"))
        self.copy = self.mock(patch.object(wln_device.shutil, "copytree"))
        self.path = self.mock(patch.object(wln_device, "Path")).return_value
        self.path.is_symlink.return_value = False

    def test_child_fresh_cache_and_seccomp_before_exec(self):
        self.mock_namespace()
        wln_device._start(training_argv()[1:])
        self.copy.assert_not_called()
        self.bind.assert_any_call(self.path, CWD, True)
        self.bind.assert_any_call(self.path, OUTPUT, False)
        self.seccomp.assert_called_once()
        self.execute.assert_called_once_with(PYTHON, [PYTHON, SCRIPT, "--output", OUTPUT])
        self.assertNotIn("HYPER_PARALLEL_COLLECTIVE_COMPILE", os.environ)
        self.execute.reset_mock()
        self.seccomp.side_effect = RuntimeError("seccomp_load")
        os.environ["RSI_TORCH_EXTENSIONS_SEED"] = "/data/cache/ops"
        with self.assertRaisesRegex(RuntimeError, "seccomp_load"):
            wln_device._start(training_argv()[1:])
        self.copy.assert_called_once_with(self.path, self.path / "tmp/torch_extensions")
        self.assertNotIn("RSI_TORCH_EXTENSIONS_SEED", os.environ)
        self.execute.assert_not_called()

    def test_child_rejects_symlinks_in_seed(self):
        self.mock_namespace()
        os.environ["RSI_TORCH_EXTENSIONS_SEED"] = "/data/cache/ops"
        self.path.is_symlink.return_value = True
        with self.assertRaises(ValueError):
            wln_device._start(training_argv()[1:])
        self.copy.assert_not_called()
        self.execute.assert_not_called()
