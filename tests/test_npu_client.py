"""Exercise the standalone client and worker without hardware or a controller."""

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_rsi import npu_client, npu_worker


class NpuClientTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.requests = self.root / "requests"
        self.replies = self.root / "replies"
        self.requests.mkdir()
        self.replies.mkdir()
        mounts = patch.multiple(npu_client, REQUESTS=self.requests, REPLIES=self.replies)
        mounts.start()
        self.addCleanup(mounts.stop)

    def test_publish_and_reply(self):
        argv = ["bash", "-c", 'echo "$RSI_OUTPUT" && echo 测试']

        def reply(_):
            [path] = self.requests.iterdir()
            self.assertRegex(path.name, r"^[a-f0-9]{32}\.json$")
            self.assertEqual(json.loads(path.read_bytes()),
                             dict(base=True, timeout=42, argv=argv, script=""))
            result = dict(returncode=7, message="训练日志", directory="/out/1")
            (self.replies / path.name).write_text(json.dumps(result), encoding="utf-8")

        with (patch.object(npu_client.time, "sleep", side_effect=reply),
              patch("os.replace", wraps=os.replace) as replace,
              patch("sys.stdout", new_callable=io.StringIO) as output):
            self.assertEqual(npu_client.main(["--base", "--timeout", "42", *argv]), 7)
        replace.assert_called_once()
        self.assertIn("训练日志", output.getvalue())
        self.assertIn("/out/1", output.getvalue())

    def test_script_stdin_and_direct_argv(self):
        source = "print('实验')\n"
        local = self.root / "local.py"
        local.write_text(source, encoding="utf-8")
        args = ["--base", "--timeout", "5", "a b", ""]
        for prefix in (["--script", str(local)], ["python", "-"]):
            with self.subTest(prefix=prefix), patch("sys.stdin", io.StringIO(source)):
                self.assertEqual(json.loads(npu_client.request(prefix + args)),
                                 dict(base=False, timeout=0, argv=args, script=source))
        argv = ["torchrun", "--nproc-per-node=8", "train.py", "--script", "a.py"]
        self.assertEqual(json.loads(npu_client.request(argv))["argv"], argv)

    def test_check_subcommand(self):
        recipe = self.root / "small.yaml"
        recipe.write_text("training: {max_steps: 12}\n")
        change = self.root / "change.patch"
        change.write_bytes(b"diff --git a/x.py b/x.py\n+code\r\n")
        options = ["--recipe", str(recipe), "--warmup", "5", "--timeout", "90", "--check"]
        expected = dict(base=False, timeout=90, argv=["--check"], script="",
                        recipe=recipe.read_text(), warmup=5)
        self.assertEqual(json.loads(npu_client.request(options)), expected)
        self.assertEqual(json.loads(npu_client.request(["--patch", str(change), *options])),
                         dict(expected, patch=change.read_bytes().decode()))
        for args in (["--check"], ["--recipe", str(recipe), "--check"], ["--warmup", "1", "--check"],
                     [*options, "--base"], [*options, "ls"], [*options, "--script", "foo"],
                     [*options, "--warmup", "-1"], ["--warmup", "1", "true"],
                     ["--base", "--patch", str(change), "true"]):
            with self.subTest(args=args), patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit):
                npu_client.request(args)

    def test_private_attachments_do_not_become_host_paths(self):
        from graph_rsi.npu import _read

        recipe = self.root / "profile.yaml"
        recipe.write_text("profiler: {enable: true}\n")
        change = self.root / "variant.patch"
        change.write_text("+" + "a" * 100000)
        msg = self.root / "request.json"
        msg.write_bytes(npu_client.request(["--recipe", str(recipe), "--patch", str(change), "env"]))
        request = _read(msg, 900)
        self.assertEqual(request["recipe"], recipe.read_text())
        self.assertEqual(request["patch"], change.read_text())
        self.assertNotIn(str(self.root), str(request))
        for invalid in (dict(base=True), dict(recipe=12), dict(unknown="path"),
                        dict(argv=["--check"]), dict(argv=["--check"], warmup=True)):
            msg.write_text(json.dumps({**request, **invalid}))
            with self.assertRaises(ValueError):
                _read(msg, 900)

    def test_invalid_requests_are_not_published(self):
        cases = [([], ""), (["--script"], ""), (["--timeout", "-1", "ls"], ""),
                 (["echo", "a\0b"], ""), (["python", "-"], "\0"), (["python", "-"], ""),
                 (["python", "-"], "测" * 32768), (["echo", "a" * 98304], "")]
        for argv, source in cases:
            with (self.subTest(argv=argv[:1]), patch("sys.stdin", io.StringIO(source)),
                  patch("sys.stderr", io.StringIO()), self.assertRaises(SystemExit) as error):
                npu_client.main(argv)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(list(self.requests.iterdir()))

    def test_timeout_when_controller_is_unavailable(self):
        with (patch.dict(os.environ, RSI_NPU_TIMEOUT="5"),
              patch.object(npu_client.time, "monotonic", side_effect=[0, 1, 66]),
              patch.object(npu_client.time, "sleep"), patch("sys.stderr", io.StringIO())):
            self.assertEqual(npu_client.main(["ls"]), 124)

    def test_worker_runs_python_with_isolated_environment(self):
        script = """import json, os, sys
print(json.dumps([sys.argv, os.environ['RSI_RECIPE'], os.environ['RSI_OUTPUT'],
                  os.environ['PYTHONPATH'], sys.dont_write_bytecode,
                  os.getenv('CODEX_HOME'), os.getenv('OPENAI_API_KEY')]))
"""
        args = ["--steps", "3", "a b", ""]
        with patch("sys.stdin", io.StringIO(script)):
            data = npu_client.request(["python", "-", *args]).decode("utf-8")
        recipe = str(self.root / "recipe.yaml")
        output = str(self.root)
        env = dict(os.environ, PYTHONPATH="extra", CODEX_HOME="private", OPENAI_API_KEY="private")
        result = subprocess.run([sys.executable, "-I", npu_worker.__file__, recipe, output, data],
                                cwd=self.root, env=env, capture_output=True, timeout=10)
        self.assertEqual(result.returncode, 0, result.stderr)
        probe = self.root / "probe.py"
        self.assertEqual(probe.read_text(encoding="utf-8"), script)
        self.assertEqual(json.loads(result.stdout), [[str(probe), *args], recipe, output,
                                                    output + os.pathsep + "extra", True, None, None])

    def test_worker_executes_argv_without_an_extra_shell(self):
        argv = ["torchrun", "train.py", "a b", "$HOME", ";"]
        data = npu_client.request(argv).decode("utf-8")
        with (patch("sys.argv", ["worker", "recipe", str(self.root), data]),
              patch.dict(os.environ, clear=True), patch("os.execvp") as execute):
            npu_worker.main()
            self.assertEqual(os.environ["PYTHONPATH"], os.getcwd())
        execute.assert_called_once_with("torchrun", argv)
        self.assertFalse((self.root / "probe.py").exists())
