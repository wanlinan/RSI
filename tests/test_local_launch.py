"""Local execution must preserve the same campaign, receipts and bank as SSH."""
import ast
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.agents import client, codex_backend
from graph_rsi.backends.npu import ascend, transport
from graph_rsi.experiment import launch
from graph_rsi.experiment.records import load
from graph_rsi.main import cli

if __package__:
    from . import test_multi_device as fixture
else:
    import test_multi_device as fixture


class LocalLaunchTest(TestCase):
    def setUp(self):
        self.f = fixture.MultiDeviceTest()
        self.addCleanup(self.f.doCleanups)
        self.f.setUp()
        platform = patch.object(launch, "sys", SimpleNamespace(platform="linux"))
        platform.start()
        self.addCleanup(platform.stop)

    def local(self, label, *extra, resume=False):
        args = ["api-multi", "--backend", "codex", "--write-pass", "--trust-python",
                "--executor", "local", "--out", str(self.f.root / label)]
        if resume:
            return cli([*args, "--resume", *extra])
        return cli([*args, "--recipe", "/recipe", "--devices", "0,1,2,3,4,5,6,7",
                    "--max-rounds", "1", "--memory", str(self.f.root / "knowledge"), *extra])

    def test_migrate_scope_keeps_best_and_negative_receipt(self):
        self.assertEqual(self.f.launch("old"), 0)
        previous = load(self.f.root / "old" / "summary.json")
        self.f.views.clear()
        self.f.proposals = [fixture.SECOND]
        self.f.results["verify"] = "rejected"
        self.assertEqual(self.local("new", "--scope-host", "test", "--scope-container", "train"), 1)
        device = load(self.f.root / "new" / "mission.json")["device"]
        self.assertEqual(device["executor"], "local")
        self.assertEqual(device["scope"], load(self.f.root / "old" / "mission.json")["device"]["scope"])
        developer = next(view for role, view in self.f.views if role == "comm")
        self.assertEqual(developer["last_layer"], [fixture.FIRST])
        self.assertEqual(developer["lessons"][0]["qualification"], "validated")
        result = load(self.f.root / "new" / "summary.json")
        self.assertEqual(result["best_sha256"], previous["best_sha256"])
        self.assertEqual(result["lessons"][0]["qualification"], "negative")
        self.assertTrue(result["history"][-1]["rolled_back"])
        with self.assertRaisesRegex(ValueError, "执行方式"):
            self.local("old", resume=True)

    def test_resume_polls_original_receipt_and_freezes_mode(self):
        self.f.drop = True
        with patch.object(launch.socket, "gethostname", return_value="node"):
            with self.assertRaisesRegex(RuntimeError, "Lost connection"):
                self.local("paused")
        device = load(self.f.root / "paused" / "mission.json")["device"]
        self.assertEqual((device["host"], device["container"]), ("node", "local"))
        transport.rpc.reset_mock()
        with self.assertRaisesRegex(ValueError, "执行方式"):
            self.f.resume("paused", "--npu", "node")
        for extra in (["--budget-s", "999"], ["--scope-host", "node", "--scope-container", "local"]):
            with self.assertRaises(ValueError):
                self.local("paused", *extra, resume=True)
        transport.rpc.assert_not_called()
        self.assertEqual(self.local("paused", resume=True), 0)
        self.assertEqual(transport.rpc.call_args_list[0].args[1], "poll")
        self.assertEqual(sum(j["stage"] == "baseline" for j in self.f.starts.values()), 1)
        transport.rpc.reset_mock()
        self.assertEqual(self.local("paused", resume=True), 0)
        transport.rpc.assert_not_called()

    def test_invalid_flags_cannot_deploy(self):
        for extra in (["--scope-host", "node"], ["--scope-container", "train"], ["--npu", "node"],
                      ["--container", "train"], ["--scope-host", "/bad", "--scope-container", "train"],
                      ["--devices", "0,0,2,3,4,5,6,7"], ["--backend", "offline"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.local("fail", *extra)
        with patch.object(launch, "sys", SimpleNamespace(platform="win32")), self.assertRaisesRegex(ValueError, "Linux"):
            self.local("fail")
        with self.assertRaisesRegex(ValueError, "仅适用于"):
            self.f.launch("fail", "--scope-host", "node", "--scope-container", "train")
        transport.deploy.assert_not_called()
        transport.rpc.assert_not_called()


class RuntimeTest(TestCase):
    def test_python_workers_only_receive_the_interpreter_library_directory(self):
        with (patch.object(client, "sys", SimpleNamespace(platform="linux")),
              patch.object(client.sysconfig, "get_config_var", return_value="/runtime/lib"),
              patch.dict("os.environ", LD_LIBRARY_PATH="/another/lib", OPENAI_API_KEY="test-only")):
            env = client.python_env()
        self.assertEqual(env["LD_LIBRARY_PATH"], "/runtime/lib")
        self.assertNotIn("OPENAI_API_KEY", env)


class CodexLaunchTest(TestCase):
    def setUp(self):
        with patch.object(codex_backend.shutil, "which", return_value="codex"):
            self.role = codex_backend.Codex("graph", None)
        self.usage = dict(responses=0, input_tokens=0, output_tokens=0)

    def decide(self):
        return self.role.decide("test", [], "{}", dict(description="test", inputSchema={}), self.usage)

    def test_cli_compatibility_keeps_isolation_and_only_retries_argument_error(self):
        def run(cmd, **kwargs):
            self.assertEqual(cmd[cmd.index("--sandbox") + 1], "read-only")
            self.assertIn("--ignore-user-config", cmd)
            self.assertIn("--ephemeral", cmd)
            self.assertNotIn("OPENAI_API_KEY", kwargs["env"])
            if "--no-subagents" in cmd:
                return SimpleNamespace(returncode=2, stdout=b"", stderr=b"unexpected argument '--no-subagents'")
            self.assertEqual(cmd[-3:], ["--disable", "multi_agent", "-"])
            Path(cmd[cmd.index("--output-last-message") + 1]).write_bytes(b'{"action":"stop"}')
            return SimpleNamespace(returncode=0, stdout=b'{"type":"turn.completed","usage":{"input_tokens":10}}')

        with patch.dict("os.environ", OPENAI_API_KEY="test-only"), patch("subprocess.run", side_effect=run) as call:
            self.assertEqual(self.decide(), {"action": "stop"})
            self.assertEqual(self.decide(), {"action": "stop"})
            self.assertEqual((call.call_count, self.usage["responses"], self.usage["input_tokens"]), (3, 2, 20))

    def test_started_turn_or_login_error_is_not_replayed(self):
        for result in (SimpleNamespace(returncode=2, stderr=b"unexpected argument '--no-subagents'", stdout=b"{}"),
                       SimpleNamespace(returncode=1, stderr=b"workspace routing discovery failed", stdout=b"")):
            with patch("subprocess.run", return_value=result) as call, self.assertRaises(RuntimeError):
                self.decide()
            call.assert_called_once()

    def test_preflight_can_import_the_packaged_training_worker(self):
        # The device probe runs in a fresh interpreter. Check its embedded imports,
        # even on CI hosts without torch_npu or HyperParallel.
        imports = [n for n in ast.parse(ascend._CHECK).body if isinstance(n, ast.ImportFrom)
                   and n.module.startswith("graph_rsi")]
        namespace = {}
        exec(compile(ast.Module(body=imports, type_ignores=[]), "<preflight>", "exec"), namespace)
        self.assertTrue(callable(namespace["worker"].main))
