"""Local transport regression. No account, SSH host, training stack or device needed."""
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.backends.npu import transport


DEVICES = "0,1,2,3,4,5,6,7"
SPEC = dict(executor="local", recipe="/recipe", devices=DEVICES,
            host="fixture", container="train", run="a" * 32)


class LocalTransportTest(TestCase):
    def test_same_device_binding_preserves_memory_scope(self):
        args = ("/recipe", DEVICES, "fixture", "train")
        with patch.object(transport, "deploy", return_value=dict(hp="x", devices=DEVICES)):
            old = transport.bind(*args)
            local = transport.bind(*args, executor="local")
            changed = transport.bind(*args[:3], "another", executor="local")
        self.assertEqual(local["executor"], "local")
        self.assertEqual(local["scope"], old["scope"])
        self.assertNotEqual(local["scope"], changed["scope"])

    def test_invalid_binding_never_falls_back_to_ssh(self):
        with patch.object(transport, "_ssh") as ssh, patch.object(transport.local, "run") as local:
            for change in (dict(executor="other"), dict(recipe="../recipe"), dict(run="../../dir"),
                           dict(devices="0,0,2,3,4,5,6,7")):
                with self.subTest(change=change), self.assertRaises(ValueError):
                    transport.rpc(SPEC | change, "poll", token="b" * 32)
            ssh.assert_not_called()
            local.assert_not_called()

    def test_start_timeout_does_not_repeat_or_relocate_request(self):
        with (patch.object(transport, "_ssh") as ssh,
              patch.object(transport.local, "run", side_effect=subprocess.TimeoutExpired("worker", 55)) as run):
            with self.assertRaises(transport.Disconnected):
                transport.rpc(SPEC, "start", token="b" * 32, request={})
            run.assert_called_once()
            ssh.assert_not_called()

    def test_device_check_uses_local_executor(self):
        table = "\n".join(f"| {i//2}  Ascend910 | OK | 123.0  38   0 / 0 |\n"
                          f"| {i%2}   {i} | 0000:9F:00.0 | 0   0 / 0  2903 / 65536 |"
                          for i in range(8))
        with (patch.object(transport, "_ssh") as ssh,
              patch.object(transport.local, "run", return_value=table.encode()) as run):
            self.assertTrue(transport.wait_idle(SPEC, 1, time.time() + 60))
            self.assertTrue(run.call_args.kwargs["smi"])
            ssh.assert_not_called()


@skipUnless(sys.platform.startswith("linux"), "uses the Linux training worker and Bash")
class LocalDeploymentTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory(dir="/tmp")
        self.addCleanup(tmp.cleanup)
        recipe = Path(tmp.name)
        self.spec = dict(SPEC, recipe=str(recipe))
        self.job = recipe / ("lead-" + SPEC["run"])
        ssh = patch.object(transport, "_ssh", side_effect=AssertionError("unexpected SSH"))
        ssh.start()
        self.addCleanup(ssh.stop)
        env = patch.dict(os.environ, OPENAI_API_KEY="fixture", GRAPH_RSI_GRAPH_API_KEY="fixture",
                         CODEX_HOME="/unused", ASCEND_RT_VISIBLE_DEVICES="15")
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("LOCAL_RANK", None)
        (recipe / "python").symlink_to(sys.executable)
        for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "data", "engram"):
            (recipe / name).touch()
        config = dict(model=dict(config_path=str(recipe), engram_assets_path=str(recipe / "engram")),
                      dataset=dict(data_path=str(recipe / "data"),
                                   model_assets=dict(tokenizer=dict(pretrained_model_name_or_path=str(recipe)))))
        (recipe / "config.yaml").write_text(json.dumps(config))
        # Probe the real Bash boundary. Recipe output, changes of directory and
        # stdin reads must not corrupt the worker's JSON channel.
        (recipe / "env.sh").write_text("""
test -z "${OPENAI_API_KEY+x}${GRAPH_RSI_GRAPH_API_KEY+x}${CODEX_HOME+x}"
if read -r input; then exit 41; fi
echo "loaded test recipe"
cd ..
export HP_ROOT="$PWD" PYTHONPATH="$PWD" PATH="$PWD:$PATH"
""")
        # Stub the training stack, keeping the real module entry point, resource
        # digests, source seal and job protocol in the child process.
        (recipe / "sitecustomize.py").write_text("""
from importlib import metadata
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from graph_rsi.backends.npu import experiment

def environment(hp):
    Path(__file__).with_name("probe.json").write_text(json.dumps(dict(cwd=os.getcwd(), pid=os.getpid())))

experiment.environment = environment
experiment.recipe = lambda settings: None
metadata.version = lambda package: "fixture"
sys.modules["yaml"] = SimpleNamespace(safe_load=json.loads)
""")
        self.identity = transport.deploy(self.spec, defer_idle=True)

    def test_frozen_deployment_and_read_only_queries(self):
        self.assertEqual(self.identity["devices"], DEVICES)
        probe = json.loads((self.job.parent / "probe.json").read_bytes())
        self.assertEqual(probe["cwd"], str(self.job))
        self.assertNotEqual(probe["pid"], os.getpid())
        self.assertEqual(len(self.identity["resources"]), 7)
        self.assertEqual(os.environ["ASCEND_RT_VISIBLE_DEVICES"], "15")
        self.assertEqual(self.job.stat().st_mode & 0o077, 0)
        binding = json.loads((self.job / "binding.json").read_bytes())
        expected = {f.relative_to(transport.ROOT).as_posix(): sha256(f.read_bytes()).hexdigest()
                    for f in (transport.ROOT / "graph_rsi").rglob("*.py")}
        self.assertEqual(binding["sources"], expected)
        with self.assertRaises(FileExistsError):
            transport.deploy(self.spec, defer_idle=True)
        profile = self.job / "job/profile"
        profile.mkdir(parents=True)
        (profile / "rank-0-graph.json").write_text('[{"name":"node1","op":"call_function"}]')
        page = transport.rpc(self.spec, "inspect", stage="profile", view="graph", offset=0, query="node1")
        self.assertEqual(page["items"][0]["name"], "node1")
        self.assertFalse(transport.rpc(self.spec, "hp_source", operation="tree")["available"])
        (self.job / "graph_rsi/extra.py").write_text("# unexpected source")
        with self.assertRaises(RuntimeError):
            transport.rpc(self.spec, "hp_source", operation="tree")

    def test_expired_queue_ticket_is_polled_without_device_access(self):
        token = "b" * 32
        self.assertEqual(transport.rpc(self.spec, "poll", token=token), {"missing": True})
        # The deadline is already past, so the worker exits before querying
        # npu-smi, locking a single card or starting a training process.
        result = transport.rpc(self.spec, "start", token=token, request=dict(wait_devices_s=1, deadline=0))
        self.assertTrue(result["started"])
        end = time.monotonic() + 20
        while time.monotonic() < end:
            reply = transport.rpc(self.spec, "poll", token=token)
            if "result" in reply:
                self.assertEqual(reply["result"], dict(decision="blocked", metrics=dict(reason="devices_busy")))
                break
            time.sleep(0.1)
        else:
            self.fail("Local worker did not finalize the expired ticket")
