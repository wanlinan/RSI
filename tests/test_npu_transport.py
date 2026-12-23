"""Offline checks for deployment scope, shared device checks and task lifecycle."""
import io
import json
import os
import subprocess
import sys
import tarfile
from hashlib import sha256
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import time
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu.experiment import _remaining
from graph_rsi.backends.npu import guard as npu_guard, transport as link
from graph_rsi.experiment.session import _exclusive


IDS = list(range(8))
SPEC = dict(host="ascend-test", container="train", recipe="/data/project", run="a" * 32, devices="0,1,2,3,4,5,6,7")


class NpuConnectionTest(TestCase):
    def test_quiet_interval_restarts_on_busy_or_disconnect(self):
        now = [0.]
        readings = [b"free", b"free", b"busy", b"free", link.Disconnected(), *([b"free"] * 5)]
        with (patch.object(link.time, "time", side_effect=lambda: now[0]),
              patch.object(link.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)),
              patch.object(link, "_ssh", side_effect=readings) as ssh,
              patch.object(npu_guard, "available", side_effect=lambda v, ids: ids == IDS and v == "free")):
            self.assertTrue(link.wait_idle(SPEC, 200, 500))
            self.assertEqual(now[0], 135.)
            self.assertEqual(ssh.call_count, 10)
            self.assertTrue(all(c.args[0] == "npu-smi info" for c in ssh.call_args_list))

    def test_quiet_interval_respects_campaign_deadline(self):
        now = [0.]
        with (patch.object(link.time, "time", side_effect=lambda: now[0]),
              patch.object(link.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)),
              patch.object(link, "_ssh", return_value=b"free") as ssh,
              patch.object(npu_guard, "available", return_value=True)):
            self.assertTrue(link.wait_idle(SPEC, 0, 3))
            ssh.assert_not_called()
            self.assertFalse(link.wait_idle(SPEC, 3600, 32))
            self.assertEqual(now[0], 32.)

    def test_smi_column_layout_and_unavailable_devices(self):
        table = "\n".join(f"| {i//2}  Ascend910 | OK | 123.0  38   0 / 0 |\n"
                          f"| {i%2}   {i} | 0000:9F:00.0 | 0   0 / 0  2903 / 65536 |"
                          for i in range(16))
        self.assertTrue(npu_guard.available(table, IDS))
        self.assertFalse(npu_guard.available(table, IDS[1:]))
        self.assertFalse(npu_guard.available(table, [1] * 8))
        self.assertFalse(npu_guard.available(table, [*IDS[1:], 17]))
        for before, after in [("2903", "8192"), ("OK", "Warning"), ("0   0 /", "1   0 /"),
                              ("0000:9F:00.0", "invalid")]:
            self.assertFalse(npu_guard.available(table.replace(before, after, 1), IDS))
        active = "\n| 1   1 | 12578 | python | 50 |\n"
        self.assertFalse(npu_guard.available(table + active, IDS))
        self.assertTrue(npu_guard.available(table + active, list(range(8, 16))))
        self.assertFalse(npu_guard.available(table + "\n| 9   1 | 12578 | python | 50 |\n", IDS))

    @patch("graph_rsi.backends.npu.transport.time.sleep")
    def test_retry_poll_same_token_never_restart(self, sleep):
        with patch.object(link, "_ssh", side_effect=[link.Disconnected(), b'{"pending":true}']) as ssh:
            self.assertTrue(link.rpc(SPEC, "poll", token="a" * 32)["pending"])
            self.assertEqual(ssh.call_args_list[0], ssh.call_args_list[1])
        with patch.object(link, "_ssh", side_effect=link.Disconnected()) as ssh:
            with self.assertRaises(link.Disconnected):
                link.rpc(SPEC, "start", token="a" * 32, request={})
            ssh.assert_called_once()
        sleep.assert_called_once()

    def test_no_command_or_path_from_model(self):
        for field, value in [("recipe", "/foo; bar"), ("recipe", "relative"), ("recipe", "/../x"),
                             ("host", "-option"), ("container", "unexpected arg"), ("devices", "0,1,2,3,4,5,6,7;echo"),
                             ("devices", "1,1,2,3,4,5,6,7"), ("run", "../../dir")]:
            with patch.object(link, "_ssh") as ssh, self.assertRaises(ValueError):
                link.rpc(SPEC | {field: value}, "inspect")
            ssh.assert_not_called()
        with patch.object(link, "_ssh", return_value=b'{"ready":true}') as ssh:
            query = "$(example)"
            self.assertTrue(link.rpc(SPEC, "inspect", query=query)["ready"])
            script, payload = ssh.call_args.args
            self.assertNotIn(query, script)
            self.assertEqual(json.loads(payload)["query"], query)

    def test_os_lock_and_absolute_deadline(self):
        with TemporaryDirectory() as tmp:
            with _exclusive(Path(tmp)):
                with self.assertRaises(ValueError), _exclusive(Path(tmp)):
                    pass
            with _exclusive(Path(tmp)):
                self.assertEqual(_remaining(None, 123), 123)
                self.assertLessEqual(_remaining(time.time() + 3, 600), 3)
                for limit in (0, float("nan"), float("inf")):
                    with self.assertRaises(TimeoutError):
                        _remaining(limit, 100)


class DeploymentLayoutTest(TestCase):
    def _run(self, directory, *args, stdin=b""):
        # Match the isolated working directory on the device. -S also excludes
        # editable-install .pth files that could mask missing bundled modules.
        env = {k: v for k, v in os.environ.items() if k.upper() not in {"PYTHONPATH", "HP_ROOT"}}
        result = subprocess.run([sys.executable, "-B", "-E", "-S", *args], env=env,
                                cwd=directory, input=stdin, capture_output=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr.decode(errors="replace"))
        return result.stdout

    def test_deployment_seal_and_module_entry_points(self):
        with patch.object(link, "_ssh", side_effect=[b"", b"{}"]) as ssh:
            link.deploy(SPEC, defer_idle=True)
        bundle, init = ssh.call_args_list
        self.assertIn("-m graph_rsi.backends.npu.remote", init.args[0])
        request = json.loads(init.args[1])
        self.assertEqual(request["action"], "init")
        expected = request["sources"]
        repository = Path(__file__).resolve().parents[1]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            observed = {}
            with tarfile.open(fileobj=io.BytesIO(bundle.args[1]), mode="r:gz") as archive:
                for item in archive:
                    rel = PurePosixPath(item.name)
                    self.assertTrue(item.isfile() and rel.parts[0] == "graph_rsi" and rel.suffix == ".py")
                    self.assertNotIn(item.name, observed)
                    self.assertNotIn("..", rel.parts)
                    self.assertNotIn("\\", item.name)
                    data = archive.extractfile(item).read()
                    self.assertEqual(data, (repository / rel).read_bytes())
                    observed[item.name] = sha256(data).hexdigest()
                    target = folder / rel
                    target.parent.mkdir(exist_ok=True, parents=True)
                    target.write_bytes(data)
            self.assertEqual(observed, expected)
            for name in ("remote", "job", "worker", "pass_worker", "compare_worker", "experiment", "verify",
                         "screen_worker", "affinity_worker", "paired_preflight"):
                self.assertIn(f"graph_rsi/backends/npu/{name}.py", observed)
            if sys.platform == "win32":
                # Linux-only import. A read-only poll never locks or starts devices.
                (folder / "fcntl.py").write_text("", encoding="utf8")
            seal = self._run(folder, "-c", """
import json, sys
from graph_rsi.backends.npu import remote, job, worker, experiment, verify
from graph_rsi.experiment import judge
assert "graph_rsi.main" not in sys.modules
from graph_rsi.backends.npu import pass_worker, compare_worker, screen_worker, affinity_worker, paired_preflight
print(json.dumps(remote._seal()))
""")
            self.assertEqual(json.loads(seal), expected)
            poll = json.dumps(dict(action="poll", token="b" * 32)).encode()
            self.assertEqual(json.loads(self._run(folder, "-m", "graph_rsi.backends.npu.remote", stdin=poll)),
                             {"missing": True})
            for name, flag in (("experiment", b"--stage"), ("verify", b"--min-gain")):
                self.assertIn(flag, self._run(folder, "-m", "graph_rsi.backends.npu." + name, "--help"))
