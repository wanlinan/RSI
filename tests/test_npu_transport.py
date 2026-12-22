"""Offline checks for deployment scope, shared device checks and task lifecycle."""
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import time
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu.experiment import _remaining
from graph_rsi.backends.npu import guard as npu_guard, transport as link
from graph_rsi.experiment.source import sha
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

    def test_deploy_excludes_run_history_profile_and_old_passes(self):
        with patch.object(link, "_ssh") as ssh, patch.object(link, "rpc") as rpc:
            link.deploy(SPEC)
            archive = ssh.call_args.args[1]
            digests = rpc.call_args.kwargs["sources"]
            with tarfile.open(fileobj=io.BytesIO(archive)) as bundle:
                for item in bundle:
                    self.assertTrue(item.name.endswith(".py"))
                    self.assertTrue(item.name.startswith(("graph_rsi/", "examples/hyperinfrarsi/dsv41/")))
                    self.assertEqual(sha(bundle.extractfile(item).read()), digests[item.name])
                    self.assertNotIn("spread_zero", item.name)
                    self.assertNotIn("gather.py", item.name)
                    self.assertNotIn("runs/", item.name)
            self.assertIn("graph_rsi/npu_remote.py", digests)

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
