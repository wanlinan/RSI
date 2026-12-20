"""Offline checks for deployment scope, shared device checks and task lifecycle."""
import io
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import time
from unittest import TestCase
from unittest.mock import patch

from examples.hyperinfrarsi.dsv41.experiment import _remaining
from graph_rsi import npu_guard, npu_transport as link
from graph_rsi.infra.source import sha
from graph_rsi.npu_lead import _exclusive


IDS = list(range(8))
SPEC = dict(host="ascend-test", container="train", recipe="/data/project", run="a" * 32, devices="0,1,2,3,4,5,6,7")


class NpuConnectionTest(TestCase):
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
