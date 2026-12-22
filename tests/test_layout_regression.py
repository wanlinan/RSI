"""Offline checks for the self-contained NPU bundle and the DSV4.1 contract."""
from hashlib import sha256
import io
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import experiment, transport, verify
from graph_rsi.experiment import judge
from graph_rsi.main import DEFAULT


SPEC = dict(host="test", container="fixture", recipe="/recipe", run="a" * 32, devices="0,1,2,3,4,5,6,7")
WINDOWS = (("A1", "B1", "B2", "A2"), ("A3", "B3", "B4", "A4"))
CONTRACT = dict(world_size=8, tp_size=2, steps=30, warmup=8, atol=1e-5, rtol=1e-4,
                memory_slack=.03, memory_mib=1024., min_gain=.02)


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
        with patch.object(transport, "_ssh", side_effect=[b"", b"{}"]) as ssh:
            transport.deploy(SPEC, defer_idle=True)
        bundle, init = ssh.call_args_list
        self.assertIn("-m graph_rsi.npu_remote", init.args[0])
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
            self.assertIn("graph_rsi/npu_remote.py", observed)
            for name in ("remote", "job", "worker", "pass_worker", "compare_worker", "experiment", "verify"):
                self.assertIn(f"graph_rsi/backends/npu/{name}.py", observed)
            if sys.platform == "win32":
                # Linux-only import. A read-only poll never locks or starts devices.
                (folder / "fcntl.py").write_text("", encoding="utf8")
            seal = self._run(folder, "-c", """
import json, sys
from graph_rsi.backends.npu import remote, job, worker, experiment, verify
from graph_rsi.experiment import judge
assert "graph_rsi.legacy.policy" not in sys.modules
assert "graph_rsi.main" not in sys.modules
from graph_rsi.backends.npu import pass_worker, compare_worker
print(json.dumps(remote._seal()))
""")
            self.assertEqual(json.loads(seal), expected)
            poll = json.dumps(dict(action="poll", token="b" * 32)).encode()
            self.assertEqual(json.loads(self._run(folder, "-m", "graph_rsi.npu_remote", stdin=poll)),
                             {"missing": True})
            for name, flag in (("experiment", b"--stage"), ("verify", b"--pass-py")):
                self.assertIn(flag, self._run(folder, "-m", "graph_rsi.backends.npu." + name, "--help"))


class VerificationLayoutTest(TestCase):
    def test_original_contract_and_stage_order(self):
        self.assertEqual(verify.CONTRACT, CONTRACT)
        self.assertEqual(DEFAULT, dict(CONTRACT, candidates=8, timeout_s=1800, budget_s=14400))
        self.assertEqual(verify.WINDOWS, WINDOWS)
        self.assertEqual(experiment.ORDER, sum(WINDOWS, ()))
        self.assertEqual(judge.MIB, 1024 ** 2)

    def test_both_windows_must_clear_the_stricter_gate(self):
        def record(ms):
            return dict(step_ms=ms, total_ms=ms * 30, tokens_per_s=10000 / ms, compile_ms=1.,
                        allocated=[10000 * judge.MIB] * 8, reserved=[12000 * judge.MIB] * 8,
                        max_error=dict(loss=0., grad_norm=0., sample=0.))

        stats = {name: record(100 if name[0] == "A" else 96) for name in experiment.ORDER}

        def read(directory, *_args, **_kwargs):
            return "same config", [], stats[directory.name]

        with TemporaryDirectory() as tmp, patch.object(verify, "_read", side_effect=read):
            root = Path(tmp)
            source = root / "identity.py"
            source.write_bytes(b"# only hashed\n")
            self.assertEqual(verify.verify(root, source)["status"], "accepted")
            stats["B3"] = stats["B4"] = record(98)
            result = verify.verify(root, source)
            self.assertEqual(result["status"], "rejected")
            self.assertEqual([w["accepted"] for w in result["windows"]], [True, False])
            self.assertIn("steady_gain", result["windows"][1]["reasons"])
            stats["A4"] = record(105)
            result = verify.verify(root, source)
            self.assertAlmostEqual(result["gate"], .05)
            self.assertIn("steady_gain", result["windows"][0]["reasons"])
            stats["A4"], stats["B3"], stats["B4"] = record(100), record(96), record(96)
            stats["B4"]["reserved"][7] += 400 * judge.MIB
            self.assertIn("B4_memory", verify.verify(root, source)["windows"][1]["reasons"])
            stats["B4"] = record(96)
            stats["B4"]["total_ms"] = 3120
            self.assertIn("total_gain", verify.verify(root, source)["windows"][1]["reasons"])
