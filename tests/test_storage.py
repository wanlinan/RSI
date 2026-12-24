"""Round reports are replaceable. Only the original ledger drives recovery."""
import os
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from graph_rsi.experiment import rounds, session, storage
from graph_rsi.experiment.records import load, save, sha
from graph_rsi.tools.graph.review import pack

PASS = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
KERNEL = ("import torch\r\ntargets = ('relu_default',)\r\ndef kernel(x):\r\n"
          "    return torch.ops.aten.clamp_min.default(x, 0)\r\n")


class StorageTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.run = self.base / "trial"
        self.out = storage.create(self.run)
        device = dict(scope="scope", identity=dict(resources=["config"]))
        save(self.out / "mission.json", dict(device=device, memory=str(self.base / "memory"),
                                             continuous=dict(inherited="")))
        self.events = [dict(stage="baseline", id="b", decision="ok", sha256="", metrics=dict(step_ms=100))]
        self.state = dict(events=self.events, closed=False, pending=None)

    def submit(self, key, layers, **kw):
        raw = pack(layers)
        (self.out / (key + ".py")).write_bytes(raw)
        return dict(stage="preflight", id=key, sha256=sha(raw), **kw)

    def publish(self):
        save(self.out / "campaign.json", self.state)
        rounds.export(self.run, self.state, strict=True)
        return load(self.run / "rounds.json")

    def test_create_and_discover_both_formats(self):
        fresh = self.base / "new"
        args = Namespace(recipe="/training", devices="0,1,2,3,4,5,6,7", npu="npu", container="job",
                         patience=None, direction_limit=None, min_gain=None, max_rounds=None, budget_s=None,
                         wait_devices_s=None, measured_trials=None, target_speedup=None, profile_run=None,
                         executor="local", memory=None, profile_memory=True, profile_candidates=True,
                         autonomous=True, workspace=self.base / "development")
        with patch.object(session.npu_transport, "bind", return_value={"scope": "a"*64}):
            out, spec = session.prepare(args, fresh)
        self.assertEqual(out, fresh / ".controller")
        self.assertEqual(spec["memory"], str(self.base / "device-memory"))
        self.assertEqual(session.DeviceTools(fresh).out, out)
        self.assertEqual(storage.workspace(out), self.base / "workspaces" / "new")
        legacy = self.base / "old"
        legacy.mkdir()
        save(legacy / "campaign.json", {})
        self.assertEqual(storage.ledger(legacy), legacy)
        self.assertEqual(set(storage.siblings(self.out, "campaign.json")),
                         {legacy / "campaign.json", out / "campaign.json"})
        save(fresh / "mission.json", {})
        with self.assertRaises(ValueError):
            storage.ledger(fresh)

    def test_resume_uses_private_snapshot_not_public_report(self):
        trial = self.submit("t01", [PASS])
        self.state["pending"] = trial
        old = self.publish()
        self.assertIsNone(old["best"])
        self.assertFalse(list(self.out.glob("round-*.py")))
        self.assertEqual(load(self.out / "rounds.json")["rounds"][0]["layer_source"], "t01.py")
        row, = old["rounds"]
        self.assertEqual(row["decision"], "pending")
        source = self.run / row["source"]
        source.write_bytes(b"edited")
        (self.run / row["result"]).unlink()
        save(self.run / "rounds.json", {"best": "forged"})
        tools = session.DeviceTools(self.run)
        with patch.object(tools, "_rpc", side_effect=AssertionError("unexpected launch")):
            tools.index_rounds()
        self.assertEqual(load(tools.path), self.state)
        self.assertEqual(load(self.run / "rounds.json"), old)
        self.assertEqual(source.read_bytes(), PASS.encode())
        self.assertEqual(load(self.run / row["result"])["decision"], "pending")
        self.state["pending"] = None
        self.events.append(dict(trial, decision="keep"))
        self.assertIsNone(self.publish()["best"])
        windows = [dict(control=dict(step_ms=1692.054062), candidate=dict(step_ms=1599.17534575),
                        gain=0.0548911044), dict(control_ms=1688.24470175, candidate_ms=1601.88159075)]
        self.events.append(dict(stage="verify", id="t02", sha256=trial["sha256"], decision="accepted",
                                metrics=dict(gain=.005, windows=windows)))
        published = self.publish()
        self.assertEqual(published["best"], "rounds/001")
        self.assertNotIn("windows", published["rounds"][0]["verify"])
        self.assertEqual(load(self.run / row["result"])["verify"]["windows"], windows)
        report = (self.run / row["report"]).read_text(encoding="utf8")
        for value in ("1692.054", "1599.175", "1688.245", "1601.882", "+5.489%"):
            self.assertIn(value, report)
        if os.name == "posix":
            self.assertEqual((self.run / "best").resolve(), source.parent)
        (self.out / "t01.py").write_bytes(b"corrupt")
        with self.assertRaises(ValueError):
            self.publish()

    def test_restore_not_counted_and_rejection_cannot_advance_best(self):
        base = self.submit("t01", [PASS], restore=True, decision="keep")
        child = self.submit("t02", [PASS, KERNEL], parent=base["sha256"], decision="keep")
        self.events.extend([base, child, dict(stage="verify", id="t03", sha256=child["sha256"],
                                              parent=base["sha256"], decision="rejected")])
        result = self.publish()
        self.assertEqual(result["best"], "inherited")
        row, = result["rounds"]
        self.assertEqual(row["round"], 1)
        self.assertEqual((self.run / row["layer_source"]).read_bytes(), KERNEL.encode())
        self.assertEqual((self.run / row["parent_source"]).read_bytes(), PASS.encode())
        self.assertEqual((self.run / row["source"]).read_bytes(), pack([PASS, KERNEL]))
        self.assertEqual(row["decision"], "rejected")
        self.assertEqual(row["verify"]["receipt"], ".controller/t03.json")

    def test_resume_pending_polls_same_token_once_even_after_report_failure(self):
        self.state["pending"] = self.submit("t01", [PASS], token="original")
        self.publish()
        tools = session.DeviceTools(self.run)
        result = dict(decision="discard", metrics=dict(gain=-.01))
        with patch.object(tools, "_rpc", return_value=dict(result=result)) as rpc, \
                patch.object(tools, "_status", return_value={}), \
                patch("graph_rsi.experiment.publication.render", side_effect=OSError("full")), \
                patch("sys.stderr"):
            tools.call("wait", {})
            tools.call("wait", {})
            rpc.assert_called_once_with("poll", token="original")
        session.DeviceTools(self.run).index_rounds()
        state = load(tools.path)
        self.assertIsNone(state["pending"])
        self.assertEqual(state["events"][-1], load(self.out / "t01.json"))
        row, = load(self.run / "rounds.json")["rounds"]
        self.assertEqual(row["decision"], "discard")

    def test_legacy_publish_does_not_rewrite_index_or_layers(self):
        legacy = self.base / "legacy"
        legacy.mkdir()
        self.out = legacy
        save(legacy / "mission.json", dict(device={}))
        save(legacy / "rounds.json", {"old": True})
        self.events.append(self.submit("t01", [PASS], decision="discard"))
        before = {f.name: f.read_bytes() for f in legacy.iterdir()}
        target = self.base / "report"
        target.mkdir()
        rounds.export(legacy, self.state, publish=target)
        self.assertEqual({f.name: f.read_bytes() for f in legacy.iterdir()}, before)
        self.assertEqual(load(target / "rounds.json")["rounds"][0]["decision"], "discard")

    @unittest.skipUnless(os.name == "posix", "directory symlink permissions")
    def test_never_follow_redirected_report_directory(self):
        other = self.base / "outside"
        other.mkdir()
        (self.run / "rounds").symlink_to(other)
        with self.assertRaises(ValueError):
            self.publish()
        self.assertFalse(list(other.iterdir()))
        self.assertEqual(load(self.out / "campaign.json"), self.state)
        self.assertTrue((self.out / "rounds.json").is_file())
