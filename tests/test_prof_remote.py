"""Idle checks and profile evidence isolation without starting a remote job."""
from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save


class ProfileRemoteTest(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        if sys.platform == "win32":
            stack.enter_context(patch.dict(sys.modules, {"fcntl": Mock()}))
        self.remote = importlib.import_module("graph_rsi.backends.npu.remote")
        base = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.here = base / ("lead-" + "b" * 32)
        self.ticket = self.here / "tickets" / ("a" * 32)
        self.ticket.mkdir(parents=True)
        stack.enter_context(patch.multiple(self.remote, ROOT=self.here / "job", HERE=self.here, RECIPE=base))
        save(self.here / "binding.json", dict(identity={"config": "fixed"}))

    def test_queue_timeout_never_starts_training(self):
        save(self.ticket / "request.json", dict(wait_devices_s=20, deadline=110.0))
        with patch.object(self.remote, "time") as clock, patch.object(
                self.remote, "check", side_effect=RuntimeError("busy")), patch("graph_rsi.backends.npu.job.run") as run:
            clock.time.side_effect = [100, 100, 100, 111]
            self.remote._execute(self.ticket)
            run.assert_not_called()
            clock.sleep.assert_called_once_with(10)
        self.assertEqual(load(self.ticket / "result.json")["metrics"]["reason"], "devices_busy")
        self.assertEqual(load(self.ticket / "queue.json")["until"], 110)

    def test_queue_reuses_ticket_and_is_visible(self):
        save(self.ticket / "queue.json", dict(stage="waiting_for_devices", until=30))
        args = dict(action="poll", token=self.ticket.name)
        self.assertEqual(self.remote.rpc(args)["progress"]["stage"], "waiting_for_devices")
        save(self.ticket / "result.json", dict(decision="blocked"))
        self.assertEqual(self.remote.rpc(args), dict(result=dict(decision="blocked")))

    def test_wrong_archive_identity_and_missing_pass_never_read(self):
        old = self.here.parent / ("lead-" + "a" * 32)
        old.mkdir()
        args = dict(action="analyze", archive="a" * 32, stage="profile-pass")
        save(old / "binding.json", dict(identity={"config": "wrong"}))
        with self.assertRaisesRegex(ValueError, "environment"):
            self.remote.rpc(args)
        save(old / "binding.json", dict(identity={"config": "fixed"}))
        for values in (dict(archive="../other"), dict(winner="invalid"), {},
                       dict(stage="A1"), dict(winner="f"*64)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.remote.rpc(args | values)

    def put_pass(self):
        raw = b"def rewrite(gm): pass"
        digest = source.sha(raw)
        path = self.here / "job" / "passes" / (digest + ".py")
        path.parent.mkdir(parents=True)
        path.write_bytes(raw)
        return digest

    def test_window_and_diagnostic_use_distinct_receipts(self):
        digest = self.put_pass()
        args = dict(action="analyze", stage="profile-pass", winner=digest)
        parent = self.here / "job" / "profiles" / digest / "profile-pass"
        sample = self.here / "job" / "candidate-profiles" / digest / "profile-pass"
        with patch("graph_rsi.tools.profiler.analysis.build", return_value={}) as build, patch.object(
                self.remote, "evidence", return_value={}) as evidence:
            self.remote.rpc(args | dict(candidate_profile=True))
            build.assert_called_once_with(sample)
            evidence.assert_called_once_with(sample.parent, "profile-pass", "profile")
            self.remote.rpc(args)
            build.assert_called_with(parent)
        with patch("graph_rsi.tools.graph.window_index.build", return_value={"sites": []}) as build:
            self.assertEqual(self.remote.rpc(args | dict(action="window_index")), {"sites": []})
            build.assert_called_once_with(parent)
            self.remote.rpc(dict(action="window_index", stage="profile"))
            build.assert_called_with(self.here / "job" / "profile")
        for override in (dict(action="window_index"), dict(action="replay"), dict(action="inspect"),
                         dict(stage="profile"), dict(candidate_profile=1), dict(winner=""),
                         dict(archive="a" * 32)):
            with self.subTest(override=override), self.assertRaises(ValueError):
                self.remote.rpc(args | dict(candidate_profile=True) | override)
        with self.assertRaisesRegex(ValueError, "Missing profile digest"):
            self.remote.rpc(dict(action="window_index", stage="profile-pass"))

    def test_checkpoint_available_only_after_diagnostic_worker_exits(self):
        digest = self.put_pass()
        args = dict(action="poll", token=self.ticket.name)
        request = dict(stage="preflight", profile_candidate=True, sha256=digest, parent_sha256="f" * 64)
        save(self.ticket / "request.json", request)
        save(self.ticket / "measurement.json", dict(decision="discard",
             metrics=dict(reason="insufficient_gain", step_ms=91)))
        save(self.here / "binding.json", dict(sources={}, identity={"config": "ok"}))
        self.assertTrue(self.remote.rpc(args)["pending"])
        save(self.ticket / "owner.json", dict(pid=999999999))
        with patch.object(self.remote, "_identity", return_value={"config": "ok"}), patch.object(
                self.remote, "_seal", return_value={}) as seal:
            receipt = self.remote.rpc(args)["result"]
            self.assertEqual(receipt["decision"], "discard")
            self.assertEqual(receipt["metrics"]["step_ms"], 91)
            self.assertEqual(receipt["metrics"]["candidate_profile"]["reason"], "profile_worker_exited")
            seal.return_value = {"code": "changed"}
            self.assertEqual(self.remote.rpc(args)["result"]["decision"], "blocked")
