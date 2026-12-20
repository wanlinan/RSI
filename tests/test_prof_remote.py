"""Idle checks and profile evidence isolation without starting a remote job."""
from contextlib import ExitStack
import importlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch, Mock

from graph_rsi.loop import load, save


class ProfileRemoteTest(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        if sys.platform == "win32":
            stack.enter_context(patch.dict(sys.modules, {"fcntl": Mock()}))
        self.remote = importlib.import_module("graph_rsi.npu_remote")
        base = Path(stack.enter_context(tempfile.TemporaryDirectory())).resolve()
        self.here = base / ("lead-" + "b" * 32)
        self.ticket = self.here / "tickets" / ("a" * 32)
        self.ticket.mkdir(parents=True)
        stack.enter_context(patch.multiple(self.remote, ROOT=self.here / "job", HERE=self.here, RECIPE=base))
        save(self.here / "binding.json", dict(identity={"config": "fixed"}))

    def test_queue_timeout_never_starts_training(self):
        save(self.ticket / "request.json", dict(wait_devices_s=20, deadline=110.0))
        with patch.object(self.remote, "time") as clock, patch.object(
                self.remote, "check", side_effect=RuntimeError("busy")), patch("graph_rsi.npu_job.run") as run:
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
