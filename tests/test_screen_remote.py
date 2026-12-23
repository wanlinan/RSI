"""No devices. Exercise the real ticket and binding boundaries with fake workers."""
import importlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, call, patch

from graph_rsi.backends import npu
from graph_rsi.experiment.records import load, save


class ScreenRemoteTest(TestCase):
    def setUp(self):
        if sys.platform == "win32":
            self.enterContext(patch.dict(sys.modules, {"fcntl": Mock()}))
        self.remote = importlib.import_module("graph_rsi.backends.npu.remote")
        self.recipe = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.here = self.recipe / ("lead-" + "b" * 32)
        self.here.mkdir()
        self.binding = self.here / "binding.json"
        self.token = "a" * 32
        self.ticket = self.here / "tickets" / self.token
        self.identity = dict(hp="fixture", devices="15,14,13,12,11,10,9,8")
        self.os = Mock(environ={"ASCEND_RT_VISIBLE_DEVICES": self.identity["devices"]},
                       O_CREAT=1, O_RDWR=2, O_NOFOLLOW=4)
        self.os.open.side_effect = range(8, 100)
        self.locks = Mock(LOCK_EX=1, LOCK_NB=2)
        self.guard = Mock()
        self.enterContext(patch.multiple(self.remote, HERE=self.here, ROOT=self.here / "job", RECIPE=self.recipe,
                                         os=self.os, check=self.guard, fcntl=self.locks,
                                         _identity=Mock(return_value=self.identity)))
        self.screen = Mock(return_value=dict(decision="promising", metrics={"step_ms": 42}))
        self.enterContext(patch.object(npu, "screen_worker", Mock(run=self.screen), create=True))
        self.full = self.enterContext(patch("graph_rsi.backends.npu.job.run"))
        self.spawn = self.enterContext(patch.object(self.remote.subprocess, "Popen"))
        self.spawn.return_value.pid = 23

    def init(self, **opts):
        result = self.remote.rpc(dict(action="init", sources={}, defer_idle=True, **opts))
        self.assertEqual(result, self.identity)

    def start(self, **request):
        return self.remote.rpc(dict(action="start", token=self.token, request=request))

    def poll(self):
        return self.remote.rpc(dict(action="poll", token=self.token))

    def test_isolated_locked_worker_and_one_ticket(self):
        self.init(screen_only=True)
        self.assertIs(load(self.binding)["screen_only"], True)
        self.assertEqual(self.poll(), dict(missing=True))
        self.start(stage="screen")
        with self.assertRaises(FileExistsError):
            self.start(stage="screen")
        self.spawn.assert_called_once()
        self.remote._execute(self.ticket)
        self.remote._execute(self.ticket)
        self.screen.assert_called_once_with(self.here / "job", self.recipe, dict(stage="screen"))
        self.full.assert_not_called()
        self.assertEqual(self.poll(), dict(result=self.screen.return_value))
        self.guard.assert_called_once()
        self.assertEqual([c.args[0] for c in self.os.open.call_args_list],
                         [f"/tmp/graph-rsi-die-{n}.lock" for n in range(8, 16)])
        self.assertEqual(self.locks.flock.call_args_list, [call(n, 3) for n in range(8, 16)])
        self.assertEqual(self.os.close.call_count, 8)

    def test_default_binding_is_unchanged_and_rejects_screening(self):
        with self.assertRaises(ValueError):
            self.init(screen_only=1)
        self.init()
        self.assertEqual(load(self.binding), dict(identity=self.identity, sources={}))
        with self.assertRaises(ValueError):
            self.start(stage="screen")
        self.assertFalse(self.ticket.exists())
        self.full.return_value = dict(decision="ok", metrics={})
        self.start(stage="baseline")
        self.remote._execute(self.ticket)
        self.full.assert_called_once()
        self.assertEqual(self.poll()["result"], self.full.return_value)
        self.screen.assert_not_called()

    def test_stage_checked_before_ticket_and_again_under_locks(self):
        self.init(screen_only=True)
        for stage in ("baseline", "preflight", "verify", "profile-pass"):
            with self.assertRaises(ValueError):
                self.start(stage=stage)
        self.spawn.assert_not_called()
        self.start(stage="screen")
        save(self.ticket / "request.json", dict(stage="preflight"))
        self.remote._execute(self.ticket)
        self.assertEqual(self.poll()["result"]["decision"], "blocked")
        self.screen.assert_not_called()
        self.full.assert_not_called()

    def test_source_change_prevents_execution(self):
        self.init(screen_only=True)
        self.start(stage="screen")
        (self.here / "graph_rsi").mkdir()
        (self.here / "graph_rsi" / "extra.py").write_text("# modified")
        self.remote._execute(self.ticket)
        self.assertEqual(self.poll()["result"]["decision"], "blocked")
        self.screen.assert_not_called()

    def test_matching_identity_does_not_make_screen_a_formal_archive(self):
        self.init()
        screen = self.recipe / ("lead-" + "d" * 32)
        screen.mkdir()
        save(screen / "binding.json", dict(load(self.binding), screen_only=True))
        with self.assertRaisesRegex(ValueError, "profiling environment"):
            self.remote.rpc(dict(action="window_index", stage="profile", archive="d" * 32))
        with patch.object(self.remote, "HERE", screen), self.assertRaisesRegex(ValueError, "Screening"):
            self.remote.rpc(dict(action="window_index", stage="profile", archive="b" * 32))

    def test_changed_identity_discards_result(self):
        self.init(screen_only=True)
        self.start(stage="screen")
        self.remote._identity.side_effect = [self.identity, dict(self.identity, hp="other")]
        self.remote._execute(self.ticket)
        self.assertEqual(self.poll()["result"]["metrics"]["reason"], "environment_changed")

    def test_busy_guard_prevents_execution(self):
        self.init(screen_only=True)
        self.start(stage="screen")
        self.guard.side_effect = RuntimeError("busy")
        self.remote._execute(self.ticket)
        self.screen.assert_not_called()
        self.assertEqual(self.poll()["result"], dict(decision="blocked", metrics=dict(reason="devices_busy")))

    def test_affinity_is_parent_only_and_diagnostic(self):
        self.init(screen_only=True)
        args = dict(stage="screen", mode="affinity", parent_sha256="", sha256="", source="", parent_source="",
                    members=[], cpu_map=[[n] for n in range(8)])
        for change in (dict(members=["ag"]), dict(source="changed"), dict(sha256="bad"), dict(cpu_map=None)):
            with self.assertRaises(ValueError):
                self.start(**(args | change))
        self.start(**args)
        self.screen.return_value = dict(decision="diagnostic", metrics={})
        self.remote._execute(self.ticket)
        self.assertEqual(self.poll()["result"]["decision"], "diagnostic")
        self.full.assert_not_called()

    def test_screen_cannot_report_a_promotion(self):
        self.init(screen_only=True)
        self.start(stage="screen")
        self.screen.return_value = dict(decision="accepted", metrics={})
        self.remote._execute(self.ticket)
        self.assertEqual(self.poll()["result"]["decision"], "blocked")
