import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

from graph_rsi.backends.npu import paired_preflight as pair, transport
from graph_rsi.experiment.records import load
from graph_rsi.experiment.session import DeviceTools


class PairedTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.request = dict(stage="preflight", sha256="a"*64, parent_sha256="b"*64, restore=False,
                            min_gain=.003, profile_candidate=True, deadline=time.time()+5000, timeout=600)

    def test_contrast_keeps_old_baseline_and_uncertainty(self):
        c = pair.contrast(101, 100, 103, 95, .003)
        self.assertEqual(c["shift_ms"], 7)
        self.assertAlmostEqual(c["gain"], 2 / 102)
        self.assertTrue(c["uncertain"])
        self.assertTrue(pair.contrast(100, 100, 100.01, 95, .003)["uncertain"])
        self.assertFalse(pair.contrast(100, 101, 100.1, 95, .003)["uncertain"])
        for value in (float("nan"), float("inf"), -1, 0):
            with self.assertRaises(ValueError):
                pair.contrast(value, 1, 1, 1, .003)

    def simulate(self, fail=None, measured=True, ready=lambda *args: False):
        order = []
        ticket = self.root / "ticket"
        ticket.mkdir()
        def arm(root, recipe, req, path):
            self.assertEqual(req["deadline"], self.request["deadline"] - 1200)
            order.append(path.name)
            if path.name == fail:
                raise ValueError("Bad parent audit")
            return 101.0, 95.0

        def launch(root, recipe, req, checkpoint):
            self.assertIs(req, self.request)
            order.append("B")
            result = dict(decision="discard", metrics=dict(gain=-.05, step_ms=100., reason="memory_limit",
                                                           parent_sha256=req["parent_sha256"]))
            if measured:
                checkpoint(result)
                self.assertEqual(load(ticket / "measurement.json"), result)
                order.append("capture")
            return result

        res = pair.run_window(ticket, self.root, self.root, self.request, lambda: None, launch, arm, ready)
        self.assertEqual(res["decision"], "discard")
        self.assertEqual(res["metrics"]["reason"], "memory_limit")
        self.assertEqual(res["metrics"]["gain"], -.05)
        return order, res["metrics"]["contemporary_parent"]

    def test_one_ticket_one_b_parent_runs_before_capture(self):
        order, record = self.simulate()
        self.assertEqual(order, ["A1", "B", "A2", "capture"])
        self.assertTrue(record["available"] and record["diagnostic_only"])
        self.assertEqual(record["candidate_sha256"], "a"*64)
        self.assertEqual(record["parent_sha256"], "b"*64)
        self.assertGreater(record["gain"], 0)

    @patch("traceback.print_exc")
    def test_b_is_never_repeated_when_a2_fails(self, trace):
        order, record = self.simulate("A2")
        self.assertFalse(record["available"])
        self.assertEqual(record["reason"], "A2_unavailable")
        self.assertEqual(order, ["A1", "B", "A2", "capture"])

    def test_queue_between_measurements_marks_stable_parents_uncertain(self):
        order, record = self.simulate(ready=lambda _, req, label: label == "B")
        self.assertEqual(order, ["A1", "B", "A2", "capture"])
        self.assertEqual(record["drift"], 0)
        self.assertEqual(record["queued_before"], ["B"])
        self.assertTrue(record["interrupted"] and record["uncertain"])
        self.assertEqual(len(record["gaps_s"]), 2)

    def test_a2_queue_timeout_reserves_confirmation_and_keeps_capture(self):
        def ready(_, req, label):
            reserve = 0 if label == "B" else 1200 + self.request["timeout"]
            self.assertEqual(req["deadline"], self.request["deadline"] - reserve)
            if label == "A2":
                raise TimeoutError
        order, record = self.simulate(ready=ready)
        self.assertEqual(order, ["A1", "B", "capture"])
        self.assertFalse(record["available"])
        self.assertEqual(record["reason"], "A2_queue_timeout")

    def test_skip_auxiliary_run_near_deadline(self):
        self.request["deadline"] = time.time()+900
        order, record = self.simulate()
        self.assertEqual(order, ["B", "capture"])
        self.assertEqual(record["reason"], "insufficient_time")

    def test_unmeasured_b_cannot_produce_pair(self):
        order, record = self.simulate(measured=False)
        self.assertFalse(record["available"])
        self.assertEqual(order, ["A1", "B"])

    @patch.object(transport, "rpc")
    def test_original_route_for_restore_ssh_unpaired_and_verify(self, rpc):
        tools = DeviceTools.__new__(DeviceTools)
        tools.device = dict(executor="local")
        tools.persistent_lead = True
        for delta in (dict(stage="verify"), dict(parent_sha256=""), dict(restore=True),
                      dict(profile_candidate=False), dict(stage="screen")):
            tools._rpc("start", token="t", request=dict(self.request, **delta))
            self.assertNotIn("paired", rpc.call_args.kwargs)
        tools._rpc("start", token="t", request=self.request)
        self.assertIs(rpc.call_args.kwargs["paired"], True)
        tools._rpc("poll", token="t")
        self.assertNotIn("paired", rpc.call_args.kwargs)
        tools.device = dict(executor="ssh")
        tools._rpc("start", token="t", request=self.request)
        self.assertNotIn("paired", rpc.call_args.kwargs)

    @patch.object(transport, "_local", side_effect=transport.Disconnected("lost"))
    def test_paired_disconnect_never_retries_start(self, local):
        spec = dict(host="host", container="wln", recipe="/tmp/unit", run="1"*32, executor="local",
                    devices="8,9,10,11,12,13,14,15")
        with self.assertRaises(transport.Disconnected):
            transport.rpc(spec, "start", token="2"*32, request=self.request, paired=True)
        local.assert_called_once()
        self.assertEqual(json.loads(local.call_args.args[1])["request"], self.request)
        self.assertTrue(local.call_args.kwargs["paired"])
