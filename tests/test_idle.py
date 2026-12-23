import threading
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from graph_rsi.agents.direct import Direct
from graph_rsi.backends.npu import transport
from graph_rsi.controller import Controller


class IdleTests(TestCase):
    def setUp(self):
        self.device = dict(executor="local", devices="8,9,10,11,12,13,14,15")
        self.clock = 0
        self.window = transport.IdleWindow(self.device)
        clock = SimpleNamespace(time=lambda: self.clock, monotonic=lambda: self.clock, sleep=self.advance)
        timer = patch.object(transport, "time", clock)
        timer.start()
        self.addCleanup(timer.stop)
        probe = patch.object(transport, "_idle", return_value=True)
        self.check = transport._idle
        self.probe = probe.start()
        self.addCleanup(probe.stop)

    def advance(self, seconds):
        self.clock += seconds

    def observe(self, count):
        for _ in range(count):
            self.window.sample()
            self.advance(15)

    def wait(self, deadline=300):
        return transport.wait_idle(self.device, 180, deadline, window=self.window)

    def test_final_probe_and_only_missing_time(self):
        self.observe(3)
        self.assertTrue(self.wait())
        self.assertEqual((self.clock, self.probe.call_count), (60, 5))
        self.assertTrue(self.wait())
        self.assertEqual(self.probe.call_count, 6)

    def test_busy_at_handoff_cancels_full_credit(self):
        self.observe(5)
        self.probe.side_effect = [False, True, True, True, True, True]
        self.assertTrue(self.wait())
        self.assertEqual(self.clock, 150)

    def test_partial_interval_after_busy_and_deadline(self):
        self.probe.side_effect = [True, True, False, True, True, True, True]
        self.observe(4)
        self.assertFalse(self.wait(deadline=104))
        self.assertEqual(self.clock, 104)

    def test_stale_or_other_devices_cannot_supply_idle_time(self):
        self.observe(5)
        self.advance(6)
        self.assertTrue(self.wait())
        self.assertEqual(self.clock, 141)
        self.assertTrue(transport.wait_idle(dict(self.device, devices="0,1,2,3,4,5,6,7"),
                                            180, 300, window=self.window))
        self.assertEqual(self.clock, 201)

    def test_invalid_device_report_resets_the_interval(self):
        self.observe(4)
        with patch.object(transport, "_local", return_value=b"partial"), \
                patch.object(transport.ascend, "available", side_effect=IndexError):
            self.assertFalse(self.check(self.device))
        self.probe.side_effect = [False, True, True, True, True, True]
        self.assertTrue(self.wait())
        self.assertEqual(self.clock, 135)

    def test_failed_probe_and_refusal_close_observation(self):
        ready = threading.Event()

        def failed(_):
            ready.set()
            raise RuntimeError("no device report")

        self.probe.side_effect = failed
        live = Direct.__new__(Direct)
        live.submission = Mock(side_effect=ValueError("no candidate"))
        loop = Controller.__new__(Controller)
        loop.team = SimpleNamespace(live=live)
        loop.spec = dict(candidate_analysis=True, wait_devices_s=180, deadline=300, device=self.device)
        loop.steer = lambda _: self.assertTrue(ready.wait(timeout=2))
        loop.reject = Mock(return_value="rejected")
        loop.wait_for_slot = Mock()
        with patch.object(transport, "IdleWindow", return_value=self.window):
            self.assertEqual(loop.propose(dict(next_action="trial")), "rejected")
        loop.wait_for_slot.assert_not_called()
        self.assertIsNone(self.window.since)
        self.assertEqual(self.probe.call_count, 1)
