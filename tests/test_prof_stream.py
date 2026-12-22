"""Synthetic multi-stream Ascend EVENT WAIT intersections."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler.stream import build


HEADER = "Device_id,kernel_name,kernel_type,stream_id,task_id,task_time(us),task_start(us),task_stop(us)\n"
OFFSET = 1_797_774_601_618_250_301


def _timestamp(ns):
    us, ns = divmod(OFFSET + ns, 1000)
    return f"{us}.{ns:03d}\t"


def _task(kind, stream, start, stop):
    return f"0,/private,{kind},{stream},19594,{(stop-start)/1000},{_timestamp(start)},{_timestamp(stop)}\n"


class StreamTest(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.csv = self.root / "task_time.csv"
        self.events = {
            9: [(OFFSET + 0, OFFSET + 5, "Add", False),
                (OFFSET + 4, OFFSET + 12, "allgather", True),
                (OFFSET + 8, OFFSET + 15, "reducescatter", True),
                (OFFSET + 11, OFFSET + 13, "Add", False)],
            10: [(OFFSET + 40, OFFSET + 45, "allgather", True),
                 (OFFSET + 42, OFFSET + 52, "Mul", False)]}
        self.cores = (_task("MIX_AIC", 45, 0, 5) + _task("MIX_AIV", 45, 11, 13)
                      + _task("AI_CORE", 45, 42, 48) + _task("AI_VECTOR_CORE", 45, 48, 52)
                      + _task("AI_CORE", 12, -500, 6) + _task("AI_CORE", 12, 0, 6)
                      + _task("AI_CORE", 12, 15, 40) + _task("AI_CPU", 13, 0, 60))

    def test_union_clipping_and_nonadditivity(self):
        self.csv.write_text(HEADER + self.cores
                            + _task("EVENT WAIT", 12, 0, 52)
                            + _task("EVENT WAIT", 45, 3, 7)
                            + _task("EVENT WAIT", 45, 6, 9)
                            + _task("EVENT WAIT", 45, 12, 41))
        data = build(self.root, self.events)
        self.assertTrue(data["available"])
        self.assertEqual(data["dominant_stream"], 45)
        self.assertEqual(data["stream_compute_us"], .017)
        self.assertEqual(data["stream_compute_share_pct"], round(1700 / 23, 4))
        self.assertNotIn("private", json.dumps(data, allow_nan=False))
        self.assertEqual(data["steps"][0], dict(step=9, wait_us=.009, comm_us=.011,
                         exposed_us=.008, wait_comm_us=.008, wait_exposed_us=.006, wait_exposed_pct=75))
        self.assertEqual(data["steps"][1], dict(step=10, wait_us=.001, comm_us=.005,
                         exposed_us=.002, wait_comm_us=.001, wait_exposed_us=.001, wait_exposed_pct=50))
        self.assertEqual(data["total"], dict(wait_us=.010, comm_us=.016, exposed_us=.010,
                         wait_comm_us=.009, wait_exposed_us=.007, wait_exposed_pct=70))
        ops = {(r["step"], r["op"]): r for r in data["by_op"]}
        self.assertEqual(ops[9, "allgather"]["wait_exposed_us"], .004)
        self.assertEqual(ops[9, "reducescatter"]["wait_exposed_us"], .003)
        self.assertEqual(ops[10, "allgather"]["wait_exposed_us"], .001)

    def test_overlapping_step_windows_and_fully_covered_collective(self):
        self.csv.write_text(HEADER + self.cores + _task("EVENT WAIT", 45, -1, 500))
        events = {9: self.events[9], 10: self.events[9]}
        data = build(self.root, events)
        self.assertEqual(data["total"]["wait_us"], .015)
        self.assertEqual(data["total"]["wait_exposed_us"], .008)
        events = {10: self.events[10] + [(OFFSET + 40, OFFSET + 48, "Other", False)]}
        data = build(self.root, events)
        self.assertEqual(data["total"]["wait_exposed_us"], 0)
        self.assertIsNone(data["total"]["wait_exposed_pct"])

    def test_absent_and_unusable_task_exports(self):
        self.assertEqual(build(self.root, self.events)["reason"], "no_task_time")
        self.csv.write_text(HEADER + _task("EVENT WAIT", 45, 0, 52))
        self.assertEqual(build(self.root, {})["reason"], "no_timed_steps")
        self.assertEqual(build(self.root, self.events)["reason"], "no_compute_stream_in_steps")
        self.csv.write_text(HEADER + self.cores + _task("EVENT WAIT", 12, 0, 52))
        self.assertEqual(build(self.root, self.events)["reason"], "no_event_wait_on_dominant_stream")
        for invalid in (_task("EVENT WAIT", 45, 9, 7), _task("EVENT WAIT", "/sensitive", 0, 4),
                        _task("EVENT WAIT", 45, 0, 10).replace(_timestamp(10), "inf"),
                        "3" + _task("EVENT WAIT", 45, 4, 9)[1:]):
            self.csv.write_text(HEADER + self.cores + invalid)
            self.assertEqual(build(self.root, self.events), dict(available=False, reason="invalid_task_time"))
        self.csv.write_text(HEADER + self.cores + _task("EVENT WAIT", 45, 0, 8))
        (self.root / "kernel_details.csv").write_text("Device_id\n4\n")
        self.assertEqual(build(self.root, self.events)["reason"], "invalid_task_time")
