"""Matched operator leads from synthetic Ascend rank exports."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler import query, time


def kernel(step, duration, op="Cast", shape="512", dtype="DT_FLOAT", output="DT_BF16", core="AI_CORE"):
    return f'{step},{core},{op},2,{duration},"{shape}",{dtype},ND,{output}\n'


class OperatorSignals(TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def export(self, rank, rows, steps=(9, 10)):
        p = self.root / f"rank_{rank}"
        p.mkdir(exist_ok=True)
        (p / "step_trace_time.csv").write_text("Step,Stage\n" + "".join(f"{s},100\n" for s in steps))
        if rows is not None:
            (p / "kernel_details.csv").write_text(
                "Step Id,Accelerator Core,Type,Start Time(us),Duration(us),"
                "Input Shapes,Input Data Types,Input Formats,Output Data Types\n" + rows)

    def signals(self):
        return time.build(self.root)["kernel_hardware"]["operator_signals"]

    def test_peer_only_shapes_do_not_consume_the_shared_budget(self):
        self.export(0, kernel(9, 3) + kernel(10, 3))
        extra = "".join(kernel(9, 15, shape=str(i + 1000)) for i in range(4097))
        self.export(1, extra + kernel(9, 6) + kernel(10, 6))
        report = self.signals()
        self.assertTrue(report["available"])
        self.assertEqual(report["matched"], 1)
        self.assertEqual(report["rank_skew"][0]["ratio"], 2)

    def test_matched_per_call_skew_and_frequent_small_kernels(self):
        for rank, us in enumerate((2, 4, 15)):
            rows = kernel(9, us) * 2 + kernel(10, 3) + kernel(11, 1000)
            for step in (9, 10):
                rows += kernel(step, .125, "Add") * 20 + kernel(step, 500, "AllGather", core="COMMUNICATION")
            self.export(rank, rows, (9, 10) if rank else (9, 10, 11))
        report = time.build(self.root)
        signals = report["kernel_hardware"]["operator_signals"]
        self.assertEqual(signals["steps"], [9, 10])
        self.assertEqual(signals["matched"], 2)
        skew, = signals["rank_skew"]
        self.assertEqual((skew["op"], skew["rank"], skew["slower_steps"]), ("Cast", 2, [9]))
        self.assertEqual((skew["rank_us_per_call"], skew["peer_median_us_per_call"]), (11, 3))
        self.assertEqual(skew["summed_gap_us_per_step"], 12)
        frequent = signals["frequent"][0]
        self.assertEqual((frequent["op"], frequent["calls_per_step"], frequent["median_rank_us_per_call"]),
                         ("Add", 20, .125))
        result = query.run(report, '{"path":"kernel_hardware.operator_signals.rank_skew","select":["rank"]}')
        self.assertEqual(result["rows"], [dict(rank=2)])

    def test_no_pooling_across_shapes_dtypes_or_unequal_counts(self):
        for rank in range(2):
            rows = kernel(9, 20) * (2 - rank) + kernel(10, 20) * (rank + 1)
            for step in (9, 10):
                rows += kernel(step, 1, shape=f"1,{rank + 1}")
                rows += kernel(step, 2, dtype=f"DT_INT{rank + 1}")
                rows += kernel(step, 3, output=f"DT_INT{rank + 1}")
                rows += kernel(step, 999, op="/private/path") + kernel(step, 1000, shape="0" * 130)
            self.export(rank, rows)
        signals = self.signals()
        self.assertEqual((signals["complete"], signals["matched"]), (1, 0))
        self.assertFalse(signals["available"])
        self.assertNotIn("private", str(signals))

    def test_missing_peer_or_malformed_optional_data_never_invents_fast_rank(self):
        self.export(0, kernel(9, 1) * 2 + kernel(10, 1) * 2)
        self.assertEqual(self.signals()["rank_skew"], [])
        self.export(1, None)
        self.assertFalse(self.signals()["available"])
        self.export(1, kernel(9, 3))
        self.assertFalse(self.signals()["available"])
        self.export(1, kernel(9, "NaN"))
        report = time.build(self.root)["kernel_hardware"]
        self.assertTrue(report["available"])
        self.assertEqual(report["operator_signals"]["reason"], "invalid_peer_export")
        self.export(1, kernel(11, 5), (11,))
        self.assertEqual(self.signals()["reason"], "no_common_steps")

    def test_incomplete_or_unusable_coverage(self):
        self.export(0, kernel(9, 1))
        self.export(2, kernel(9, 3))
        self.assertEqual(self.signals()["reason"], "incomplete_ranks")
        self.export(1, kernel(9, 0))
        self.assertFalse(self.signals()["available"])
        (self.root / "rank_1/step_trace_time.csv").unlink()
        self.assertEqual(self.signals()["reason"], "no_common_steps")
