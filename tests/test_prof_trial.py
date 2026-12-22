"""Per-rank memory onset and straggler evidence from validated training steps."""
from copy import deepcopy
import json
from unittest import TestCase

from graph_rsi.experiment.judge import MIB
from graph_rsi.tools.profiler.trial import pressure


def _run():
    return [dict(rank=i, world_size=8, steps=[
        dict(step=t, ms=10 + i, peak_bytes=8 * MIB, reserved_bytes=10 * MIB,
             input_hash="secret", sample=["private"]) for t in range(1, 31)])
            for i in range(8)]


class TrialTest(TestCase):
    def test_onset_peaks_and_controls(self):
        candidate, base, parent = _run(), _run(), _run()
        base[2]["steps"][0]["reserved_bytes"] = 12 * MIB
        for s in parent[2]["steps"]:
            s["reserved_bytes"] = 11 * MIB
        series = candidate[2]["steps"]
        series[4]["reserved_bytes"] = 12 * MIB
        series[6]["reserved_bytes"] = 13 * MIB
        series[8].update(peak_bytes=9 * MIB, reserved_bytes=13 * MIB)
        series[1]["ms"] = 999
        series[8]["ms"] = 17
        series[9]["ms"] = 20
        original = deepcopy(candidate)
        report = pressure(candidate, base, parent)
        self.assertEqual(original, candidate)
        self.assertTrue(report["available"])
        self.assertNotIn("private", json.dumps(report))
        self.assertNotIn("secret", json.dumps(report))
        r = report["by_rank"][2]
        self.assertEqual((r["allocated_mib"], r["reserved_mib"], r["reserved_peak_step"]), (9, 13, 7))
        self.assertEqual((r["slowest_steps"], r["median_ms"]), (2, 12))
        self.assertEqual(report["by_rank"][7]["slowest_steps"], 21)
        first, second = r["vs_original"], r["vs_parent"]
        self.assertEqual((first["first_reserved_change_step"], first["first_reserved_increase_step"]), (1, 5))
        self.assertEqual((first["allocated_delta_mib"], first["reserved_delta_mib"]), (1, 1))
        self.assertEqual((second["allocated_delta_mib"], second["reserved_delta_mib"]), (1, 2))
        self.assertEqual((first["above_ref_peak_steps"], second["above_ref_peak_steps"]), (2, 3))
        self.assertEqual((first["first_above_ref_peak_step"], second["first_above_ref_peak_step"]), (7, 5))
        self.assertEqual(second["slowest_steps_delta"], 2)
        self.assertAlmostEqual(first["reserved_growth_pct"], 100 / 12, places=5)

    def test_numerical_failure_returns_only_bounded_diagnostics(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from graph_rsi.experiment.judge import _quality, NumericalMismatch
        from graph_rsi.backends.npu.job import _failure
        from graph_rsi.experiment.session import _short
        row = dict(input_hash="a" * 64, tokens=10, grad_norm=1.03125)
        with self.assertRaises(NumericalMismatch) as ctx:
            _quality(row, dict(row, grad_norm=1), {"grad_norm": 0}, .0001, 0, "rank 0 step 18")
        with TemporaryDirectory() as path:
            reply = _failure(Path(path), "preflight", ctx.exception)
        row = _short(dict(reply, id="failed", stage="preflight", sha256="a" * 64))
        self.assertEqual(row["reason"], "numerical_mismatch")
        self.assertEqual(row["mismatch"], dict(field="grad_norm", rank=0, step=18,
                                               absolute_error=.03125, tolerance=.0001))

    def test_no_parent_or_change(self):
        report = pressure(_run(), _run(), None)
        self.assertFalse(report["parent_available"])
        times = report["timing"]
        self.assertIsNone(times["parent"])
        self.assertEqual(times["original"], times["candidate"])
        self.assertEqual(times["candidate"]["warmup_ms"] + times["candidate"]["steady_total_ms"],
                         times["candidate"]["total_ms"])
        row = report["by_rank"][0]
        self.assertIsNone(row["vs_parent"])
        self.assertIsNone(row["vs_original"]["first_reserved_increase_step"])
        self.assertIsNone(row["vs_original"]["first_reserved_change_step"])

    def test_incomplete_or_invalid_rows(self):
        for candidate in ([], None, [{}] * 8, _run()[:-1]):
            self.assertFalse(pressure(candidate, _run(), None)["available"])
        for field, bad in (("step", 1), ("reserved_bytes", 0), ("peak_bytes", True), ("ms", float("nan"))):
            invalid = _run()
            invalid[0]["steps"][4][field] = bad
            self.assertFalse(pressure(_run(), _run(), invalid)["available"])
            self.assertFalse(pressure(invalid, _run(), None)["available"])
