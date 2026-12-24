import json
import tempfile
import unittest
from pathlib import Path

from graph_rsi.metrics import evaluate


class MetricsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dirs = [Path(tmp.name) / name for name in ("A1", "B1", "B2", "A2")]
        for directory, time in zip(self.dirs, (1000, 980, 975, 1000)):
            directory.mkdir()
            for rank in range(8):
                # Slowest rank changes every step. Warm-up and one outlier are excluded by the metric.
                rows = [dict(step=s, ms=5000 if s <= 9 else time if rank == s % 8 else 500,
                             input=f"{rank}-{s}", loss=1, grad_norm=2, sample=[0.2, -0.3],
                             reserved_bytes=70 * 1024**3, fx=directory.name[0],
                             peak_bytes=(64 if rank == 7 else 10) * 1024**3) for s in range(1, 31)]
                (directory / f"rank-{rank}.json").write_text(json.dumps(rows), encoding="utf-8")

    def change(self, run, rank=0, **fields):
        path = self.dirs[run] / f"rank-{rank}.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        rows[0].update(fields)
        path.write_text(json.dumps(rows), encoding="utf-8")

    def set_time(self, run, ms):
        path = self.dirs[run] / "rank-0.json"
        rows = json.loads(path.read_text(encoding="utf-8"))
        for row in rows:
            row["ms"] = ms
        path.write_text(json.dumps(rows), encoding="utf-8")

    def test_slowest_rank_and_tolerances(self):
        self.change(1, loss=1.000105, peak_bytes=10 * 1024**3 + 300 * 1024**2)
        result = evaluate(self.dirs, 0.003)
        self.assertTrue(result["passed"])
        self.assertEqual(result["times_ms"], [1000, 980, 975, 1000])
        self.assertEqual(result["gains"], [0.02, 0.025])
        self.assertEqual(result["fx_changed_ranks"], list(range(8)))
        self.assertFalse(evaluate(self.dirs, 0.02)["passed"])

    def test_each_gain_must_beat_drift(self):
        self.set_time(3, 1021)
        result = evaluate(self.dirs, 0.003)
        self.assertEqual(result["drift"], 0.021)
        self.assertGreater(result["gains"][1], result["drift"])
        self.assertFalse(result["passed"])

    def test_candidate_errors_include_warmup_and_keep_timings(self):
        self.change(1, rank=7, input="other")
        self.change(2, sample=[0.2, -0.301])
        result = evaluate(self.dirs, 0.003)
        self.assertFalse(result["passed"])
        self.assertIn("B1 rank 7", result["reason"])
        self.assertIn("sample", result["reason"])
        self.assertEqual(result["gains"], [0.02, 0.025])

    def test_memory_limits_are_independent_and_per_rank(self):
        self.change(1, rank=1, reserved_bytes=72 * 1024**3)
        self.change(1, rank=3, peak_bytes=10 * 1024**3 + 320 * 1024**2)
        self.change(2, rank=7, peak_bytes=65 * 1024**3 + 1)
        result = evaluate(self.dirs, 0.003)
        self.assertFalse(result["passed"])
        self.assertIn("B1 rank 3", result["reason"])
        self.assertIn("reserved_bytes", result["reason"])
        self.assertIn("B2 rank 7", result["reason"])

    def test_unstable_control(self):
        self.change(3, grad_norm=2.1)
        with self.assertRaisesRegex(ValueError, "对照不稳定"):
            evaluate(self.dirs, 0.003)

    def test_incomplete_or_invalid_data(self):
        for fields in (dict(loss=float("nan")), dict(loss=1, sample=[]),
                       dict(sample=[1], ms=True), dict(ms=1000, step=2)):
            self.change(2, **fields)
            with self.assertRaisesRegex(ValueError, "rank-0"):
                evaluate(self.dirs, 0.003)
        (self.dirs[2] / "rank-0.json").unlink()
        with self.assertRaisesRegex(ValueError, "rank-0"):
            evaluate(self.dirs, 0.003)
