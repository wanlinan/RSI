"""Continuous ABBA uses steady time even when a slower first compile raises totals."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import verify
from graph_rsi.experiment import session, source
from graph_rsi.experiment.judge import MIB
from graph_rsi.memory import best


PASS = "def rewrite(gm):\n    gm.graph.lint()\n"
CONFIG = "3" * 64
PENDING = dict(id="t06-12345678", stage="verify", sha256=source.sha(PASS.encode()),
               hypothesis={}, parent="", min_gain=.005)


def measurement(step=100, compile_ms=100):
    return dict(step_ms=step, total_ms=30 * step + compile_ms, compile_ms=compile_ms,
                tokens_per_s=10000 / step, allocated=[1000 * MIB] * 8, reserved=[2000 * MIB] * 8,
                max_error=dict(loss=0., grad_norm=0., sample=0.))


class SteadyAcceptance(TestCase):
    def setUp(self):
        self.stats = {name: measurement(96, 500) if name.startswith("B") else measurement()
                      for names in verify.WINDOWS for name in names}

    def report(self, continuous=True, original_step=100):
        def read(folder, *args, **kwargs):
            return CONFIG, [], self.stats[folder.name]

        controls = CONFIG, [], measurement(original_step), {}
        with (patch.object(verify, "_read", side_effect=read),
              patch.object(verify, "_controls", return_value=controls),
              patch.object(source, "read", return_value=PASS.encode())):
            return verify.verify(Path("."), Path("pass.py"), min_gain=.005 if continuous else None)

    def test_slow_compile_is_reported_through_promotion(self):
        data = self.report()
        self.assertEqual(data["status"], "accepted")
        self.assertEqual(data["performance_metric"], "steady_step_ms")
        self.assertLess(data["cumulative_total_gain"], 0)
        self.assertTrue(all(w["total_gain"] < 0 for w in data["windows"]))
        event = session._receipt(PENDING, dict(decision="accepted", metrics=data), CONFIG)
        self.assertEqual(best._validate("1" * 64, [PASS], event, "")["evidence"], data)
        self.assertIn("total_gain", self.report(continuous=False)["windows"][0]["reasons"])

    def test_noise_original_and_peak_checks_remain_binding(self):
        self.assertIn("cumulative_gain", self.report(original_step=96)["windows"][0]["reasons"])
        self.stats["A4"] = measurement(105)
        self.stats["B4"]["allocated"][7] += 40 * MIB
        data = self.report()
        self.assertEqual(data["status"], "rejected")
        self.assertEqual(data["gate"], .05)
        self.assertEqual(data["windows"][0]["reasons"], ["steady_gain"])
        self.assertIn("B4_memory", data["windows"][1]["reasons"])

    def test_untagged_or_invalid_receipts_cannot_promote(self):
        for case in ("untagged", "unknown", "nonfinite", "below_gate"):
            data = self.report()
            if case == "untagged":
                data.pop("performance_metric", None)
            elif case == "unknown":
                data["performance_metric"] = "other"
            elif case == "nonfinite":
                data["windows"][1]["total_gain"] = float("nan")
            else:
                data["gain"] = data["windows"][1]["gain"] = data["gate"]
            result = dict(decision="accepted", metrics=data)
            with self.subTest(case=case, layer="session"), self.assertRaises(ValueError):
                session._receipt(PENDING, result, CONFIG)
            with self.subTest(case=case, layer="bank"), self.assertRaises(ValueError):
                best._validate("1" * 64, [PASS], PENDING | result, "")
