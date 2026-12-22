"""CPU measurement gates and structured parity receipts, without training or networking."""
from contextlib import redirect_stderr
from importlib.util import find_spec
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import Mock, patch

from graph_rsi.backends.cpu import adapter, codebench, planner
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save


def sample(left, right):
    return [left] * 20, [right] * 20


WHERE = dict(stage="verify", seed=1337, step=1, comparison="candidate_vs_eager")


class CalibrationTest(TestCase):
    def paired(self, timings, sources=None):
        model = Mock(side_effect=object)
        self.verified = Mock(return_value=(object(), object(), {}))
        with patch.object(codebench, "_measure", side_effect=timings), \
                patch.object(codebench, "_verify", self.verified):
            return codebench._paired(None, model, [(None, None, None)], sources or [])

    def test_rebuild_baseline_only_and_accept_boundary(self):
        *_, a, b, gate = self.paired([sample(120, 100), sample(100, 106), sample(100, 105)])
        self.assertEqual(self.verified.call_count, 3)
        self.assertEqual(len({c.args[1] for c in self.verified.call_args_list}), 3)
        self.assertTrue(gate["accepted"])
        self.assertEqual(gate["limit"], .05)
        self.assertEqual([item["spread"] for item in gate["attempts"]], [.2, .06, .05])
        self.assertEqual((a, b), sample(100, 105))

    def test_persistent_noise_fails_without_cherry_picking(self):
        with self.assertRaisesRegex(codebench.BaselineNoise, "baseline_noise") as ctx:
            self.paired([sample(110, 100)] * 3 + [sample(100, 100)])
        self.assertEqual(self.verified.call_count, 3)
        self.assertFalse(ctx.exception.calibration["accepted"])
        self.assertEqual(len(ctx.exception.calibration["attempts"]), 3)

    def test_replayed_baseline_does_not_accept_missing_or_changed_window(self):
        *_, gate = self.paired([sample(100, 106), sample(100, 101)])
        pair = dict(original_us=100, edited_us=101)
        adapter._check_calibration(gate, pair)
        for bad in (None, dict(gate, accepted=False), dict(gate, limit=1),
                    dict(gate, attempts=[gate["attempts"][-1]] * 2)):
            with self.assertRaises(ValueError):
                adapter._check_calibration(bad, pair)
        with self.assertRaises(ValueError):
            adapter._check_calibration(gate, dict(pair, edited_us=102))

    def test_candidate_and_non_timing_failure_never_get_extra_retries(self):
        *_, a, b, gate = self.paired([sample(200, 100)], [b"source"])
        self.assertIsNone(gate)
        self.assertEqual((a, b), sample(200, 100))
        self.assertEqual(self.verified.call_count, 1)
        with self.assertRaisesRegex(ValueError, "numerical_mismatch"):
            self.paired([codebench.NumericalMismatch(WHERE, "loss", "value")])
        self.assertEqual(self.verified.call_count, 1)


class DiagnosisTest(TestCase):
    @skipUnless(find_spec("torch"), "needs CPU tensors")
    def test_coordinates_count_and_maximum(self):
        import torch

        expected = torch.zeros((2, 3))
        x = expected.clone()
        x[0, 2], x[1, 1] = -.125, .25
        with self.assertRaises(codebench.NumericalMismatch) as ctx:
            codebench._equal(x, expected, "input_gradient_b", WHERE)
        self.assertEqual(ctx.exception.mismatch, dict(**WHERE, field="input_gradient_b", reason="value",
                                                     mismatch_count=2, first_index=[0, 2], max_absolute_error=.25))

    @skipUnless(find_spec("torch"), "needs CPU tensors")
    def test_signed_zero_nonfinite_and_missing_survive_serialization(self):
        import torch

        zero = torch.tensor(0.)
        for candidate, reason in ((torch.tensor(-0.), "signed_zero"), (torch.tensor(float("nan")), "nonfinite"),
                                  (None, "missing"), (torch.ones(2), "shape"), (zero.double(), "dtype")):
            with self.subTest(reason=reason), self.assertRaises(codebench.NumericalMismatch) as ctx:
                codebench._equal(candidate, zero, "weight_update", WHERE)
            detail = ctx.exception.mismatch
            self.assertEqual(detail["reason"], reason)
            json.dumps(detail, allow_nan=False)
            if reason == "nonfinite":
                self.assertIsNone(detail["max_absolute_error"])

    def test_scalar_metrics(self):
        where = dict(stage="measure", seed=2026, step=7, comparison="candidate_vs_original")
        with self.assertRaises(codebench.NumericalMismatch) as ctx:
            codebench._metrics(dict(loss=3., grad_norm=1.25), dict(loss=3., grad_norm=1.), where)
        self.assertEqual(ctx.exception.mismatch, dict(**where, field="grad_norm", reason="value",
                                                     mismatch_count=1, first_index=[], max_absolute_error=.25))

    def test_worker_failure_receipt_reaches_controller(self):
        errors = [codebench.NumericalMismatch(WHERE, "weight_gradient", "value", 3, [0, 1], .25),
                  codebench.BaselineNoise(dict(accepted=False, limit=.05, attempts=[dict(spread=.08)] * 3)),
                  ValueError("private-path-to-logs")]
        for err, key in zip(errors, ("mismatch", "calibration", None), strict=True):
            with self.subTest(reason=str(err)), TemporaryDirectory() as tmp:
                run = Path(tmp).resolve()
                root = run / "trials" / "001"
                root.mkdir(parents=True)
                env = dict(RISER_TRIAL_DIR=str(root), RISER_TRIAL_TOKEN="t", RISER_SOURCE_DIGEST="d")
                with patch.object(adapter, "os", SimpleNamespace(environ=env)), \
                        patch.object(adapter, "_stage", side_effect=err), redirect_stderr(io.StringIO()):
                    self.assertEqual(adapter.run("precheck"), 1)
                failure = root / "failure.json"
                if key:
                    self.assertEqual(load(failure)[key], getattr(err, key))

                def digest(path):
                    return source.sha(path.read_bytes())

                folder = run / "candidates" / "001"
                folder.mkdir(parents=True)
                (folder / "workload.py").write_bytes(b"# CPU")
                candidate = dict(rules=[])
                save(folder / "candidate.json", candidate)
                plan = dict(kind="baseline", parent=None, actions=[], candidate=candidate, workspace=str(folder),
                            source_paths=source.paths([]))
                save(root / "result.json", dict(simulation=True, id="001", decision="crash", plan=plan,
                                               graph_evidence={"failure.json": digest(failure)}, source_digest="d"))
                state = dict(attempts=["001"], result_hashes={"001": digest(root / "result.json")}, best=None)
                ctl = SimpleNamespace(hash_file=digest, source_manifest=lambda *_: {}, digest_json=lambda _: "d")
                rows, _ = planner._receipts(ctl, run, state, digest(folder / "workload.py"))
                self.assertNotIn("private-path-to-logs", json.dumps(rows))
                if key:
                    self.assertEqual(rows[0]["failure"], str(err))
                    self.assertEqual(rows[0][key], getattr(err, key))
                ctx = dict(history=rows, rules=[], target_confirmed=False)
                report = "\n".join(source.summary(ctx, dict(target_speedup=1.1), "未确认达标"))
                self.assertIn("未确认达标", report)
                if key == "mismatch":
                    self.assertIn("weight_gradient", report)
                    self.assertIn("0.25", report)
                if key == "calibration":
                    self.assertIn("8.00%", report)
