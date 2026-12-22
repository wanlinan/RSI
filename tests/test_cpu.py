"""CPU-only integration test for a real joint-graph transformation."""
import json
from pathlib import Path
from statistics import median
import tempfile
import unittest

from graph_rsi.legacy.cpu import benchmark

try:
    import torch
except ImportError:
    torch = None


PROFILE = dict(ops=[dict(name="GatherV3", share=.29, us=12, count=2)],
               comm_fraction=.44, source="demo", steps=1)


@unittest.skipIf(torch is None, "PyTorch 未安装")
class CpuBenchmarkTests(unittest.TestCase):
    def test_joint_graph_edit_preserves_loss_and_gradient(self):
        threads = torch.get_num_threads()
        rng = torch.get_rng_state()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "synthetic"
            result = benchmark(out, PROFILE, repeat=4)
            self.assertEqual(json.loads((out / "cpu.json").read_text(encoding="utf-8")), result)
        self.assertEqual(torch.get_num_threads(), threads)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertTrue(result["loss_equal"] and result["grad_equal"])
        self.assertEqual(result["rule"]["kind"], "reuse")
        self.assertEqual(result["rule"]["op"], "aten.index_select.default")
        self.assertEqual(result["hits"], 1)
        self.assertNotEqual(result["audit"]["before"], result["audit"]["after"])
        self.assertNotEqual(result["code"]["baseline"], result["code"]["candidate"])
        for name, samples in result["samples_ms"].items():
            self.assertEqual(len(samples), 4)
            self.assertTrue(all(ms > 0 for ms in samples))
            self.assertEqual(result[name + "_ms"], median(samples))
        self.assertAlmostEqual(result["gain"], 1 - result["candidate_ms"] / result["baseline_ms"])

    def test_profile_changes_the_target(self):
        cast = dict(PROFILE, ops=[dict(name="Cast", share=.04, us=1, count=3)])
        with tempfile.TemporaryDirectory() as tmp:
            result = benchmark(Path(tmp), cast, repeat=2)
        self.assertEqual(result["rule"]["op"], "aten._to_copy.default")
        self.assertEqual(result["hits"], 1)

    def test_inverse_transpose_joint_graph_and_full_gradient(self):
        rng = torch.get_rng_state()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            result = benchmark(out, None, repeat=3, example="inverse_transpose")
            self.assertEqual(json.loads((out / "cpu.json").read_text(encoding="utf-8")), result)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(result["profile_source"], "synthetic")
        self.assertEqual(result["rule"]["kind"], "inverse_transpose")
        self.assertTrue(result["loss_equal"] and result["grad_equal"])
        self.assertEqual(result["checked_seeds"], [1337, 2026])
        self.assertEqual(result["hits"], 1)
        self.assertEqual(result["audit"]["edits"][0]["axes"], [0, 2])
        self.assertNotEqual(result["audit"]["before"], result["audit"]["after"])
        # The forward views disappear. Views that return the gradient are kept.
        for name, count in (("baseline", 4), ("candidate", 2)):
            self.assertEqual(result["code"][name].count("aten.transpose.int("), count)
            samples = result["samples_ms"][name]
            self.assertEqual(len(samples), 3)
            self.assertTrue(all(ms > 0 for ms in samples))
            self.assertEqual(result[name + "_ms"], median(samples))

    def test_inverse_transpose_requires_matching_supplied_profile(self):
        prof = dict(PROFILE, ops=[dict(name="TransposeV2", share=.2, us=12, count=3)])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                benchmark(out, PROFILE, repeat=2, example="inverse_transpose")
            with self.assertRaises(ValueError):
                benchmark(out, PROFILE, repeat=2, example="unknown")
            self.assertFalse((out / "cpu.json").exists())
            result = benchmark(out, prof, repeat=2, example="inverse_transpose")
        self.assertEqual(result["profile_source"], PROFILE["source"])
        self.assertEqual(result["rule"]["op"], "aten.transpose.int")
        self.assertEqual(result["hits"], 1)

    def test_never_report_noop_as_optimization(self):
        threads = torch.get_num_threads()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with self.assertRaises(ValueError):
                benchmark(out, dict(PROFILE, ops=[]), repeat=2)
            with self.assertRaises(ValueError):
                benchmark(out, PROFILE, repeat=0)
            self.assertFalse((out / "cpu.json").exists())
        self.assertEqual(torch.get_num_threads(), threads)


if __name__ == "__main__":
    unittest.main()
