"""Optional paired CPU checks using HyperParallel's real TextTrainer."""
from importlib.util import find_spec
import os
from pathlib import Path
from statistics import median
from unittest import TestCase, skipUnless

from graph_rsi.backends.cpu.codebench import observe


EXAMPLE = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/python"

# Use the unmodified CLI answer to exercise the complete matcher on the real graph.
SHARE = (EXAMPLE / "codex_generated.py").read_bytes()

# Each tanh consumes its own private projection in the unedited example.
INPLACE = b"""
import torch
def rewrite(gm):
    for node in gm.graph.nodes:
        if node.target is torch.ops.aten.tanh.default:
            node.target = torch.ops.aten.tanh_.default
"""

# Loss and weight updates still agree, but the projection loses its derivative.
DETACH = b"""
import torch
def rewrite(gm):
    for node in list(gm.graph.nodes):
        if node.target is torch.ops.aten.tanh.default and node.args[0].target is torch.ops.aten.mm.default:
            with gm.graph.inserting_before(node):
                node.args = (gm.graph.call_function(torch.ops.aten.detach.default, node.args),)
"""


@skipUnless(os.environ.get("HP_ROOT") and all(find_spec(p) for p in ("torch", "transformers", "torchdata")),
            "Set HP_ROOT and install the optional CPU trainer dependencies")
class TrainerBenchmark(TestCase):
    def measure(self, *sources):
        import torch

        threads = torch.get_num_threads()
        self.addCleanup(lambda: self.assertEqual(torch.get_num_threads(), threads))
        return observe(Path(os.environ["HP_ROOT"]), list(sources), (EXAMPLE / "workload.py").read_bytes())

    def test_reject_no_effect_and_missing_input_gradients(self):
        with self.assertRaisesRegex(ValueError, "no_effect"):
            self.measure(b"def rewrite(gm): pass")
        with self.assertRaisesRegex(ValueError, "numerical_mismatch"):
            self.measure(DETACH)

    def test_shared_projection_reduces_actual_profile_calls(self):
        original, edited = self.measure(), self.measure(SHARE)
        self.assertEqual(original["audit"]["after"], edited["audit"]["before"])
        self.assertEqual(edited["numerics"]["checked_seeds"], [1337, 2026])
        self.assertTrue(edited["numerics"]["passed"])
        self.assertEqual(edited["trainer"]["updates"], 2)
        self.assertEqual(edited["profile"]["graph"], "TextTrainer.train_step")
        self.assertEqual(edited["profile"]["source"], "torch_cpu")
        self.assertEqual(edited["baseline_units"] - edited["work_units"], 1)

        def calls(data):
            return next(row["count"] for row in data["profile"]["ops"] if row["name"] == "mm")

        self.assertEqual(calls(original) - calls(edited), edited["profile"]["steps"])

    def test_same_node_count_is_measured(self):
        data = self.measure(INPLACE)
        self.assertEqual(data["baseline_units"], data["work_units"])
        self.assertGreater(data["audit"]["hits"][0], 0)
        self.assertTrue(data["trainer"]["loss_grad_update_equal"])
        self.assertTrue(data["numerics"]["input_grad_equal"])
        for name in ("cpu", "reference"):
            samples = data[name + "_step_us"]
            self.assertEqual(len(samples), 20)
            self.assertGreater(min(samples), 0)
            self.assertEqual(median(samples), data[name + "_step_median_us"])
            self.assertGreater(data[name + "_allocation_bytes"], 0)
