"""The transpose demo runs one CPU graph inside a simulated distributed trial."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from graph_rsi.backends.simulation.demo import Demo, example_profile, transpose_profile
from graph_rsi.legacy.campaign import NoEffect
from graph_rsi.legacy.policy import baseline, designs

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


class TransposeDemoTest(unittest.TestCase):
    def setUp(self):
        self.system = Demo({"world_size": 2, "steps": 3}, "transpose")
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def trial(self, spec):
        self.system.execute(self.path, spec, 60)
        return [json.loads((self.path / f"rank-{i}.json").read_text(encoding="utf8")) for i in range(2)]

    def test_torch_dependency_only_for_transpose(self):
        ordinary = Demo(self.system.contract)
        with patch.dict("sys.modules", {"torch": None}):
            ordinary.check(30)
            self.assertEqual(ordinary.default_profile(), example_profile())
            ordinary.execute(self.path, baseline(), 30)
            self.assertEqual(self.system.default_profile(), transpose_profile())
            with self.assertRaisesRegex(RuntimeError, "PyTorch"):
                self.system.check(30)

    def test_reject_unverifiable_native_switches(self):
        for change in [dict(fsdp_allgather_prefetch=True), dict(fsdp_overlap_grad_reduce=True),
                       dict(fsdp_bucketing=True), dict(aclgraph_mode="static")]:
            with self.subTest(change=change), self.assertRaises(NoEffect):
                self.trial(dict(baseline(), **change))
        self.assertFalse(list(self.path.glob("rank-*.json")))

    @unittest.skipIf(torch is None, "需要 PyTorch FX")
    def test_real_graph_evidence_and_identical_synthetic_rank_metrics(self):
        self.system.check(30)
        before = self.trial(baseline())
        evidence = before[0]["audit"]
        self.assertEqual(evidence["before"], evidence["after"])
        self.assertEqual(evidence["graph"]["samples"][0]["producer"]["axes"], [-1, 0])
        rules = designs(self.system.default_profile(), evidence["opportunities"])
        self.assertEqual(rules, [dict(kind="inverse_transpose", op="aten.transpose.int", span=1)])
        after = self.trial(dict(baseline(), rules=rules))
        for initial, candidate in zip(before, after):
            self.assertEqual(initial["steps"], candidate["steps"])
            audit = candidate["audit"]
            self.assertEqual(audit["before"], evidence["before"])
            self.assertNotEqual(audit["before"], audit["after"])
            self.assertEqual(audit["native"], {})
            self.assertEqual(audit["hits"], [1])
            self.assertEqual(len(audit["edits"][0]["removed"]), 2)
            self.assertEqual(audit["remaining"], [])
            self.assertTrue(audit["cpu_check"]["loss_equal"])
            self.assertTrue(audit["cpu_check"]["grad_equal"])
            self.assertTrue(audit["cpu_check"]["simulated_rank_metrics"])

    @unittest.skipIf(torch is None, "需要 PyTorch FX")
    def test_bad_gradient_is_rejected_before_simulating_ranks(self):
        def broken(x):
            return x.relu().square().mean(), torch.zeros_like(x)

        with patch("graph_rsi.tools.graph.passes.ProfilePass.run", return_value=broken):
            with self.assertRaisesRegex(ValueError, "grad"):
                self.trial(baseline())
        self.assertFalse(list(self.path.glob("rank-*.json")))
