"""Check the graph evidence passed to the external optimizer."""
import json
from types import SimpleNamespace
import unittest

from graph_rsi.tools.graph.evidence import graph_summary

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "需要 PyTorch FX")
class EvidenceTest(unittest.TestCase):
    def test_trace_includes_axes_and_metadata_without_changing_result(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        x = torch.randn(4, 7)
        gm = make_fx(lambda t: t.transpose(0, 1).transpose(-1, -2).clone())(x)
        before = gm.code
        summary = graph_summary(gm)
        self.assertEqual(summary["calls"], 3)
        self.assertEqual(summary["dependencies"], 2)
        pair = summary["samples"][0]
        self.assertTrue(pair["adjacent"])
        self.assertEqual(pair["producer"]["axes"], [0, 1])
        self.assertEqual(pair["producer"]["shape"], [7, 4])
        self.assertEqual(pair["consumer"]["axes"], [-1, -2])
        self.assertTrue(pair["consumer"]["aliases"])
        self.assertFalse(pair["consumer"]["writes"])
        self.assertEqual(pair["consumer"]["dtype"], "torch.float32")
        self.assertEqual(gm.code, before)
        self.assertTrue(torch.equal(gm(x), x))

    def test_symbolic_shapes_are_anonymous_and_do_not_add_guards(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        gm = make_fx(lambda t: t.exp().sin(), tracing_mode="symbolic")(torch.randn(3, 7))
        env = gm.shape_env
        before = len(env.guards)
        sample = graph_summary(gm)["samples"][0]
        self.assertEqual(sample["consumer"]["shape"], ["?", "?"])
        self.assertEqual(len(env.guards), before)

    def test_count_unique_edges_not_argument_occurrences_or_execution_order(self):
        g = torch.fx.Graph()
        x = g.placeholder("x")
        a = g.call_function(torch.ops.aten.relu.default, (x,))
        g.call_function(torch.ops.aten.tanh.default, (x,))
        b = g.call_function(torch.ops.aten.add.Tensor, (a, a))
        b.meta["autograd_backward"] = True
        g.output((a, b))
        summary = graph_summary(torch.fx.GraphModule({}, g))
        self.assertEqual(summary["dependencies"], 1)
        self.assertEqual(summary["edges"], [dict(producer="aten.relu.default", consumer="aten.add.Tensor",
                                                  count=1, adjacent=0)])
        self.assertEqual(summary["samples"][0]["producer"]["users"], 2)
        self.assertTrue(summary["samples"][0]["consumer"]["backward"])

    def test_hide_names_values_and_untrusted_targets(self):
        class PrivateTarget:
            def __str__(self):
                raise AssertionError("must not stringify an unknown target")

            __repr__ = __str__

            def __call__(self, x):
                raise AssertionError("must not execute a target")

        g = torch.fx.Graph()
        x = g.placeholder("private_name")
        a = g.call_function(torch.ops.aten.relu.default, (x,))
        a.meta.update(val=torch.tensor([1234567.0]), stack_trace="private/path", comm_type="private")
        b = g.call_function(torch.ops.aten.neg.default, (a,))
        c = g.call_method("private_method", (b, "private command"))
        d = g.call_function(torch.ops.aten.relu.default, (c,))
        d.target = PrivateTarget()
        g.output(d)
        summary = graph_summary(SimpleNamespace(graph=g))
        text = json.dumps(summary, allow_nan=False)
        self.assertNotIn("private", text)
        self.assertNotIn("1234567", text)
        self.assertIn({"op": "other", "count": 2}, summary["operators"])

    def test_bounded_examples_keep_rare_adjacent_transposes(self):
        g = torch.fx.Graph()
        x = g.placeholder("x")
        ops = torch.ops.aten
        for _ in range(50):
            for op in (ops.neg, ops.sin, ops.exp, ops.sqrt, ops.relu, ops.ceil, ops.tanh, ops.floor,
                       ops.cos, ops.abs, ops.round, ops.log, ops.sigmoid, ops.trunc):
                x = g.call_function(op.default, (x,))
        x = g.call_function(ops.transpose.int, (x, 0, 1))
        g.output(g.call_function(ops.transpose.int, (x, 1, 0)))
        summary = graph_summary(SimpleNamespace(graph=g))
        self.assertEqual(summary["calls"], 702)
        self.assertLessEqual(len(summary["operators"]), 12)
        self.assertLessEqual(len(summary["edges"]), 12)
        self.assertLessEqual(len(summary["samples"]), 4)
        self.assertLess(len(json.dumps(summary)), 8192)
        self.assertEqual(summary["samples"][0]["producer"]["axes"], [0, 1])
        self.assertEqual(summary["samples"][0]["consumer"]["axes"], [1, 0])
