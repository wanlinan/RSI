"""Runtime implementations use the same frozen source on all training paths."""
import importlib.util
import unittest

from graph_rsi.tools.graph import codepass, review


KERNEL = """import torch
targets = ("first", "last")
def kernel(x):
    return torch.ops.aten.clamp_min.default(x, 0)
"""

PASS = """import torch
def rewrite(gm):
    for n in gm.graph.nodes:
        if n.name == "middle":
            n.target = torch.ops.aten.neg.default
"""


class RuntimeReviewTests(unittest.TestCase):
    def test_npu_compute_only(self):
        fused = KERNEL.replace("aten.clamp_min.default(x, 0)", "npu.npu_fast_gelu.default(x)")
        review.review_authored(fused.encode())
        for target in ("npu_all_reduce", "npu_fast_gelu.out", "npu_fast_gelu_"):
            with self.assertRaises(ValueError):
                review.review_authored(fused.replace("npu_fast_gelu", target).encode())

    def test_mixed_chain(self):
        review.review_authored(KERNEL.encode())
        self.assertEqual(review.runtime_targets(KERNEL.encode()), ("first", "last"))
        self.assertEqual(review.runtime_targets(PASS.encode()), ())
        raw = review.pack([PASS, KERNEL])
        self.assertEqual(review.unpack(raw), [PASS.encode(), KERNEL.encode()])
        with self.assertRaises(ValueError):
            review.unpack(raw.replace(b"clamp_min", b"relu", 1))

    def test_invalid_declarations_and_effects(self):
        for source in (
            KERNEL.replace('("first", "last")', '()'),
            KERNEL.replace('("first", "last")', '["first"]'),
            KERNEL.replace('"last"', '"first"'),
            KERNEL.replace('"last"', '"bad name"'),
            KERNEL.replace('"last"', 'str(42)'),
            KERNEL.replace("kernel", "other"),
            KERNEL.replace("return", "return None #"),
            KERNEL.replace("return", "pass #"),
            KERNEL + "def rewrite(gm): pass",
            KERNEL + "def targets(): pass",
            KERNEL + "targets = ('last',)",
            KERNEL.replace("clamp_min", "clamp_min_"),
            KERNEL.replace("clamp_min", "rand"),
            KERNEL.replace("return", "x[0] = 1; return"),
            KERNEL.replace("return", "x += 1; return"),
            KERNEL.replace("(x, 0)", "(x, 0, out=x)"),
            KERNEL.replace("import torch", "import os"),
        ):
            with self.subTest(source=source), self.assertRaises(ValueError):
                review.review_authored(source.encode())


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires CPU PyTorch")
class RuntimeExecutionTests(unittest.TestCase):
    @staticmethod
    def graph():
        import torch
        graph = torch.fx.Graph()
        x = graph.placeholder("x")
        for name, op in (("first", "relu"), ("middle", "abs"), ("last", "relu")):
            x = graph.create_node("call_function", getattr(torch.ops.aten, op).default, (x,), name=name)
        graph.output(x)
        return torch.fx.GraphModule({}, graph)

    def test_kernel_runs_and_matches_comparison(self):
        import torch
        from graph_rsi.backends.npu.worker import _compare

        layers = review.unpack(review.pack([KERNEL]))
        gm = self.graph()
        values = torch.tensor([-2.0, 3.0])
        expected = gm(values)
        report = codepass.transform(gm, layers)
        self.assertEqual(report["hits"], [2])
        self.assertEqual(report["edits"][0]["changed"], ["first", "last"])
        self.assertIn("graph_pass_", gm.code)
        torch.testing.assert_close(gm(values), expected)
        other = self.graph()
        measured = _compare(other, layers, {}, codepass._fingerprint(other))
        self.assertEqual(measured["after"], report["after"])
        torch.testing.assert_close(other(values), expected)

    def test_inherited_mixed_chain_invokes_kernel(self):
        import torch
        raw = review.pack([PASS, KERNEL.replace("x, 0", "x, 2")])
        gm = self.graph()
        report = codepass.transform(gm, review.unpack(raw))
        self.assertEqual(report["hits"], [1, 2])
        values = torch.tensor([-2.0, 3.0])
        torch.testing.assert_close(gm(values), torch.tensor([2.0, 2.0]))
        namespace = {}
        exec(raw, namespace)
        other = self.graph()
        namespace["rewrite"](other)
        self.assertEqual(codepass._fingerprint(other), report["after"])

    def test_rejects_partial_hits_aliases_mutations_and_communication(self):
        import torch
        for mode in ("missing", "input", "alias", "mutation", "collective", "signature"):
            gm = self.graph()
            node = next(n for n in gm.graph.nodes if n.name == "last")
            layer = KERNEL
            if mode == "missing":
                layer = KERNEL.replace('"last"', '"missing"')
            elif mode == "input":
                layer = KERNEL.replace('"last"', '"x"')
            elif mode == "alias":
                node.target = torch.ops.aten.alias.default
            elif mode == "mutation":
                node.target = torch.ops.aten.relu_.default
            elif mode == "collective":
                node.meta["comm_type"] = "fsdp_all_gather"
            elif mode == "signature":
                layer = KERNEL.replace("kernel(x)", "kernel(x, y)")
            before = codepass._fingerprint(gm)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                codepass.transform(gm, [layer.encode()])
            self.assertEqual(before, codepass._fingerprint(gm))


if __name__ == "__main__":
    unittest.main()
