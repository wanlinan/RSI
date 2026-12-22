"""Trusted Python passes on FX and, optionally, HyperParallel's native compiler."""
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from graph_rsi.tools.graph.codepass import code_pass, transform

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


# Two independent, fixture-specific files. The second requires the first's edit.
REUSE = b"""
import torch

def rewrite(gm):
    seen = {}
    for n in list(gm.graph.nodes):
        if n.target is torch.ops.aten.mm.default:
            if n.args in seen:
                n.replace_all_uses_with(seen[n.args])
                gm.graph.erase_node(n)
            else:
                seen[n.args] = n
"""

DOUBLE = b"""
import torch

def rewrite(gm):
    for n in gm.graph.nodes:
        if (n.target is torch.ops.aten.add.Tensor and n.args[0] is n.args[1]
                and n.kwargs.get("alpha", 1) == 1):
            n.target = torch.ops.aten.mul.Scalar
            n.args, n.kwargs = (n.args[0], 2.0), {}
    return gm
"""


def graph():
    g = torch.fx.Graph()
    x, y = g.placeholder("x"), g.placeholder("y")
    left = g.call_function(torch.ops.aten.mm.default, (x, y))
    right = g.call_function(torch.ops.aten.mm.default, (x, y))
    left.name, right.name = "left", "right"
    total = g.call_function(torch.ops.aten.add.Tensor, (left, right), {"alpha": 1})
    g.output((total, {"rhs": right}))
    return torch.fx.GraphModule({}, g)


def edit(line):
    return ("def rewrite(gm):\n    x, y, a, b, total, out = gm.graph.nodes\n    " + line).encode()


@unittest.skipIf(torch is None, "Requires PyTorch FX")
class PythonPassTest(unittest.TestCase):
    def test_example_passes_only_share_the_same_forward_product(self):
        examples = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/python"
        aten = torch.ops.aten
        for filename in ("codex_generated.py", "share_projection.py"):
            source = (examples / filename).read_bytes()
            for case in ("same", "swapped", "extra_user", "autograd_backward", "ac_recomputed"):
                with self.subTest(filename=filename, case=case):
                    g = torch.fx.Graph()
                    x, y = g.placeholder("x"), g.placeholder("y")
                    first = g.call_function(aten.mm.default, (x, y))
                    feature = g.call_function(aten.tanh.default, (first,))
                    operands = (y, x) if case == "swapped" else (x, y)
                    other = g.call_function(aten.mm.default, operands)
                    gate = g.call_function(aten.gt.Scalar, (other, 0.25))
                    product = g.call_function(aten.mul.Tensor, (feature, gate))
                    for node in g.nodes:
                        dtype = torch.bool if node is gate else torch.float32
                        node.meta["val"] = torch.empty((512, 512), dtype=dtype)
                    if case in ("autograd_backward", "ac_recomputed"):
                        other.meta[case] = True
                    g.output((product, other) if case == "extra_user" else product)
                    gm = torch.fx.GraphModule({}, g)
                    if case == "same":
                        transform(gm, [source])
                        self.assertIs(gate.args[0], first)
                        self.assertNotIn(other, list(g.nodes))
                    else:
                        with self.assertRaisesRegex(ValueError, "no_effect"):
                            transform(gm, [source])
                        self.assertIs(gate.args[0], other)

    def test_ordered_source_bytes_rewire_nested_output_and_recompile(self):
        gm = graph()
        inputs = (torch.randn(2, 3), torch.randn(3, 2))
        expected = gm(*inputs)
        baseline = transform(gm, [])
        self.assertEqual(baseline["before"], baseline["after"])
        self.assertEqual(baseline["hits"], [])
        self.assertEqual(baseline["edits"], [])
        audit = transform(gm, [REUSE, DOUBLE])
        self.assertEqual(audit, transform(graph(), [REUSE, DOUBLE]))
        self.assertEqual(audit["before"], baseline["before"])
        self.assertNotEqual(audit["before"], audit["after"])
        first, second = audit["edits"]
        self.assertEqual(first["sha256"], hashlib.sha256(REUSE).hexdigest())
        self.assertEqual(first["after"], second["before"])
        self.assertIn("aten.mm.default", first["targets"])
        self.assertIn("aten.mul.Scalar", second["targets"])
        self.assertEqual(audit["hits"], [3, 1])
        self.assertEqual(audit["graph"][-2]["args"], [{"node": "left"}, 2.0])
        self.assertEqual(audit["graph"][-2]["kwargs"], {})
        torch.testing.assert_close(gm(*inputs), expected)
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(graph(), [DOUBLE, REUSE])
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(graph(), [REUSE, REUSE])
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(graph(), [edit("a.args = (y, x)"), edit("a.args = (x, y)")])

    def test_graph_context_only_exports_structure_and_safe_constants(self):
        class Opaque:
            def __repr__(self):
                raise AssertionError("Must not render arbitrary metadata")

        gm = graph()
        x, _, a, _, _, _ = gm.graph.nodes
        x.meta.update(val=torch.full((2, 3), 98172345.), comm_group=Opaque())
        a.meta.update(autograd_backward=True, ac_recomputed=True, comm_type="fsdp_all_gather")
        data = transform(gm, [])
        self.assertNotIn("98172", json.dumps(data["graph"], allow_nan=False))
        x, _, a, _, total, _ = data["graph"]
        self.assertEqual((x["shape"], x["stride"], x["dtype"]), ([2, 3], [3, 1], "torch.float32"))
        self.assertEqual(x["users"], ["left", "right"])
        self.assertEqual(a["inputs"], ["x", "y"])
        self.assertEqual((a["phase"], a["recomputed"], a["comm_type"]), ("backward", True, "fsdp_all_gather"))
        self.assertFalse(a["aliases"])
        self.assertEqual(total["kwargs"], {"alpha": 1})

    def test_rewiring_order_and_scalar_only_changes_have_distinct_fingerprints(self):
        fingerprints = set()
        for line in ("a.args = (y, x)", "if a.name == 'left': b.append(a)",
                     "total.kwargs = {'alpha': 0.0}", "total.kwargs = {'alpha': -0.0}"):
            with self.subTest(line=line):
                audit = transform(graph(), [edit(line)])
                self.assertGreater(audit["hits"][0], 0)
                fingerprints.add(audit["after"])
        self.assertEqual(len(fingerprints), 4)

    def test_reject_invalid_noop_and_unstable_passes(self):
        for source, message in [
            ("not_a_file.py", "bytes"),
            (b"x = 1", "rewrite"),
            (edit("return 1"), "in place"),
            (edit("return gm"), "no_effect"),
            (edit("total.name = 'renamed'"), "no_effect"),
            (edit("x.name = 'renamed'"), "interface"),
            (edit("y.append(x)"), "interface"),
            (edit("out.args = ([total, {'rhs': b}],)"), "interface"),
            (edit("x.meta['comm_type'] = 'other'"), "metadata"),
            (edit("total.kwargs = {'alpha': -total.kwargs['alpha']}"), "idempotent"),
        ]:
            with self.subTest(source=source), self.assertRaisesRegex(ValueError, message):
                transform(graph(), [source])
        with self.assertRaises(RuntimeError):
            transform(graph(), [edit("a.args = (total, y)")])

    @unittest.skipUnless(os.environ.get("HP_ROOT"), "Set HP_ROOT for the native compiler")
    def test_native_hook_restores_pipeline_and_preserves_training(self):
        root = Path(os.environ["HP_ROOT"]).resolve(strict=True)
        with patch.object(sys, "path", [str(root), *sys.path]):
            from hyper_parallel.compile import GraphCompiler, PassConfig
            from hyper_parallel.compile.passes.pipeline import PassPipeline

        class Tiny(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.ones(3, 2))

            def forward(self, x):
                return (torch.mm(x, self.weight) + torch.mm(x, self.weight)).square().mean()

        def compiler(model):
            config = PassConfig(fsdp_enabled=False, enable_overlap=False,
                                fsdp_allgather_prefetch=False, fsdp_overlap_grad_reduce=False)
            return GraphCompiler(model, lambda m, *, x: m(x), config, device=torch.device("cpu"))

        original = PassPipeline.build
        x = torch.arange(6.).view(2, 3)
        baseline, model = Tiny(), Tiny()
        reference = compiler(Tiny())
        with code_pass(reference, []) as capture:
            reference.compile(x=x)
        candidate = compiler(model)
        with code_pass(candidate, [REUSE, DOUBLE]) as audit:
            loss, _ = candidate.forward_backward(x=x)
        self.assertIs(PassPipeline.build, original)
        self.assertEqual(audit["before"], capture["after"])
        self.assertEqual(len(audit["hits"]), 2)
        expected = baseline(x)
        expected.backward()
        self.assertTrue(torch.equal(loss, expected))
        self.assertTrue(torch.equal(model.weight.grad, baseline.weight.grad))
        with self.assertRaisesRegex(ValueError, "fresh"), code_pass(candidate, []):
            pass
        failed = compiler(Tiny())
        with self.assertRaisesRegex(ValueError, "no_effect"), code_pass(failed, [b"def rewrite(gm): pass"]):
            failed.compile(x=x)
        self.assertIs(PassPipeline.build, original)
