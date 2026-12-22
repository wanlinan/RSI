"""CPU checks of the DSV4.1 mHC rewrite, including its actual derivative graph."""
from pathlib import Path
import unittest

from graph_rsi.tools.graph.codepass import transform

try:
    import torch
    from torch.fx.experimental.proxy_tensor import make_fx
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


SOURCE = (Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/dsv41/sinkhorn.py").read_bytes()


def fixture(iterations=20, tokens=32):
    def joint(x, grad):
        y = x.softmax(-1) + 1e-6
        for axis in [-2] + [-1, -2] * (iterations - 1):
            y = y / (y.sum(axis, keepdim=True) + 1e-6)
        return y, torch.autograd.grad(y, x, grad)[0]

    rng = torch.Generator().manual_seed(2026)
    x = torch.randn((1, tokens, 4, 4), generator=rng, requires_grad=True)
    grad = torch.randn(x.shape, generator=rng)
    gm = make_fx(joint)(x, grad)
    # Model the AC copy of the normalization followed by its original VJP.
    divisions = [n for n in gm.graph.nodes if n.target is torch.ops.aten.div.Tensor]
    for n in gm.graph.nodes:
        n.meta["autograd_backward"] = True
    for n in divisions[:2 * iterations - 1]:
        n.meta["ac_recomputed"] = True
    return gm, (x, grad), divisions


@unittest.skipIf(torch is None, "Requires PyTorch FX")
class SinkhornPassTest(unittest.TestCase):
    def test_agent_layer_after_recomputation(self):
        raw = (Path(__file__).resolve().parents[1] /
               "examples/hyperinfrarsi/dsv41/agent_norm_grad.py").read_bytes()
        gm, inputs, divisions = fixture(tokens=1152)
        nodes = list(gm.graph.nodes)
        for n in nodes[:nodes.index(divisions[38]) + 1]:
            n.meta["ac_recomputed"] = True
        before = gm(*inputs)
        audit = transform(gm, [raw])
        self.assertIn("aten.sub.Tensor", audit["edits"][0]["targets"])
        self.assertIn("aten.div.Tensor", audit["edits"][0]["targets"])
        for actual, expected in zip(gm(*inputs), before, strict=True):
            self.assertTrue(torch.equal(actual.view(torch.int32), expected.view(torch.int32)))
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(gm, [raw])
        other, _, _ = fixture(tokens=32)
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(other, [raw])

    def test_exact_value_and_derivative_after_reuse(self):
        gm, inputs, divisions = fixture(tokens=1152)
        before = gm(*inputs)
        audit = transform(gm, [SOURCE])
        after = gm(*inputs)
        self.assertEqual(audit["hits"], [76])  # 38 removed calls and 38 rewired users.
        self.assertEqual(len(divisions) - sum(n.target is torch.ops.aten.div.Tensor for n in gm.graph.nodes), 38)
        for actual, expected in zip(after, before, strict=True):
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(actual.signbit(), expected.signbit()))
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(gm, [SOURCE])

    def test_non_equivalent_or_escaping_quotients_are_preserved(self):
        for case in ("denominator", "phase", "comm", "missing_meta", "escape", "alias", "write"):
            with self.subTest(case=case):
                gm, _, divisions = fixture(iterations=2)
                first = divisions[1]
                duplicate = next(n for n in divisions[3:] if n.args == first.args)
                user, = duplicate.users
                if case == "denominator":
                    duplicate.args = (duplicate.args[0], divisions[0].args[1])
                elif case == "phase":
                    first.meta.pop("ac_recomputed")
                elif case == "comm":
                    duplicate.meta["comm_type"] = "all_reduce"
                elif case == "missing_meta":
                    first.meta.pop("val")
                elif case == "escape":
                    output = next(n for n in gm.graph.nodes if n.op == "output")
                    output.args = ((*output.args[0], duplicate),)
                else:
                    with gm.graph.inserting_before(duplicate):
                        if case == "alias":
                            gm.graph.call_function(torch.ops.aten.alias.default, (first,))
                        else:
                            gm.graph.call_function(torch.ops.aten.zero_.default, (first.args[1],))
                try:
                    transform(gm, [SOURCE])
                except ValueError as exc:
                    self.assertEqual(str(exc), "no_effect")
                self.assertIs(user.args[0], duplicate)
                self.assertIn(duplicate, list(gm.graph.nodes))
