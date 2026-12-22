"""A reviewed, profile-guided extension on synthetic and traced joint graphs."""
import json
import unittest
from unittest.mock import patch

from graph_rsi.legacy.generated_passes import REGISTRY, inverse_transpose
from graph_rsi.tools.graph.passes import ProfilePass
from graph_rsi.legacy.policy import baseline, designs, validate_spec

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


RULE = dict(kind="inverse_transpose", op="aten.transpose.int", span=1)


def rewrite(gm, *rules):
    audit = {}
    ProfilePass(rules, audit).run(gm, None)
    gm.graph.lint()
    json.dumps(audit, allow_nan=False)
    return audit


def graph(case=None):
    g = torch.fx.Graph()
    x = g.placeholder("x")
    x.meta["val"] = torch.empty((3, 3, 3), device="meta")
    aten = torch.ops.aten
    a = g.call_function(aten.transpose.int, (x, -1, 0))
    a.meta["val"] = x.meta["val"].transpose(-1, 0)
    if case == "intervening":
        g.call_function(aten.neg.default, (x,))
    dims = {"different": (0, 1), "bool": (False, 2), "invalid": (-3, 5), "equal": (2, 2)}
    b = g.call_function(aten.transpose.int, (a, *dims.get(case, (0, 2))))
    b.meta["val"] = a.meta["val"].transpose(0, 2)
    if case in ("ac_recomputed", "autograd_backward", "comm_type", "fsdp_bucket_id", "fsdp_compute_dtype"):
        b.meta[case] = True
    elif case == "missing":
        del a.meta["val"]
    elif case == "strides":
        a.meta["val"] = a.meta["val"].contiguous()
    elif case == "dtype":
        b.meta["val"] = b.meta["val"].double()
    elif case == "real":
        x.meta["val"] = torch.empty((3, 3, 3))
    elif case == "kwargs":
        a.kwargs = {"dim0": -1}
    if case == "output":
        g.output(b)
    else:
        op = {"mutation": aten.neg_.default, "alias": aten.detach.default}.get(case, aten.neg.default)
        y = g.call_function(op, (b,))
        other = {"share_source": x, "share_first": a, "share_second": b}.get(case)
        g.output(y if other is None else (y, other))
    return torch.fx.GraphModule({}, g)


class RegistryTest(unittest.TestCase):
    def test_static_selection_and_validation(self):
        self.assertIs(REGISTRY[RULE["kind"]], inverse_transpose)
        sites = [dict(kind=RULE["kind"], op=RULE["op"], count=1)]
        self.assertEqual(designs(dict(ops=[], comm_fraction=None), sites), [])
        validate_spec(dict(baseline(), rules=[RULE]))
        for change in (dict(op="aten.transpose_.default"), dict(kind="./inverse_transpose"),
                       dict(module="extra.py"), dict(span=0), dict(span=True), dict(span=65)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_spec(dict(baseline(), rules=[dict(RULE, **change)]))


@unittest.skipIf(torch is None, "需要 PyTorch FX")
class InverseTransposeTest(unittest.TestCase):
    def test_reject_extension_claiming_an_unaudited_edit(self):
        with patch.object(inverse_transpose, "apply", return_value=1), self.assertRaises(ValueError):
            rewrite(graph(), RULE)

        def only_note(gm, span, note):
            node = next(iter(gm.graph.nodes))
            note(node, node)
            return 1

        with patch.object(inverse_transpose, "apply", only_note), self.assertRaises(ValueError):
            rewrite(graph(), RULE)

    def test_real_joint_graph_inventory_rewrite_and_gradient(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def joint(x):
            v = x.transpose(-1, 0).transpose(0, 2)
            loss = v.relu().square().sum()
            return loss, torch.autograd.grad(loss, x)[0]

        x = torch.arange(-12., 12.).reshape(2, 3, 4).requires_grad_()
        gm = make_fx(joint)(x)
        scan = rewrite(gm)
        profile = dict(ops=[dict(name="Transpose", share=.2)], comm_fraction=0)
        rules = designs(profile, scan["opportunities"])
        self.assertEqual([rule["kind"] for rule in rules], [RULE["kind"]])
        audit = rewrite(gm, *rules)
        self.assertEqual(audit["hits"], [1])
        self.assertNotEqual(audit["before"], audit["after"])
        self.assertEqual(audit["edits"][0]["axes"], [0, 2])
        removed = audit["edits"][0]["removed"]
        self.assertEqual(len(removed), 2)
        self.assertFalse(set(removed).intersection(n.name for n in gm.graph.nodes))
        self.assertEqual(inverse_transpose.count(gm), 0)
        for sample in (x, x.neg().detach().requires_grad_()):
            for actual, expected in zip(gm(sample), joint(sample), strict=True):
                self.assertTrue(torch.equal(actual, expected))
                self.assertEqual(actual.stride(), expected.stride())

    def test_skip_ambiguous_metadata_aliasing_and_invalid_dims(self):
        self.assertEqual(inverse_transpose.count(graph()), 1)
        for case in ("different", "bool", "invalid", "equal", "ac_recomputed", "autograd_backward",
                     "comm_type", "fsdp_bucket_id", "fsdp_compute_dtype", "missing", "strides", "dtype", "real",
                     "kwargs", "intervening", "output", "mutation", "alias", "share_source",
                     "share_first", "share_second"):
            with self.subTest(case=case):
                gm = graph(case)
                self.assertEqual(inverse_transpose.count(gm), 0)
                audit = rewrite(gm, RULE)
                self.assertEqual(audit["hits"], [0])
                self.assertEqual(audit["before"], audit["after"])
                self.assertEqual(audit["edits"], [])

    def test_symbolic_shapes_are_not_specialized(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def fn(x):
            return x.transpose(0, 1).transpose(1, 0).neg()

        gm = make_fx(fn, tracing_mode="symbolic")(torch.empty(3, 4))
        self.assertEqual(inverse_transpose.count(gm), 0)

    def test_span_limits_actual_edits_and_preserves_output(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def branch(x):
            return x.transpose(1, 0).transpose(-2, 1).neg()

        x = torch.arange(6.).reshape(2, 3).t()
        gm = make_fx(lambda a, b: branch(a) + branch(b))(x, x.clone())
        expected = gm(x, x)
        self.assertEqual(inverse_transpose.count(gm), 2)
        for remaining in (1, 0):
            audit = rewrite(gm, RULE)
            self.assertEqual(audit["hits"], [1])
            self.assertEqual(inverse_transpose.count(gm), remaining)
            self.assertTrue(torch.equal(gm(x, x), expected))
        self.assertEqual(rewrite(gm, RULE)["hits"], [0])
