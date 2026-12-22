"""Exercise graph rewrites with PyTorch FX on CPU, no distributed runtime."""
import json
import unittest

from graph_rsi.tools.graph.passes import ProfilePass

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def rule(kind, span=4):
    op = {"reuse": "aten.mul.Tensor", "sink": "_c10d_functional.wait_tensor.default",
          "commute": "aten.index_select.default"}[kind]
    return {"kind": kind, "op": op, "span": span}


def transform(gm, *rules):
    audit = {}
    ProfilePass(rules, audit).run(gm, None)
    gm.graph.lint()
    json.dumps(audit, allow_nan=False)
    return audit


def duplicate_graph(barrier=None):
    g = torch.fx.Graph()
    x, y = g.placeholder("x"), g.placeholder("y")
    aten = torch.ops.aten
    a = g.call_function(aten.mul.Tensor, (x, y))
    left = g.call_function(aten.neg.default, (a,))
    if barrier == "mutation":
        g.call_function(aten.neg_.default, (x,))
    b = g.call_function(aten.mul.Tensor, (x, y))
    if barrier in ("ac_recomputed", "autograd_backward", "fsdp_bucket_id"):
        b.meta[barrier] = True
    if barrier == "escape":
        g.output((left, b))
    elif barrier == "view":
        view = g.call_function(aten.view.default, (b, [-1]))
        g.output((left, view))
    else:
        g.output(g.call_function(aten.sub.Tensor, (left, b)))
    return torch.fx.GraphModule({}, g)


def wait_graph(tag="fsdp_all_gather", barrier=None):
    g = torch.fx.Graph()
    x = g.placeholder("x")
    ops, aten = torch.ops._c10d_functional, torch.ops.aten
    if tag == "fsdp_reduce_scatter":
        launch = g.call_function(ops.reduce_scatter_tensor.default, (x, "sum", 2, "group"))
    else:
        # Native FSDPPass uses packets. FsdpBucketingPass uses the overload.
        launch = g.call_function(ops.all_gather_into_tensor, (x, 2, "group"))
    launch.meta["comm_type"] = tag
    wait = g.call_function(ops.wait_tensor.default if tag == "fsdp_reduce_scatter" else ops.wait_tensor, (launch,))
    if barrier == "mutation":
        g.call_function(aten.neg_.default, (x,))
    if barrier == "collective":
        g.call_function(ops.all_gather_into_tensor.default, (x, 2, "group"))
    op = g.call_function(aten.neg.default, (wait if barrier == "consumer" else x,))
    if barrier == "phase":
        op.meta["autograd_backward"] = True
    if barrier == "shared":
        g.call_function(aten.neg.default, (launch,))
    second = g.call_function(aten.relu.default, (op,))
    consumer = g.call_function(aten.abs.default, (wait,))
    g.output((second, consumer))
    return torch.fx.GraphModule({}, g), (launch, wait, op, second, consumer)


def cast_graph(cast_first, rows, indices, dim=0, extra=False):
    g = torch.fx.Graph()
    x, ids = g.placeholder("x"), g.placeholder("ids")
    cast, select = torch.ops.aten._to_copy.default, torch.ops.aten.index_select.default
    x.meta["val"] = torch.empty(rows, 4, device="meta")
    ids.meta["val"] = torch.empty(indices, dtype=torch.int64, device="meta")
    kwargs = {"dtype": torch.float16}
    if extra:
        kwargs["non_blocking"] = True

    def stage(node, use_cast):
        if use_cast:
            new = g.call_function(cast, (node,), kwargs)
            value = cast(node.meta["val"], **kwargs)
        else:
            new = g.call_function(select, (node, dim, ids))
            value = select(node.meta["val"], dim, ids.meta["val"])
        new.meta.update(val=value, tensor_meta=None)
        return new

    a = stage(x, cast_first)
    b = stage(a, not cast_first)
    g.output(b)
    return torch.fx.GraphModule({}, g), a, b


@unittest.skipIf(torch is None, "需要 PyTorch FX")
class ProfilePassTest(unittest.TestCase):
    def test_mine_a_chain_from_the_real_graph_and_recheck_the_indices(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        from graph_rsi.legacy.policy import designs

        def joint(x, i, j):
            a = x.float().index_select(0, i)
            b = x.float().index_select(0, j)
            return a + b

        x = torch.arange(48, dtype=torch.bfloat16).reshape(12, 4)
        i = torch.tensor([1, 1, 3, 8], dtype=torch.long)
        same = make_fx(lambda x, i: joint(x, i, i))(x, i)
        inventory = transform(same)["opportunities"]
        rules = designs(dict(ops=[dict(name="GatherV3", share=.4)], comm_fraction=0), inventory)
        decision = next(r for r in rules if r["kind"] == "chain")
        self.assertEqual(decision["pattern"], ["aten._to_copy.default", "aten.index_select.default"])
        audit = transform(same, decision)
        self.assertEqual(audit["hits"], [1])
        self.assertEqual(len(audit["edits"][0]["removed"]), 2)
        self.assertTrue(torch.equal(joint(x, i, i), same(x, i)))
        # Same shape and same values at tracing time do not imply identity.
        different = make_fx(joint)(x, i, i.clone())
        self.assert_unchanged(different, decision)

    def assert_unchanged(self, gm, edit):
        audit = transform(gm, edit)
        self.assertEqual(audit["hits"], [0])
        self.assertEqual(audit["before"], audit["after"])
        self.assertEqual(audit["edits"], [])

    def test_scan_then_reuse_and_recompile(self):
        gm = duplicate_graph()
        gm.meta["fsdp_grad_overlap"] = {"launches_advanced": 2}
        scan = transform(gm)
        self.assertEqual(scan["before"], scan["after"])
        self.assertEqual(scan["opportunities"], [{"kind": "reuse", "op": "aten.mul.Tensor", "count": 1}])
        self.assertEqual(scan["native"], gm.meta)
        inputs = torch.arange(5.), torch.arange(5.) + 1
        expected = gm(*inputs)
        audit = transform(gm, rule("reuse", 2))
        self.assertEqual(audit["hits"], [1])
        self.assertEqual(audit["edits"][0]["distance"], 2)
        self.assertNotEqual(audit["before"], audit["after"])
        self.assertEqual(sum(n.target == torch.ops.aten.mul.Tensor for n in gm.graph.nodes), 1)
        self.assertTrue(torch.equal(gm(*inputs), expected))
        self.assert_unchanged(gm, rule("reuse"))

    def test_reuse_respects_barriers_and_horizon(self):
        for case in ("escape", "view", "mutation", "ac_recomputed", "autograd_backward", "fsdp_bucket_id"):
            with self.subTest(case=case):
                self.assert_unchanged(duplicate_graph(case), rule("reuse"))
        self.assert_unchanged(duplicate_graph(), rule("reuse", 1))

    def test_sink_gather_and_reduce_waits_before_first_use(self):
        for tag in ("fsdp_all_gather", "fsdp_all_gather_backward", "fsdp_reduce_scatter"):
            with self.subTest(tag=tag):
                gm, (launch, wait, op, second, consumer) = wait_graph(tag)
                audit = transform(gm, rule("sink"))
                self.assertEqual(audit["hits"], [1])
                self.assertEqual(list(gm.graph.nodes)[1:-1], [launch, op, second, wait, consumer])
                self.assert_unchanged(gm, rule("sink"))
        gm, (_, wait, op, second, _) = wait_graph()
        transform(gm, rule("sink", 1))
        self.assertIs(op.next, wait)
        self.assertIs(wait.next, second)

    def test_wait_never_crosses_consumer_or_barrier(self):
        for case in ("mutation", "phase", "collective", "consumer", "shared"):
            with self.subTest(case=case):
                self.assert_unchanged(wait_graph(barrier=case)[0], rule("sink"))
        self.assert_unchanged(wait_graph(tag="unknown")[0], rule("sink"))

    def test_commute_both_orders_and_check_metadata_and_gradient(self):
        for first, rows, indices, saved in ((True, 16, 2, 96), (False, 3, 8, 104)):
            with self.subTest(first=first):
                gm, a, b = cast_graph(first, rows, indices)
                x = torch.arange(rows * 4).reshape(rows, 4).float().requires_grad_()
                ids = torch.arange(indices) % rows
                previous = gm(x, ids)
                gradient = torch.autograd.grad(previous.sum(), x)[0]
                old_targets = (a.target, b.target)
                audit = transform(gm, rule("commute"))
                self.assertEqual(audit["hits"], [1])
                self.assertEqual(audit["edits"][0]["saved_intermediate_bytes"], saved)
                self.assertEqual((b.target, a.target), old_targets)
                self.assertEqual(a.meta["tensor_meta"].dtype, torch.float32 if first else torch.float16)
                self.assertEqual(tuple(a.meta["val"].shape), (min(rows, indices), 4))
                updated = gm(x, ids)
                self.assertTrue(torch.equal(previous, updated))
                self.assertEqual(previous.dtype, updated.dtype)
                self.assertTrue(torch.equal(gradient, torch.autograd.grad(updated.sum(), x)[0]))
                self.assert_unchanged(gm, rule("commute"))

    def test_commute_requires_net_savings_and_known_layout(self):
        for args in ((True, 4, 3), (True, 4, 4), (False, 4, 2), (True, 8, 1, 1), (True, 8, 1, 0, True)):
            with self.subTest(args=args):
                self.assert_unchanged(cast_graph(*args)[0], rule("commute"))
        gm, a, _ = cast_graph(True, 16, 2)
        a.meta["fsdp_compute_dtype"] = torch.float16
        self.assert_unchanged(gm, rule("commute"))
        del a.meta["fsdp_compute_dtype"]
        del a.meta["val"]
        self.assert_unchanged(gm, rule("commute"))

    def test_real_trace_can_have_distinct_fake_tensor_modes(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def gather(x, ids):
            return x.to(torch.float16).index_select(0, ids)

        x, ids = torch.arange(64.).reshape(16, 4), torch.tensor([1, 0])
        gm = make_fx(gather, tracing_mode="real")(x, ids)
        # PyTorch can give each placeholder its own FakeTensorMode. A safe
        # rewrite may decline this site, but must not execute across modes.
        transform(gm, rule("commute"))
        self.assertTrue(torch.equal(gm(x, ids), gather(x, ids)))

    def test_unrecognized_rule_and_unbounded_spans_rejected(self):
        for bad in (rule("sink", True), rule("reuse", 65), rule("commute", 0),
                    dict(rule("reuse"), op="aten.neg_.default"), dict(rule("reuse"), kind="other")):
            with self.subTest(rule=bad), self.assertRaises(ValueError):
                transform(duplicate_graph(), bad)
