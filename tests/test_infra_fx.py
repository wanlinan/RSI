"""Real CPU graph synthesis, validation, applicability and negative examples."""
from copy import deepcopy
from itertools import product
import json
import unittest

from graph_rsi.backends.cpu import fx

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def profile(**costs):
    return {"ops": [{"name": key, "share": cost} for key, cost in costs.items()]}


def chain(pattern, case=None):
    graph = torch.fx.Graph()
    x = graph.placeholder("x")
    x.meta["val"] = torch.empty(2, 4, device="meta")
    tail = x
    for index, name in enumerate(pattern):
        op = getattr(torch.ops.aten, name)
        tail = graph.call_function(op.default, (tail,))
        tail.meta["val"] = x.meta["val"]
        if not index:
            first = tail
            if case == "intervening":
                graph.call_function(torch.ops.aten.ones_like.default, (tail,))
    if case in ("comm_type", "fsdp_bucket_id", "fsdp_compute_dtype", "autograd_backward", "ac_recomputed"):
        first.meta[case] = True
    elif case == "unknown_layout":
        del first.meta["val"]
    elif case == "wrong_dtype":
        tail.meta["val"] = x.meta["val"].double()
    elif case == "integer":
        for node in graph.nodes:
            node.meta["val"] = x.meta["val"].long()
    elif case == "wrong_stride":
        first.meta["val"] = torch.empty(4, 2, device="meta").t()
    elif case == "kwargs":
        first.kwargs = {"alpha": 2}

    if case == "output":
        result = tail
    elif case in ("inplace", "alias"):
        target = torch.ops.aten.neg_.default if case == "inplace" else torch.ops.aten.detach.default
        result = graph.call_function(target, (tail,))
    else:
        result = graph.call_function(torch.ops.aten.mul.Tensor, (tail, 1.0))
    shared = {"share_first": first, "share_input": x, "share_last": tail}.get(case)
    graph.output((result, shared) if shared is not None else result)
    return torch.fx.GraphModule({}, graph)


@unittest.skipIf(torch is None, "需要 PyTorch FX")
class SynthesisTests(unittest.TestCase):
    def test_apply_agent_written_subsequence_then_reprofile(self):
        new = fx.validate_rule(dict(pattern=fx.DEFAULT_GRAPH["left"], replacement=["abs", "abs"]),
                               allow_unsigned=True)
        trial = fx.probe([new])
        self.assertTrue(trial["numerics"]["passed"])
        self.assertEqual(trial["baseline_units"] - trial["work_units"], 2)
        self.assertIn(["abs", "abs"], [item["pattern"] for item in trial["designs"]])

    def test_probe_reprofiles_new_graph_and_checks_sgd_step(self):
        baseline = fx.probe([])
        json.dumps(baseline, allow_nan=False)
        first, second = baseline["designs"]
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(first["replacement"], ["abs"])
        mid = fx.probe([first])
        self.assertEqual(mid["designs"], [second])
        self.assertLess(mid["work_units"], baseline["work_units"])
        final = fx.probe([first, second])
        self.assertEqual(final["designs"], [])
        self.assertEqual(final["audit"]["hits"], [1, 1])
        self.assertNotEqual(final["audit"]["before"], final["audit"]["after"])
        self.assertEqual(final["baseline_units"], baseline["work_units"])
        self.assertLess(final["work_units"], mid["work_units"])
        self.assertTrue(all(final["numerics"][key] for key in
                            ["passed", "loss_equal", "grad_equal", "input_grad_equal", "update_equal"]))
        self.assertFalse(any(row["name"] == "neg" for row in final["profile"]["ops"]))

    def test_external_prior_controls_selection_but_cannot_replace_measured_profile(self):
        prior = profile(Gather=1.0)
        trial = fx.probe([], prior)
        self.assertEqual(trial["designs"], [])
        self.assertNotEqual(trial["profile"], prior)
        self.assertEqual(trial["profile"]["steps"], 2)
        gm = fx.joint_graph()
        self.assertFalse(fx.synthesize(gm, profile(Negative=1, Abs=0, ReluGrad=1)))
        by_relu = fx.synthesize(gm, profile(Neg=0.1, **{"aten::relu": 0.9}))
        by_neg = fx.synthesize(gm, profile(Relu=0.1, **{"aten.neg.default": 0.9}))
        self.assertEqual(by_neg, by_relu[::-1])
        self.assertEqual(by_relu[0]["replacement"], ["relu"])

    def test_fresh_patterns_generate_distinct_rules_and_idempotent_pass(self):
        gm = chain(["abs", "neg", "neg", "neg"])
        rules = fx.synthesize(gm, profile(Neg=1))
        self.assertEqual(rules[0]["replacement"], ["abs", "neg"])
        tool = fx.SynthesizedPass(rules)
        self.assertIs(tool.run(gm, None), gm)
        self.assertEqual(tool.audit["hits"], [1])
        tool.run(gm, None)
        self.assertEqual(tool.audit["hits"], [0])
        self.assertEqual(tool.audit["before"], tool.audit["after"])
        with self.assertRaisesRegex(ValueError, "did not match"):
            fx.probe(rules)

    def test_malformed_payloads_cannot_select_another_callable_or_change_proof(self):
        gm = chain(["neg", "neg"])
        legal = fx.synthesize(gm, profile(Neg=1))
        rule, = legal
        self.assertEqual(rule["replacement"], [])
        original = gm.code
        for change in [dict(module="file.py"), dict(id="../no"), dict(replacement=["relu"]),
                       dict(pattern=["abs", "abs"]), dict(pattern=["neg", "neg_"]),
                       dict(pattern=["neg", ["neg"]]), dict(pattern=["neg"] * 9)]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                fx.apply(gm, [rule, dict(rule, **change)])
            self.assertEqual(gm.code, original)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            fx.apply(gm, [rule, rule])

    def test_recheck_guarded_sites_at_application(self):
        pattern = ["neg", "neg"]
        legal = fx.synthesize(chain(pattern), profile(Neg=1))
        for case in ("share_input", "share_first", "share_last", "wrong_dtype", "wrong_stride",
                     "integer", "intervening", "comm_type", "autograd_backward", "ac_recomputed",
                     "unknown_layout", "inplace", "alias", "kwargs", "output", "fsdp_bucket_id",
                     "fsdp_compute_dtype"):
            with self.subTest(case=case):
                gm = chain(pattern, case)
                self.assertEqual(fx.synthesize(gm, profile(Neg=1)), [])
                audit = fx.apply(gm, legal)
                self.assertEqual(audit["hits"], [0])
                self.assertEqual(audit["before"], audit["after"])

    def test_sign_proofs_on_new_graphs_include_both_zeros_and_full_input_gradients(self):
        prior = profile(Neg=0.3, Abs=0.3, Relu=0.4)
        x = torch.tensor([[-3.5, -0.0, 0.0, 2.125], [3.5, -0.0, 0.0, -2.125]], requires_grad=True)
        checked = set()
        for pattern in product(("neg", "abs", "relu"), repeat=3):
            gm = chain(pattern)
            rules = fx.synthesize(gm, prior)
            if not rules:
                continue
            checked.add(rules[0]["id"])
            original = deepcopy(gm)
            self.assertEqual(fx.apply(gm, rules)["hits"], [1])
            for grad in (x.detach(), -x.detach(), torch.ones_like(x)):
                expected, actual = original(x), gm(x)
                for a, b in ((expected, actual),
                             (torch.autograd.grad(expected, x, grad)[0], torch.autograd.grad(actual, x, grad)[0])):
                    self.assertTrue(torch.equal(a, b), pattern)
                    self.assertTrue(torch.equal(a.signbit(), b.signbit()), pattern)
        self.assertGreater(len(checked), 6)


@unittest.skipIf(torch is None, "需要 PyTorch FX")
class CastSynthesisTests(unittest.TestCase):
    def test_measured_cast_chain_and_joint_gradient(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        def joint(x):
            loss = (x.float().half() * 0.5).square().sum()
            return loss, torch.autograd.grad(loss, x)[0]

        x = torch.tensor([-0., 0., -1., 2., 2.0**-24], dtype=torch.float16, requires_grad=True)
        gm = make_fx(joint)(x)
        with torch.autograd.profiler.profile(use_device=None, use_kineto=False) as trace:
            gm(x)
        measured = {"ops": [dict(name=e.key, us=e.self_cpu_time_total) for e in trace.key_averages()]}
        rule, = fx.synthesize(gm, measured)
        self.assertEqual(rule["pattern"], ["cast:float16>float32", "cast:float32>float16"])
        self.assertEqual(rule["replacement"], [])
        self.assertEqual(fx.synthesize(gm, profile(Cast=.3)), [rule])
        self.assertEqual(fx.synthesize(gm, profile(CastGrad=1)), [])
        self.assertEqual(fx.synthesize(gm, profile(copy_=1)), [])
        casts = [node for node in gm.graph.nodes if node.target is torch.ops.aten._to_copy.default]
        self.assertEqual(len(casts), 4)
        self.assertEqual(fx.apply(gm, [rule])["hits"], [1])
        self.assertEqual([n for n in gm.graph.nodes if n.target is torch.ops.aten._to_copy.default], casts[2:])
        self.assertEqual(fx.apply(gm, [rule])["hits"], [0])
        for arg in (x, torch.linspace(-3, 3, 5, dtype=torch.float16).requires_grad_()):
            loss, grad = joint(arg)
            result, actual_grad = gm(arg)
            retraced_grad, = torch.autograd.grad(result, arg)
            for left, right in [(loss, result), (grad, actual_grad), (grad, retraced_grad)]:
                self.assertTrue(torch.equal(left, right))
                self.assertTrue(torch.equal(left.signbit(), right.signbit()))

    def test_cast_subnormal_range_and_signed_zero(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        # Every finite FP16 bit pattern including the two zeros and both extremes.
        values = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.float16)
        values = values[values.isfinite()].requires_grad_()
        for fn in (lambda x: x.double().half().neg(), lambda x: x.float().double().half().neg()):
            gm = make_fx(fn)(values)
            rule, = fx.synthesize(gm, profile(_to_copy=1))
            self.assertEqual(fx.apply(gm, [rule])["hits"], [1])
            expected, actual = fn(values), gm(values)
            grad = values.detach().flip((0,))
            for left, right in [(expected, actual), (torch.autograd.grad(expected, values, grad)[0],
                                                     torch.autograd.grad(actual, values, grad)[0])]:
                self.assertTrue(torch.equal(left.view(torch.int16), right.view(torch.int16)))

    def test_unsafe_or_unproven_cast_paths_are_not_rewritten(self):
        from torch.fx.experimental.proxy_tensor import make_fx

        x = torch.ones((3, 7), dtype=torch.float16)
        graph = make_fx(lambda v: v.float().half().neg())(x)
        prior = profile(Cast=1)
        legal = fx.synthesize(graph, prior)
        self.assertEqual(len(legal), 1)
        for transform, arg in [
            (lambda v: v.half().float().neg(), x.float()),
            (lambda v: v.float().bfloat16().neg(), x.bfloat16()),
            (lambda v: v.float().half(), x),
            (lambda v: v.float().half().detach(), x),
            (lambda v: v.float().half().neg_(), x),
            (lambda v: v.float().bfloat16().half().neg(), x),
            (lambda v: (v.float().half().neg(), v), x),
            (lambda v: v.float().half().neg(), x.t()),
        ]:
            gm = make_fx(transform)(arg)
            self.assertFalse(fx.synthesize(gm, prior))
            self.assertEqual(fx.apply(gm, legal)["hits"], [0])
        for tag in ("comm_type", "autograd_backward", "ac_recomputed", "fsdp_bucket_id",
                    "fsdp_compute_dtype", "wrong_dtype", "device", "copy_layout", "all_backward"):
            with self.subTest(tag=tag):
                gm = deepcopy(graph)
                first = next(n for n in gm.graph.nodes if n.target is torch.ops.aten._to_copy.default)
                if tag in ("device", "copy_layout"):
                    key = "device" if tag == "device" else "layout"
                    first.kwargs = {**first.kwargs, key: torch.device("cpu") if tag == "device" else torch.strided}
                elif tag == "wrong_dtype":
                    first.kwargs = {"dtype": torch.float64}
                elif tag == "all_backward":
                    for node in gm.graph.nodes:
                        node.meta["autograd_backward"] = True
                else:
                    first.meta[tag] = True
                self.assertFalse(fx.synthesize(gm, prior))
                self.assertEqual(fx.apply(gm, legal)["hits"], [0])
        for pattern in (["cast:float32>float16", "cast:float16>float32"],
                        ["cast:float16>float32", "cast:float64>float16"],
                        ["cast:float16>float32", "neg"]):
            with self.assertRaises(ValueError):
                fx.validate_rule(dict(legal[0], pattern=pattern))
