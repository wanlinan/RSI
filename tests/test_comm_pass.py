"""FX replay and actual HyperParallel bucket transformations, no accelerator required."""
import copy
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from graph_rsi.tools.graph.comm_pass import inspect_windows
from graph_rsi.tools.graph.codepass import _graph, transform
from graph_rsi.tools.graph.chain import pack, unpack
from graph_rsi.tools.graph.review import review
from graph_rsi.tools.profiler.replay import replay

try:
    import torch
except ImportError:
    torch = None


def source(mode, budget=16, depth=1):
    return ("from graph_rsi.comm_pass import optimize_communication\n"
            "def rewrite(gm):\n"
            f"    optimize_communication(gm, mode={mode!r}, depth={depth}, budget_mib={budget})\n").encode()


class SourceTest(unittest.TestCase):
    def test_reviewed_import_resolves_to_the_checked_implementation(self):
        from graph_rsi.comm_pass import optimize_communication
        from graph_rsi.tools.graph import comm_pass
        self.assertIs(optimize_communication, comm_pass.optimize_communication)

    def test_literal_only(self):
        raw = source("bucket_ag")
        review(raw)
        self.assertEqual(unpack(pack([raw.decode(), source("async_wait").decode()]))[0], raw)
        for bad in (source("unknown"), source("prefetch", 257), source("prefetch", True),
                    source("prefetch", 4, 0), raw + b"    gm.graph.lint()\n",
                    raw.replace(b"depth=1", b"depth=gm.graph"), raw.replace(b"rewrite", b"helper"),
                    raw.replace(b"budget_mib=16", b"budget_mib=16, extra=3")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review(bad)


@unittest.skipUnless(torch, "requires torch")
class CommTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def model(self, rs=False, cross=False, barrier=False, large=False):
        graph = torch.fx.Graph()
        c = torch.ops._c10d_functional
        inputs = [graph.placeholder("a"), graph.placeholder("b")]
        outputs = []
        for i, x in enumerate(inputs):
            if i:
                target = torch.ops.aten.relu_.default if barrier else torch.ops.aten.relu.default
                outputs.append(graph.call_function(target, (inputs[0],)))
                outputs[-1].meta["autograd_backward"] = rs
            size = 1024 * 1024 if large else 4
            args = (x, "sum", 2, "pg") if rs else (x, 2, "pg")
            launch = graph.call_function(c.reduce_scatter_tensor if rs else c.all_gather_into_tensor, args)
            shard, full = (size,), (2 * size,)
            launch.meta.update(comm_type="fsdp_reduce_scatter" if rs else "fsdp_all_gather",
                               param_name=f"model.layers.{i if cross else 0}.proj.param{i}",
                               state_idx=i, fsdp_degree=2, comm_group="pg", autograd_backward=rs,
                               fsdp_bucket_spec=dict(dtype=torch.float32, device="cpu",
                                                     input_shape=full if rs else shard,
                                                     output_shape=shard if rs else full))
            wait = graph.call_function(c.wait_tensor, (launch,))
            wait.meta["autograd_backward"] = rs
            outputs.append(wait)
        graph.output(tuple(outputs))
        return torch.fx.GraphModule({}, graph)

    def test_replay_and_real_fx_order(self):
        for mode in ("cross_layer", "prefetch", "async_wait"):
            gm = self.model(cross=True)
            (self.root / "rank-0-graph.json").write_text(json.dumps(_graph(gm)))
            self.assertIn(mode, {r["mode"] for r in inspect_windows(self.root)["options"]})
            evidence = replay(self.root, source(mode))
            self.assertTrue(evidence["valid"], evidence)
            self.assertEqual(len(evidence["order_sha256"]), 64)
            self.assertEqual(evidence["moved_waits" if mode == "async_wait" else "moved_launches"], 1)
            report = transform(gm, [source(mode)])
            self.assertNotEqual(report["before"], report["after"])

    def test_no_crossing_mutation_unknown_size_or_budget(self):
        for gm in (self.model(barrier=True), self.model(large=True)):
            with self.assertRaisesRegex(ValueError, "no_effect"):
                transform(gm, [source("prefetch", 1)])
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(self.model(), [source("cross_layer")])
        with self.assertRaisesRegex(ValueError, "no_effect"):
            transform(self.model(), [source("prefetch", depth=2)])

    def test_grad_ready_preview_distinguishes_allowed_window_from_graph_distance(self):
        g = torch.fx.Graph()
        x = g.placeholder("x")

        def backward(op, *args):
            node = g.call_function(op, args)
            node.meta["autograd_backward"] = True
            return node

        aten, c = torch.ops.aten, torch.ops._c10d_functional
        src = backward(aten.clone.default, x)
        src.meta["val"] = torch.empty(4, 4)
        work = backward(aten.relu.default, x)
        mm = backward(aten.mm.default, work, work)
        blocked = backward(aten.matmul_backward.default, x, x, x, [True, True])
        blocked.meta["ac_recomputed"] = True
        scale = g.call_function(aten.mul.Tensor, (src, 0.5))
        prep = backward(aten.contiguous.default, scale)
        rs = backward(c.reduce_scatter_tensor, prep, "sum", 2, "grad")
        rs.meta.update(comm_type="fsdp_reduce_scatter", comm_group="grad", fsdp_degree=2,
                       state_idx=0, param_name="foo.weight")
        wait = backward(c.wait_tensor, rs)
        g.output((wait, mm, blocked))
        model = torch.fx.GraphModule({}, g)

        def report():
            (self.root / "rank-0-graph.json").write_text(json.dumps(_graph(model)))
            return inspect_windows(self.root)

        initial = report()
        self.assertEqual(initial["existing_grad_windows"], 0)
        option, = [r for r in initial["options"] if r["mode"] == "grad_ready"]
        info = option["window"]
        self.assertEqual((info["end"], info["stop"], info["nodes"]), (2, 4, 2))
        self.assertEqual(info["producer_to_prepare_matmul_backward"], 1)
        self.assertEqual((info["matmul_backward"], info["matmul"], info["recomputed"]), (0, 1, 0))
        self.assertEqual(info["non_matmul_compute"], 1)
        self.assertEqual(info["all_sites"]["with_matmul"], 1)
        self.assertEqual(initial["examples"][-1]["window"], info)
        blocked.meta["ac_recomputed"] = False
        after = next(r for r in report()["options"] if r["mode"] == "grad_ready")["window"]
        self.assertEqual((after["stop"], after["matmul_backward"], after["matmul"]), (5, 1, 2))

        # A saved parent has FX rows but not the live GraphModule marker.
        from graph_rsi.tools.graph.grad_overlap import plan
        with patch("graph_rsi.tools.graph.grad_overlap._validated_plan", return_value=plan(_graph(model), 64 << 20, 4)):
            transform(model, [source("grad_ready", 64, 4)])
        current = report()
        self.assertEqual(current["existing_grad_windows"], 1)
        # Finishing the previous gradient can separate a producer from its scaling.
        from graph_rsi.tools.graph.comm_pass import _existing_grad_windows
        rows = _graph(model)
        i = next(i for i, r in enumerate(rows) if r.get("comm_type") == "fsdp_reduce_scatter")
        rows.insert(i-2, dict(name="prior_wait", target="_c10d_functional.wait_tensor", inputs=["other"]))
        self.assertEqual(_existing_grad_windows(rows), 1)
        self.assertNotIn("grad_ready", {r["mode"] for r in current["options"]})

    def test_untagged_functional_reduce(self):
        g = torch.fx.Graph()
        x = g.placeholder("x")
        c = torch.ops._c10d_functional
        launch = g.call_function(c.all_reduce.default, (x, "sum", "pg"))
        launch.meta["val"] = torch.empty(4)
        w = g.call_function(c.wait_tensor.default, (launch,))
        side = g.call_function(torch.ops.aten.relu.default, (x,))
        g.output((w, side))
        gm = torch.fx.GraphModule({}, g)
        (self.root / "rank-0-graph.json").write_text(json.dumps(_graph(gm)))
        self.assertTrue(inspect_windows(self.root)["available"])
        self.assertTrue(replay(self.root, source("async_wait"))["valid"])
        transform(gm, [source("async_wait")])
        self.assertIs(side.next, w)

    def native(self, mode, *, mismatch=False, **kwargs):
        try:
            importlib.import_module('hyper_parallel.compile.passes.bucketing.planner')
        except ModuleNotFoundError:
            self.skipTest("optional HyperParallel installation")
        gm = self.model(rs=mode == "bucket_rs", **kwargs)

        def exchange(reports, local):
            reports[0] = local
            reports[1] = copy.deepcopy(local)
            if mismatch:
                reports[1]["group_digests"]["pg"] = "changed"

        with (patch("torch.distributed.is_initialized", return_value=True),
              patch("torch.distributed.get_world_size", return_value=2),
              patch("torch.distributed.distributed_c10d._resolve_process_group", return_value=object()),
              patch("torch.distributed.get_process_group_ranks", return_value=[0, 1]),
              patch("torch.distributed.all_gather_object", side_effect=exchange) as check):
            report = transform(gm, [source(mode)])
            check.assert_called_once()
            self.assertNotEqual(report["before"], report["after"])
            self.assertEqual(sum("fsdp_bucket_members" in n.meta for n in gm.graph.nodes), 1)

    def test_reused_logical_name_with_distinct_tp_slices(self):
        try:
            importlib.import_module('hyper_parallel.compile.passes.bucketing.planner')
        except ModuleNotFoundError:
            self.skipTest("optional HyperParallel installation")
        from graph_rsi.tools.graph.comm_pass import _validate_all
        from types import SimpleNamespace
        plan = SimpleNamespace(group_ranks={"fsdp_unit_0": (0, 2)}, group_digest=lambda _: "even")
        groups = [(0, 2), (1, 3), (0, 2), (1, 3)]
        def exchange(reports, local):
            for i, members in enumerate(groups):
                reports[i] = dict(group_ranks={"fsdp_unit_0": members},
                                  group_digests={"fsdp_unit_0": "odd" if i % 2 else "even"})
        with (patch("torch.distributed.get_world_size", return_value=4),
              patch("torch.distributed.all_gather_object", side_effect=exchange)):
            _validate_all(plan)
            groups[3] = (3, 1)
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                _validate_all(plan)

    def test_retain_safe_subbucket_without_crossing_storage_release(self):
        try:
            from hyper_parallel.compile.passes.bucketing import planner
        except ModuleNotFoundError:
            self.skipTest("optional HyperParallel installation")
        from graph_rsi.tools.graph.comm_pass import _plan
        gm = self.model()
        graph = gm.graph
        first, second = [n for n in graph.nodes if n.meta.get("comm_type") == "fsdp_all_gather"]
        first_wait = first.next
        with graph.inserting_after(first_wait):
            free = graph.call_function(planner._free_tensor_storage, (first_wait,))
            free.meta["comm_type"] = "fsdp_reshard_free"
        with graph.inserting_before(second):
            extra = graph.call_function(first.target, first.args)
            extra.meta.update(first.meta, param_name="model.layers.0.proj.param2", state_idx=2)
            extra_wait = graph.call_function(first_wait.target, (extra,))
        output = next(n for n in graph.nodes if n.op == "output")
        output.args = ((extra_wait, second.next),)
        graph.lint()
        groups = {"pg": (0, 1)}
        original = planner.plan_fsdp_buckets(gm, group_ranks=groups)
        self.assertEqual(len(original.buckets[0].members), 3)
        plan = _plan(gm, groups, "bucket_ag", 1024, 1)
        bucket, = plan.buckets
        self.assertEqual([m.launch for m in bucket.members], [second, extra])
        self.assertNotEqual(bucket.bucket_id, original.buckets[0].bucket_id)
        self.assertLess(list(graph.nodes).index(free), list(graph.nodes).index(extra))

    def test_native_buckets(self):
        for mode in ("bucket_ag", "bucket_rs"):
            with self.subTest(mode=mode):
                self.native(mode)

    def test_rank_disagreement_and_barrier(self):
        with self.assertRaisesRegex(ValueError, "disagree"):
            self.native("bucket_ag", mismatch=True)
        with self.assertRaisesRegex(ValueError, "no_effect"):
            self.native("bucket_ag", barrier=True)
