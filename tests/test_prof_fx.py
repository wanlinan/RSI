"""FX scheduling evidence is offline. Live checks never execute a collective."""
import json
from pathlib import Path
import tempfile
import unittest

from graph_rsi.tools.profiler import fx as prof_fx, liveness as prof_liveness

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def _node(name, target, *inputs, **kw):
    return dict(name=name, target=target, inputs=list(inputs), mutable=False, **kw)


def _example():
    return [
        _node("x", "x", op="placeholder", dtype="torch.bfloat16", shape=[4, 2]),
        _node("mm", "aten.mm.default", "x"),
        _node("ag", "_c10d_functional.all_gather_into_tensor", "x", comm_type="fsdp_all_gather",
              fsdp_degree=4, args=["/private/home/file"], param_name="secret"),
        _node("w", "_c10d_functional.wait_tensor.default", "ag"),
        _node("relu", "aten.relu.default", "mm"),
        _node("view", "aten.view.default", "w", aliases=True),
        _node("read", "aten.mm.default", "view", "relu"),
        _node("free", "hp._free_tensor_storage", "w", comm_type="fsdp_reshard_free"),
        _node("rs", "_c10d_functional.reduce_scatter_tensor.default", "read", comm_type="fsdp_reduce_scatter"),
        _node("w2", "_c10d_functional.wait_tensor", "rs"),
        _node("out", "output", "w2", op="output"),
    ]


class EvidenceTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def report(self, rows):
        (self.root / "rank-0-graph.json").write_text(json.dumps(rows))
        return prof_fx.build(self.root)

    def test_positions_windows_aliases_and_redaction(self):
        result = self.report(_example())
        self.assertNotIn("secret", json.dumps(result))
        self.assertNotIn("private/home", json.dumps(result))
        dep = result["fx_dependency"]
        self.assertEqual(dep["by_type"]["fsdp_all_gather"]["immediate_wait"], 1)
        self.assertEqual(dep["by_type"]["fsdp_reduce_scatter"]["paired"], 1)
        self.assertEqual((dep["all_launches"], dep["all_waits"]), (2, 2))
        ag, rs = dep["examples"]
        self.assertEqual((ag["launch"], ag["wait"], ag["first_use"], ag["first_read"]), (2, 3, 5, 6))
        self.assertEqual((ag["advance_compute"], ag["delay_compute"]), (1, 1))
        self.assertEqual(ag["extra_window_ops"], {"aten.mm.default": 1, "aten.relu.default": 1})
        self.assertEqual((ag["earliest_start"], ag["latest_wait"]), (1, 4))
        self.assertEqual((ag["free"], ag["output_bytes"]), (7, 64))
        self.assertEqual(rs["advance_stop"], "storage_free")
        self.assertIsNone(rs["output_bytes"])
        self.assertEqual(result["critical_path"]["longest_nodes"], 8)
        self.assertEqual(result["memory_lifetime"]["unknown_output_sizes"], 1)
        self.assertEqual(result["memory_lifetime"]["potential_read_after_free"], 0)

    def test_legacy_parameter_gather_uses_padded_pre_shard_shape(self):
        rows = _example()
        rows[0].update(is_param=True, state_idx=0, fsdp_degree=4, param_name="secret")
        rows[2]["state_idx"] = 0
        for kind in ("fsdp_all_gather", "fsdp_all_gather_backward"):
            rows[2]["comm_type"] = kind
            for shape, expected in (([64640, 5120], 661913600), ([5120], 10240), ([5, 3], 48)):
                with self.subTest(kind=kind, shape=shape):
                    rows[0]["shape"] = shape
                    result = self.report(rows)
                    self.assertEqual(result["fx_dependency"]["examples"][0]["output_bytes"], expected)
                    self.assertEqual(result["memory_lifetime"]["examples"][0]["output_bytes"], expected)
                    live = prof_liveness.build(self.root)["fx"]
                    self.assertEqual(live["peak_known_bytes"], expected)
                    self.assertEqual(live["windows"][0]["output_bytes"], expected)
                    replay = prof_liveness.compare(rows, [rows[0], rows[2], rows[1], *rows[3:]])
                    self.assertEqual(replay["extra_byte_nodes"], expected)
                    self.assertEqual(replay["max_extended_output_bytes"], expected)

    def test_legacy_parameter_gather_cast_and_incomplete_evidence(self):
        rows = _example()
        rows[0].update(is_param=True, fsdp_degree=4, shape=[5, 3], dtype="torch.float32")
        rows[2]["fsdp_compute_dtype"] = {"dtype": "torch.bfloat16"}
        self.assertEqual(self.report(rows)["fx_dependency"]["examples"][0]["output_bytes"], 48)
        del rows[2]["fsdp_compute_dtype"]
        rows.insert(2, _node("cast", "prims.convert_element_type.default", "x",
                             shape=[5, 3], dtype="torch.float16"))
        rows[3]["inputs"] = ["cast"]
        self.assertEqual(self.report(rows)["fx_dependency"]["examples"][0]["output_bytes"], 48)
        del rows[2]["dtype"]
        self.assertIsNone(self.report(rows)["fx_dependency"]["examples"][0]["output_bytes"])
        for bad in (dict(is_param=False), dict(fsdp_degree=None), dict(fsdp_degree=2),
                    dict(param_name="different"), dict(shape=["s0", 3]), dict(dtype="unsupported")):
            with self.subTest(bad=bad):
                rows = _example()
                rows[0].update(is_param=True, fsdp_degree=4)
                rows[0].update(bad)
                self.assertIsNone(self.report(rows)["fx_dependency"]["examples"][0]["output_bytes"])
                self.assertIsNone(prof_liveness.build(self.root)["fx"]["windows"][0]["forecast_peak_delta_bytes"])

    def test_post_shard_spec_precedes_stale_shapes_and_validates_both_directions(self):
        rows = _example()
        spec = dict(input_shape=[2, 3], output_shape=[8, 3], dtype="torch.bfloat16")
        rows[2].update(fsdp_bucket_spec=spec, shape=[1], dtype="torch.int8")
        rows[8].update(fsdp_degree=4, fsdp_bucket_spec=dict(input_shape=[8, 3], output_shape=[2, 3],
                                                           dtype="torch.float32"))
        result = self.report(rows)
        self.assertEqual([s["output_bytes"] for s in result["fx_dependency"]["examples"]], [48, 24])
        self.assertEqual(prof_liveness.build(self.root)["fx"]["windows"][0]["output_bytes"], 48)
        for bad in (None, {}, dict(spec, dtype="unsupported"), dict(spec, input_shape=[True, 3]),
                    dict(spec, output_shape=[8, 4]), dict(spec, output_shape=[4, 3]),
                    dict(spec, output_shape=[8, "s0"]), dict(spec, input_shape=[])):
            with self.subTest(bad=bad):
                rows[2]["fsdp_bucket_spec"] = bad
                self.assertIsNone(self.report(rows)["fx_dependency"]["examples"][0]["output_bytes"])
                self.assertIsNone(prof_liveness.build(self.root)["fx"]["windows"][0]["output_bytes"])
        rows[8]["fsdp_bucket_spec"] = spec
        self.assertIsNone(self.report(rows)["fx_dependency"]["examples"][1]["output_bytes"])

    def test_barriers_private_prepare_and_alias_lifetime(self):
        rows = _example()
        rows[6], rows[7] = rows[7], rows[6]
        rows[4]["mutable"] = True
        rows.insert(2, _node("cast", "prims.convert_element_type.default", "x"))
        rows[3]["inputs"] = ["cast"]
        result = self.report(rows)
        site = result["fx_dependency"]["examples"][0]
        self.assertTrue(site["private_prepare"])
        self.assertEqual(site["earliest_start"], 1)
        self.assertEqual(site["delay_stop"], "mutation")
        self.assertEqual(result["memory_lifetime"]["potential_read_after_free"], 1)
        rows[1]["phase"] = "backward"
        site = self.report(rows)["fx_dependency"]["examples"][0]
        self.assertEqual(site["advance_stop"], "phase")

    def test_unpaired_missing_and_invalid(self):
        self.assertFalse(prof_fx.build(self.root)["fx_dependency"]["available"])
        rows = _example()
        rows[4]["inputs"].append("ag")
        result = self.report(rows)
        self.assertEqual(result["fx_dependency"]["by_type"]["fsdp_all_gather"]["paired"], 0)
        rows[4]["inputs"].append("out")
        with self.assertRaisesRegex(ValueError, "non-topological"):
            self.report(rows)

    def test_scheduled_and_missing_wait(self):
        rows = _example()
        rows[3], rows[4] = rows[4], rows[3]
        rows.insert(10, _node("extra", "_c10d_functional.all_reduce.default", "x"))
        dep = self.report(rows)["fx_dependency"]
        self.assertEqual((dep["all_launches"], dep["all_waits"]), (3, 2))
        self.assertEqual(dep["unmatched_launch_indices"], [10])
        self.assertEqual(dep["by_type"]["fsdp_all_gather"]["scheduled_compute"], 1)
        self.assertEqual(dep["by_type"]["fsdp_all_gather"]["immediate_wait"], 0)

    def test_bounded_large_graph(self):
        rows = _example()[:1]
        for j in range(300):
            ag, wait = _example()[2:4]
            ag["name"] = f"ag_{j}"
            wait.update(name=f"wait_{j}", inputs=[ag["name"]])
            rows += [ag, wait]
        result = self.report(rows)
        self.assertLess(len(json.dumps(result)), 9500)
        self.assertEqual(result["fx_dependency"]["by_type"]["fsdp_all_gather"]["paired"], 300)


@unittest.skipUnless(torch, "requires PyTorch")
class LiveGuardTest(unittest.TestCase):
    def setUp(self):
        g = torch.fx.Graph()
        ops = torch.ops._c10d_functional
        self.x = g.placeholder("x")
        self.a = g.call_function(ops.all_gather_into_tensor, (self.x, 4, "g"))
        self.w = g.call_function(ops.wait_tensor.default, (self.a,))
        self.mm = g.call_function(torch.ops.aten.mm.default, (self.x, self.x))
        self.view = g.call_function(torch.ops.aten.view.default, (self.w, [4, 2]))
        self.read = g.call_function(torch.ops.aten.relu.default, (self.view,))
        self.free = g.call_function(torch.ops.aten.detach.default, (self.w,))
        self.free.meta["comm_type"] = "fsdp_reshard_free"
        self.b = g.call_function(ops.reduce_scatter_tensor.default, (self.x, "sum", 4, "g"))
        self.w2 = g.call_function(ops.wait_tensor, (self.b,))
        g.output((self.read, self.mm, self.w2))
        self.gm = torch.fx.GraphModule({}, g)
        self.before = prof_fx.snapshot(self.gm)

    def test_valid_wait_delay(self):
        self.mm.append(self.w)
        self.gm.graph.lint()
        self.assertTrue(prof_fx.needs_check(self.gm, self.before))
        prof_fx.check_schedule(self.gm, self.before)

    def test_legal_schedule_changes_static_evidence_on_live_graph(self):
        from graph_rsi.tools.graph.codepass import _graph

        self.a.meta["comm_type"] = "fsdp_all_gather"
        self.b.meta["comm_type"] = "fsdp_reduce_scatter"
        before = prof_fx.snapshot(self.gm)
        with tempfile.TemporaryDirectory() as tmp:
            def site():
                path = Path(tmp)
                (path / "rank-0-graph.json").write_text(json.dumps(_graph(self.gm)))
                return prof_fx.build(path)["fx_dependency"]["by_type"]["fsdp_all_gather"]

            self.assertEqual(site()["delay_wait"], 1)
            self.mm.append(self.w)
            self.gm.graph.lint()
            prof_fx.check_schedule(self.gm, before)
            self.assertEqual(site()["scheduled_compute"], 1)
            self.assertEqual(site()["delay_wait"], 0)

    def test_reject_changed_launch_order_and_collective_group(self):
        self.a.prepend(self.b)
        self.gm.graph.lint()
        self.assertTrue(prof_fx.needs_check(self.gm, self.before))
        with self.assertRaisesRegex(ValueError, "collective"):
            prof_fx.check_schedule(self.gm, self.before)
        self.free.append(self.b)
        self.a.update_arg(2, "g2")
        self.assertTrue(prof_fx.needs_check(self.gm, self.before))
        with self.assertRaisesRegex(ValueError, "operations"):
            prof_fx.check_schedule(self.gm, self.before)

    def test_reject_collective_crossing(self):
        self.w.prepend(self.b)
        self.gm.graph.lint()
        self.assertTrue(prof_fx.needs_check(self.gm, self.before))
        with self.assertRaisesRegex(ValueError, "collective"):
            prof_fx.check_schedule(self.gm, self.before)

    def test_reject_alias_read_after_free(self):
        self.free.append(self.read)
        self.gm.graph.lint()  # FX alone cannot see an implicit lifetime.
        self.assertTrue(prof_fx.needs_check(self.gm, self.before))
        with self.assertRaisesRegex(ValueError, "storage lifetime"):
            prof_fx.check_schedule(self.gm, self.before)

    def test_structural_pass_is_distinguished_from_mixed_schedule(self):
        self.read.target = torch.ops.aten.abs.default
        self.assertFalse(prof_fx.needs_check(self.gm, self.before))
        self.mm.append(self.w)
        self.assertTrue(prof_fx.needs_check(self.gm, self.before))
        with self.assertRaisesRegex(ValueError, "operations"):
            prof_fx.check_schedule(self.gm, self.before)

    def test_reordering_past_inplace_write_without_a_collective(self):
        self.mm.target = torch.ops.aten.add_.Tensor
        before = prof_fx.snapshot(self.gm)
        self.mm.prepend(self.view)
        self.gm.graph.lint()
        self.assertTrue(prof_fx.needs_check(self.gm, before))
        with self.assertRaisesRegex(ValueError, "mutation"):
            prof_fx.check_schedule(self.gm, before)

    def test_legacy_inplace_collective_cannot_move_over_reader(self):
        with self.gm.graph.inserting_before(self.mm):
            node = self.gm.graph.call_function(torch.ops.c10d.allreduce_, ([self.x],))
        before = prof_fx.snapshot(self.gm)
        self.mm.append(node)
        self.gm.graph.lint()
        self.assertTrue(prof_fx.needs_check(self.gm, before))
        with self.assertRaisesRegex(ValueError, "mutation"):
            prof_fx.check_schedule(self.gm, before)

    def test_phase_and_mutation(self):
        self.mm.meta["autograd_backward"] = True
        before = prof_fx.snapshot(self.gm)
        self.mm.append(self.w)
        with self.assertRaisesRegex(ValueError, "phase"):
            prof_fx.check_schedule(self.gm, before)
        self.mm.meta.clear()
        self.mm.target = torch.ops.aten.add_.Tensor
        before = prof_fx.snapshot(self.gm)
        self.mm.prepend(self.w)
        with self.assertRaisesRegex(ValueError, "mutation"):
            prof_fx.check_schedule(self.gm, before)
