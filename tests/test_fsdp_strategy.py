"""CPU-only checks for simultaneous FSDP gradient scheduling evidence."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from importlib.util import find_spec

from graph_rsi.tools.graph import fsdp_strategy, window_index


def _rows(*, count=1, mixed=False, pad=False, degree=4, extra_work=False):
    rows = []

    def node(name, target, source=None, **options):
        row = dict(name=name, op="call_function", target=target, phase="backward",
                   inputs=[] if source is None else [source["name"]], users=[], recomputed=False,
                   mutable=False, aliases=False)
        row.update(options)
        if source is not None:
            source["users"].append(name)
        rows.append(row)
        return row

    for j in range(count):
        phase = "forward" if mixed else "backward"
        source = node(f"src{j}", "aten.clone.default", dtype="torch.bfloat16", shape=[3 if pad else 4])
        node(f"work{j}", "aten.relu.default")
        node(f"alias{j}", "aten.view.default", aliases=True)
        scale = node(f"scale{j}", "aten.mul.Tensor", source, phase=phase)
        if pad:
            scale = node(f"pad{j}", "aten.constant_pad_nd.default", scale,
                         comm_type="fsdp_grad_pad", phase=phase)
        if extra_work:
            node(f"more{j}", "aten.add.Tensor")
        layout = node(f"layout{j}", "aten.contiguous.default", scale, aliases=True)
        launch = node(f"rs{j}", "_c10d_functional.reduce_scatter_tensor", layout,
                      comm_type="fsdp_reduce_scatter", fsdp_degree=degree)
        wait = node(f"wait{j}", "_c10d_functional.wait_tensor.default", launch)
        node(f"consumer{j}", "aten.t.default", wait, aliases=True)
    return rows


def _index(rows):
    with TemporaryDirectory() as folder:
        (Path(folder) / "rank-0-graph.json").write_text(json.dumps(rows), encoding="utf-8")
        return window_index.build(folder, include_capabilities=False)


class FSDPStrategyTest(TestCase):
    def test_batch_reports_every_window_in_order_without_altering_index(self):
        index = _index(_rows(count=2))
        saved = deepcopy(index)
        out = fsdp_strategy.analyze(index)
        self.assertEqual(index, saved)
        self.assertEqual(out["targets"], ["rs0", "rs1"])
        self.assertEqual(out["readiness"]["targets"], [])
        group, = out["groups"]
        self.assertEqual(group["targets"], out["targets"])
        self.assertEqual(group["windows"], [[0, 3, 5, 6, 7, 1, 3, 1, 10],
                                            [8, 11, 13, 14, 15, 9, 11, 1, 10]])
        self.assertEqual(json.loads(json.dumps(out, allow_nan=False)), out)

    def test_source_readiness_is_separate_from_legal_motion(self):
        for pad in (True, False):
            with self.subTest(pad=pad):
                out = fsdp_strategy.analyze(_index(_rows(count=2, mixed=True, pad=pad)))
                self.assertEqual(out["targets"], [])
                self.assertEqual(out["blocked"], {"preparation_phase": 2})
                ready = out["readiness"]
                self.assertTrue(ready["requires_group_verification"])
                self.assertEqual(ready["targets"], ["rs0", "rs1"])
                self.assertEqual(ready["groups"][0]["windows"][0][-4:], [1, 3, 1, 10])
                self.assertEqual(len(ready["groups"][0]["preparation"]), 3 if pad else 2)

    def test_safe_suffix_after_fixed_padding(self):
        out = fsdp_strategy.analyze(_index(_rows(mixed=True, pad=True, extra_work=True)))
        self.assertEqual(out["targets"], ["rs0"])
        self.assertEqual(out["groups"][0]["windows"][0][5:7], [5, 6])

    def test_barriers_or_aliases_are_not_available_compute(self):
        for update in (dict(barrier="mutation"), dict(barrier="wait"), dict(barrier="collective"),
                       dict(barrier="storage_free"), dict(recomputed=True), dict(phase="forward"),
                       dict(alias=True), dict(mutable=True)):
            with self.subTest(update=update):
                idx = _index(_rows())
                idx["rows"][1].update(update)
                result = fsdp_strategy.analyze(idx)
                self.assertEqual(result["targets"], [])
                self.assertEqual(result["readiness"]["targets"], [])

    def test_ambiguous_partial_shared_and_stale_chains_are_skipped(self):
        for pos, update in ((0, dict(name="scale0")), (3, dict(users_count=2)), (4, dict(inputs_count=2)),
                            (4, dict(mutable=True)), (4, dict(users=["rs1"])), (5, dict(fsdp_degree=None)),
                            (5, dict(inputs=["bad"])), (6, dict(inputs=[])), (6, dict(users=2)),
                            (0, dict(shape=None)), (0, dict(shape=[3])), (3, dict(recomputed=True))):
            with self.subTest(position=pos, change=update):
                idx = _index(_rows())
                idx["rows"][pos].update(update)
                result = fsdp_strategy.analyze(idx)
                self.assertFalse(result["targets"] or result["readiness"]["targets"])
                self.assertEqual(sum(result["blocked"].values()), 1)

    def test_per_chain_memory_and_depth_bounds(self):
        idx = _index(_rows())
        idx["rows"][0]["shape"] = [2**20]
        self.assertEqual(fsdp_strategy.analyze(idx, budget_mib=2)["blocked"], {"over_probe_budget": 1})
        self.assertEqual(fsdp_strategy.analyze(idx, budget_mib=3)["targets"], ["rs0"])
        self.assertEqual(fsdp_strategy.analyze(idx, depth=1)["targets"], [])  # nearest node is a view
        self.assertFalse(fsdp_strategy.analyze(None)["targets"])
        with self.assertRaises(ValueError):
            fsdp_strategy.analyze(idx, depth=0)

    @skipUnless(find_spec("torch"), "requires torch FX")
    def test_joint_window_order_passes_runtime_fx_guard(self):
        import torch
        from graph_rsi.tools.profiler import fx, replay

        rows = _rows(count=2)
        plan = fsdp_strategy.analyze(_index(rows))
        gm, original = replay._project(torch, rows)
        before = fx.snapshot(gm)
        nodes = list(original)
        for _, _, launch, _, _, left, start, _, _ in plan["groups"][0]["windows"]:
            for moving in nodes[start:launch + 1]:
                nodes[left].prepend(moving)
        gm.graph.lint()
        fx.check_schedule(gm, before)
        self.assertEqual([r.name for r in gm.graph.nodes if r.name.startswith(("rs", "work", "wait"))],
                         ["rs0", "work0", "wait0", "rs1", "work1", "wait1"])
