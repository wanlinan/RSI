"""Exercise the DSV4.1 lookup rewrite without materializing the full FP32 gather."""
import unittest

try:
    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from examples.hyperinfrarsi.dsv41.spread_zero import rewrite
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


def fixture(width=128, rows=1152, count=131072, *, index_dtype=None, extra_use=False):
    graph, aten = torch.fx.Graph(), torch.ops.aten
    source, keys = graph.placeholder("source"), graph.placeholder("keys")
    bank = graph.call_function(aten.view.default, (source, [-1, width]))
    ids = graph.call_function(aten.view.default, (keys, [-1]))
    take = graph.call_function(aten.index_select.default, (bank, 0, ids))
    view = graph.call_function(aten.view.default, (take, [1, 256, count // 256, width]))
    cast = graph.call_function(aten._to_copy.default, (view,), {"dtype": torch.float32})
    graph.output((cast, take) if extra_use else cast)
    # As on the trainer, shape propagation and the graph may use distinct fake modes.
    with FakeTensorMode():
        bank.meta["val"] = torch.empty(rows, width, dtype=torch.bfloat16)
        take.meta["val"] = torch.empty(count, width, dtype=torch.bfloat16)
    with FakeTensorMode():
        ids.meta["val"] = torch.empty(count, dtype=index_dtype or torch.int64)
    return torch.fx.GraphModule({}, graph), bank, ids, take, view, cast


def operands(gm, take):
    """Execute exactly the rewritten table and index computations on CPU."""
    prefix, env = torch.fx.Graph(), {}
    for node in gm.graph.nodes:
        if node is take:
            prefix.output((env[take.args[0]], env[take.args[2]]))
            return torch.fx.GraphModule({}, prefix)
        env[node] = prefix.node_copy(node, env.__getitem__)
    raise AssertionError("Original gather was removed")


@unittest.skipIf(torch is None, "Requires PyTorch FX")
class SpreadZeroTest(unittest.TestCase):
    def test_zero_replicas_and_unchanged_nonzero_lookups(self):
        for width in (128, 512):
            with self.subTest(width=width):
                gm, _, _, take, view, cast = fixture(width)
                rewrite(gm)
                gm.graph.lint()
                self.assertEqual(take.args[1], 0)
                self.assertIs(view.args[0], take)
                self.assertIs(cast.args[0], view)
                self.assertEqual(cast.kwargs, {"dtype": torch.float32})
                after = str(gm.graph)
                rewrite(gm)
                self.assertEqual(str(gm.graph), after)
                bank = torch.randn((1152, width), generator=torch.Generator().manual_seed(42)).bfloat16()
                ids = torch.arange(131072) % 1152
                ids[:257] = 0
                ids[-3:] = torch.tensor([1, 1151, 0])
                original_bank, original_ids = bank.clone(), ids.clone()
                table, mapped = operands(gm, take)(bank, ids)
                self.assertTrue(torch.equal(bank, original_bank))
                self.assertTrue(torch.equal(ids, original_ids))
                self.assertEqual(tuple(table.shape), (1280, width))
                self.assertTrue(torch.equal(table[:1152], bank))
                self.assertTrue(torch.equal(table[1152:], bank[:1].expand(128, width)))
                expected = torch.where(ids == 0, 1152 + torch.arange(ids.numel()) % 128, ids)
                self.assertTrue(torch.equal(mapped, expected))
                # Directly compare all replica positions and the legal boundary rows.
                chosen = torch.tensor([*range(257), -3, -2, -1])
                self.assertTrue(torch.equal(torch.index_select(table, 0, mapped[chosen]),
                                            torch.index_select(bank, 0, ids[chosen])))

    def test_invalid_indices_stay_invalid_even_in_the_replica_range(self):
        gm, _, _, take, _, _ = fixture()
        rewrite(gm)
        bank = torch.zeros(1152, 128, dtype=torch.bfloat16)
        ids = torch.zeros(131072, dtype=torch.int64)
        limits = torch.iinfo(torch.int64)
        invalid = [-1, limits.min, 1152, 1153, 1279, 1280, limits.max]
        ids[:len(invalid)] = torch.tensor(invalid)
        table, mapped = operands(gm, take)(bank, ids)
        self.assertEqual(table.shape[0], 1280)
        for pos, old in enumerate(invalid):
            with self.subTest(old=old):
                new = mapped[pos].item()
                self.assertTrue(new < 0 if old < 0 else new >= table.shape[0])
                with self.assertRaises((IndexError, RuntimeError)):
                    torch.index_select(table, 0, mapped[pos:pos + 1])

    def test_skip_unverified_shapes_consumers_and_stages(self):
        cases = {"rows": dict(rows=1151), "width": dict(width=64), "count": dict(count=65536),
                 "dtype": dict(index_dtype=torch.int32), "escape": dict(extra_use=True),
                 "backward": {}, "recompute": {}, "comm": {}, "missing": {}, "cast": {}}
        for case, kwargs in cases.items():
            with self.subTest(case=case):
                gm, bank, ids, take, view, cast = fixture(**kwargs)
                if case == "backward":
                    take.meta["autograd_backward"] = True
                elif case == "recompute":
                    view.meta["ac_recomputed"] = True
                elif case == "comm":
                    ids.meta["comm_type"] = "all_gather"
                elif case == "missing":
                    bank.meta.pop("val")
                elif case == "cast":
                    cast.kwargs = {"dtype": torch.float16}
                before = str(gm.graph)
                rewrite(gm)
                gm.graph.lint()
                self.assertEqual(str(gm.graph), before)
