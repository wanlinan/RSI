"""Structural replay on FX fixtures with no distributed process or accelerator."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from graph_rsi.tools.graph.codepass import _graph
from graph_rsi.tools.profiler.replay import replay

try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    torch = None


_MOVE = b"""
def rewrite(gm):
    for n in list(gm.graph.nodes):
        if (n.meta.get("comm_type") == "fsdp_all_gather" and len(n.args) == 3
                and n.prev.target is torch.ops.aten.mm.default):
            n.prev.prepend(n)
    return gm
import torch
"""


class ReplayInputTest(unittest.TestCase):
    def test_missing_graph_and_source_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertEqual(replay(folder, _MOVE)["reason"], "missing_rank_zero_graph")
            (folder / "rank-0-graph.json").write_text("[]")
            result = replay(folder, b"import os\ndef rewrite(gm): pass")
            self.assertEqual(result["reason"], "source_review_failed")
            self.assertFalse(result["valid"])
            with patch.dict("sys.modules", {"torch": None}):
                self.assertEqual(replay(folder, _MOVE)["reason"], "torch_unavailable")


@unittest.skipUnless(torch, "requires PyTorch")
class ReplayTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.path = self.root / "rank-0-graph.json"
        g = torch.fx.Graph()
        x = g.placeholder("x")
        a = g.call_function(torch.ops.aten.mm.default, (x, x))
        b = g.call_function(torch.ops.aten.mm.default, (x, a))
        c = g.call_function(torch.ops._c10d_functional.all_gather_into_tensor, (x, 4, "secret_group"))
        c.meta.update(comm_type="fsdp_all_gather", fsdp_degree=4)
        w = g.call_function(torch.ops._c10d_functional.wait_tensor.default, (c,))
        v = g.call_function(torch.ops.aten.view.default, (w, [2, 4]))
        y = g.call_function(torch.ops.aten.add.Tensor, (v, b), {"alpha": 1})
        g.output((y, {"other": b}))
        self.rows = _graph(torch.fx.GraphModule({}, g))
        self.path.write_text(json.dumps(self.rows))

    def test_legal_projection_keeps_args_and_never_runs(self):
        src = _MOVE.replace(b"n.prev.prepend(n)", b"n.prev.prev.prepend(n)")
        with patch.object(torch.fx.GraphModule, "__call__", side_effect=AssertionError):
            res = replay(self.root, src)
        self.assertTrue(res["available"])
        self.assertTrue(res["valid"], res)
        self.assertEqual(res["affected_launches"], [3])
        self.assertFalse(res["measured"])
        self.assertEqual((res["moved_positions"], res["moved_launches"], res["moved_waits"]), (3, 1, 0))
        self.assertEqual(res["before"]["fsdp_all_gather"]["immediate_wait"], 1)
        self.assertEqual(res["after"]["fsdp_all_gather"]["scheduled_compute"], 2)
        self.assertNotIn("secret_group", json.dumps(res))
        self.assertEqual(json.loads(self.path.read_bytes()), self.rows)

    def test_non_idempotence_no_effect_and_lint(self):
        self.assertEqual(replay(self.root, _MOVE)["reason"], "non_idempotent")
        self.assertEqual(replay(self.root, b"def rewrite(gm): pass")["reason"], "no_effect")
        bad = _MOVE.replace(b"n.prev.prepend(n)", b"n.next.append(n)")
        self.assertEqual(replay(self.root, bad)["reason"], "graph_order")

    def test_opaque_barriers_phase_and_bucket_boundaries(self):
        src = _MOVE.replace(b"n.prev.prepend(n)", b"n.prev.prev.prepend(n)")
        for attr in ({"target": "unknown.module._custom"}, {"phase": "backward"},
                     {"recomputed": True}, {"fsdp_bucket_id": 0}, {"comm_type": "fsdp_reshard_free"}):
            with self.subTest(attr=attr):
                self.path.write_text(json.dumps([self.rows[0], dict(self.rows[1], **attr), *self.rows[2:]]))
                result = replay(self.root, src)
                self.assertEqual(result["reason"], "unsafe_schedule")
                self.assertEqual(result["opaque_calls"], int("target" in attr))

    def test_npu_target_string_matches_while_guard_still_blocks_crossing(self):
        self.rows[2]["target"] = "npu._npu_dtype_cast.default"
        self.path.write_text(json.dumps(self.rows))
        raw = _MOVE.replace(b"n.prev.target is torch.ops.aten.mm.default",
                            b'str(n.prev.target) == "npu._npu_dtype_cast.default"')
        self.assertEqual(replay(self.root, raw)["reason"], "unsafe_schedule")

    def test_invalid_edges_and_non_scheduling_edit(self):
        edit = b"import torch\ndef rewrite(gm): list(gm.graph.nodes)[1].target = torch.ops.aten.add.Tensor"
        self.assertEqual(replay(self.root, edit)["reason"], "unsafe_schedule")
        meta = b'def rewrite(gm): list(gm.graph.nodes)[3].meta.update(fsdp_degree=1)'
        self.assertEqual(replay(self.root, meta)["reason"], "metadata_changed")
        self.rows[2]["inputs"] = []
        self.path.write_text(json.dumps(self.rows))
        self.assertEqual(replay(self.root, _MOVE)["reason"], "invalid_fx_dump")

    def test_no_exception_or_source_disclosure(self):
        result = replay(self.root, b'def rewrite(gm): raise RuntimeError("/private/token")')
        self.assertEqual(result["reason"], "rewrite_failed")
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("secret", json.dumps(result))
