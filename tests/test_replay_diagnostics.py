"""Regression tests for feedback from the isolated two-pass schedule replay."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from graph_rsi.tools.profiler import replay


MOVE = """def rewrite(gm):
    first, second = gm.graph.nodes
    first.prepend(second)
"""


class ReplayDiagnosticsTests(unittest.TestCase):
    def run_source(self, source, *, target="a", guard_error=None):
        # Keep real source review, compilation, rewrite calls and result checks.
        # Two independent nodes suffice to exercise both passes without PyTorch.
        nodes = [Mock(meta={}, target=None) for _ in range(2)]
        originals = {}
        for node, name in zip(nodes, "ab"):
            node.name = name
            node.prepend.side_effect = lambda other: nodes.reverse()
            originals[node] = dict(name=name, target="aten.neg.default", inputs=[])
        graph = SimpleNamespace(nodes=nodes, lint=Mock(), create_node=Mock(return_value=nodes[0]))
        nodes[0].all_input_nodes = ()
        torch = SimpleNamespace(fx=SimpleNamespace(Graph=lambda: graph))
        gm, _ = replay._project(torch, [dict(op="placeholder", name="a", target="a", inputs=[])])
        with (TemporaryDirectory() as folder,
              patch.dict(sys.modules, torch=SimpleNamespace()),
              patch.object(replay, "_project", return_value=(gm, originals)),
              patch.object(replay.prof_fx, "snapshot", return_value={n: (None,) for n in nodes}),
              patch.object(replay.prof_fx, "check_schedule", side_effect=guard_error)):
            (Path(folder) / "rank-0-graph.json").write_text("[]")
            return replay.replay(Path(folder), source.encode(), target=target)

    def test_actionable_source_locations(self):
        for stmt, reason, hint in (("return gm.recompile()", "invalid_return", "None"),
                                   ("torch.ops.aten.neg.default", "rewrite_failed", "import torch"),
                                   ("return 4", "invalid_return", "None")):
            with self.subTest(stmt=stmt):
                result = self.run_source(MOVE + "    " + stmt)
                self.assertFalse(result["valid"])
                self.assertEqual(result["reason"], reason)
                info = result["diagnostic"]
                self.assertEqual((info["attempt"], info["line"]), (1, 4))
                self.assertIn(hint, info["hint"])

    def test_report_crossed_fence_by_original_name(self):
        originals = {n: {"name": n} for n in ("free", "math", "gather")}
        before = dict(free=("storage_free",), math=(None,), gather=("collective",))
        g = SimpleNamespace(nodes=["gather", "math", "free"])
        self.assertEqual(replay._crossing(originals, before, g),
                         [dict(node="free", kind="storage_free"), dict(node="gather", kind="collective")])
        self.assertIsNone(replay._crossing(originals, before, SimpleNamespace(nodes=list(originals))))

    def test_second_pass_failure_and_redaction(self):
        result = self.run_source(MOVE + """    if first.name == "b":
        raise RuntimeError("/private/tensor-data")
""")
        self.assertEqual(result["reason"], "rewrite_failed")
        info = result["diagnostic"]
        self.assertEqual((info["stage"], info["attempt"], info["line"]), ("rewrite", 2, 5))
        self.assertIn("首次回放", info["hint"])
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("<trusted-schedule>", json.dumps(result))

    def test_no_guessed_source_line(self):
        result = self.run_source(MOVE + '    if first.name == "a": return 0\n    return 1')
        self.assertEqual(result["reason"], "invalid_return")
        self.assertNotIn("line", result["diagnostic"])
        result = self.run_source("import os\n" + MOVE)
        self.assertEqual(result["reason"], "source_review_failed")
        self.assertNotIn("attempt", result["diagnostic"])

    def test_guard_and_idempotence_remain_mandatory(self):
        result = self.run_source(MOVE, guard_error=ValueError("private"))
        self.assertEqual(result["reason"], "unsafe_schedule")
        self.assertEqual(result["diagnostic"]["attempt"], 1)
        self.assertNotIn("line", result["diagnostic"])
        self.assertNotIn("private", json.dumps(result))
        result = self.run_source(MOVE)
        self.assertEqual(result["reason"], "non_idempotent")
        self.assertEqual(result["diagnostic"]["attempt"], 2)
        self.assertFalse(result["valid"])

    def test_success_and_legacy_results_unchanged(self):
        source = MOVE.replace("first.prepend(second)", 'if first.name == "a": first.prepend(second)')
        source = '_WINDOWS = (("a", "b"),)\n' + source + "    gm.recompile()\n"
        result = self.run_source(source)
        self.assertTrue(result["valid"])
        self.assertTrue(result["target_changed"])
        self.assertNotIn("diagnostic", result)
        self.assertNotIn("diagnostic", self.run_source(MOVE, target=None))
