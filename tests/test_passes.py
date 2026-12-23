"""Exercise the read-only NPU pipeline hook without device dependencies."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.experiment.records import load
from graph_rsi.tools.graph import passes


class ProfilePassTest(TestCase):
    def test_reject_combined_rules(self):
        with self.assertRaises(ValueError):
            passes.ProfilePass([{"kind": "extra"}], {})

    def test_only_profiled_rank_zero_exports_the_graph(self):
        graph = SimpleNamespace(meta={"fsdp_grad_overlap": {"launches_advanced": 2}, "private": "private"})
        rows = [{"name": "input"}]
        with (TemporaryDirectory() as temp,
              patch.object(passes, "_graph", return_value=rows) as export,
              patch.object(passes, "_fingerprint", return_value="a" * 64),
              patch.object(passes, "graph_summary", return_value={"calls": 1})):
            output = Path(temp) / "rank-0-graph.json"
            for rank, record in (("0", "0"), ("1", "1"), ("0", "1")):
                with (self.subTest(rank=rank, record=record),
                      patch.dict(os.environ, RANK=rank, GRAPH_RSI_RECORD_FX=record, RSI_TRIAL_DIR=temp)):
                    audit = {}
                    self.assertIs(passes.ProfilePass([], audit).run(graph, None), graph)
                    self.assertEqual(audit["graph"], {"calls": 1})
                    self.assertEqual(audit["before"], audit["after"])
                    self.assertEqual(audit["native"], {"fsdp_grad_overlap": {"launches_advanced": 2}})
                    self.assertEqual(output.exists(), rank == "0" and record == "1")
            self.assertEqual(load(output), rows)
            export.assert_called_once_with(graph)
