import importlib.util
from unittest import TestCase, skipUnless

from graph_rsi.backends.npu import contract_diagnostic as diag
from graph_rsi.backends.npu.job import _pass_diagnostic
from graph_rsi.experiment.records import json_sha


class ContractHintTest(TestCase):
    def test_only_known_fields_in_receipt(self):
        msg = "ValueError: " + diag.MESSAGE
        _, generic = _pass_diagnostic(msg + " [input:1:private_path]")
        self.assertEqual(generic["stage"], "hp_contract")
        self.assertNotIn("private_path", str(generic))
        _, known = _pass_diagnostic(msg + "\n[rank0]: " + msg + " [output:132:stride]\n/private/name")
        self.assertEqual((known["section"], known["index"], known["field"]), ("output", 132, "stride"))
        self.assertNotIn("private", str(known))
        self.assertEqual(_pass_diagnostic("ValueError: unrelated"), ([], None))

    def test_protocol_and_interface(self):
        self.assertEqual(diag.difference(["old", [], []], ["new", [], []]), "interface:0:structure")
        self.assertEqual(diag.difference(["a", [], [1]], ["a", [], []]), "protocol:0:count")
        self.assertEqual(diag.difference(["a", [], [{"comm_group": 1}]], ["a", [], [{"comm_group": 2}]]),
                         "protocol:0:comm_group")

    @skipUnless(importlib.util.find_spec("torch"), "requires torch")
    def test_real_contract_matches_export_and_layout_still_rejected(self):
        import torch
        from graph_rsi.backends.npu.worker import _contract
        from graph_rsi.tools.graph.codepass import _graph
        from unittest.mock import patch

        g = torch.fx.Graph()
        a = g.placeholder("a")
        a.meta["val"] = torch.empty(2, 3)
        node = g.call_function(torch.ops.aten.clone.default, (a,))
        node.meta["val"] = torch.empty(2, 3)
        g.output((node,))
        gm = torch.fx.GraphModule({}, g)
        rows = _graph(gm)
        before = _contract(gm)
        self.assertEqual(json_sha(diag._exported_contract(rows)), before)
        node.meta["val"] = torch.empty(3, 2).t()
        actual = _contract(gm)
        self.assertNotEqual(actual, before)
        from pathlib import Path
        with patch.object(diag, "load", return_value=rows):
            self.assertEqual(diag.explain(gm, Path("."), before, actual), "output:1:stride")
            self.assertIsNone(diag.explain(gm, Path("."), "stale", actual))
