"""Preflight advice applies to new rewrites without reinterpreting old source."""
from unittest import TestCase

from graph_rsi.tools.graph import review


class RewriteContractTest(TestCase):
    def test_api_describes_replay(self):
        hint = review.python_api()["rewrite"]
        for text in ("import torch", "None", "gm", "两次", "gm.graph", "gm.recompile()"):
            self.assertIn(text, hint)

    def test_missing_import_and_numeric_return_together(self):
        raw = b"""def rewrite(gm):
    with gm.graph.inserting_before(next(iter(gm.graph.nodes))):
        gm.graph.call_function(torch.ops.aten.neg.default, ())
    return 1
"""
        review.review_authored(raw)
        self.assertEqual(review.unpack(raw), [raw])
        with self.assertRaisesRegex(ValueError, "3 行.*import torch.*4 行.*None"):
            review.check_rewrite_contract(raw)
        for prefix in (b"import torch\n", b""):
            valid = prefix + raw.replace(b"return 1", b"return gm")
            if not prefix:
                valid = valid.replace(b"    with", b"    import torch\n    with")
            review.check_rewrite_contract(valid)

    def test_literal_schedule_table(self):
        rewrite = b"def rewrite(gm):\n    a, b = gm.graph.nodes\n    a.prepend(b)\n"
        table = b'_WINDOWS = (("a", "b"), (-1, 3.5, None, True))\n'
        source = table + rewrite
        review.review_authored(source)
        self.assertEqual(review.unpack(review.pack([source.decode()] * 2)), [source, source])
        for bad in (b"X = (len('x'),)", b"X = ([1],)", b"X = (1e500,)", b"X = (*(),)",
                    b"X = 1\nX = 2", b"rewrite = 0", b"len = 1", b"torch = 2", b"_graph_arg = 0",
                    b"__name__ = 1", b"X = Y = 3", b"targets = ('a',)"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                review.review_authored(bad + b"\n" + rewrite)

    def test_recompile_allowed_but_not_count(self):
        source = b"def rewrite(graph):\n    graph.recompile()\n    return len(graph.graph.nodes)\n"
        with self.assertRaisesRegex(ValueError, "3 行.*None"):
            review.check_rewrite_contract(source, schedule=True)
        review.check_rewrite_contract(source.replace(b"len(graph.graph.nodes)", b"graph"), schedule=True)
        for result in (b"0", b"-1", b"3.5"):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, "None"):
                review.check_rewrite_contract(b"def rewrite(gm):\n    return " + result)

    def test_helper_scopes_and_dead_code(self):
        raw = b"""def rewrite(gm):
    def helper(x):
        import torch
        x.recompile()
        return 1
    ignored = False and torch.ops.aten.neg.default
    t: torch.Tensor
    if False:
        return torch.ops.aten.neg.default
    return None
    op = torch.ops.aten.neg.default
    return 1
"""
        review.check_rewrite_contract(raw, schedule=True)
        with self.assertRaisesRegex(ValueError, "import torch"):
            review.check_rewrite_contract(raw.replace(b"return None", b"op = torch.ops.aten.neg.default"))
        review.check_rewrite_contract(b"def len(x): return x\ndef rewrite(gm): return len(gm)")
        review.check_rewrite_contract(b"def rewrite(gm):\n    gm = gm.graph\n    gm.recompile()", schedule=True)
        review.check_rewrite_contract(b"targets = ('x',)\ndef kernel(x): return 1")

    def test_metadata_layout_propagation_for_fused_cast(self):
        source = b'''import torch
def rewrite(gm):
    src = next(iter(gm.graph.nodes))
    node = gm.graph.call_function(torch.ops.aten.view.default, (src, (2, 4)))
    node.meta["val"] = src.meta["val"].view(2, 4).transpose(0, 1)
    return gm
'''
        review.review_authored(source)
        review.check_rewrite_contract(source)
        self.assertIn("view", review.python_api()["metadata_layout"])
        for bad in (b'src', b'src.meta["other"]', b'src.meta[key]', b'torch'):
            with self.subTest(receiver=bad), self.assertRaises(ValueError):
                review.review_authored(source.replace(b'src.meta["val"]', bad))
        for bad in (b'transpose_', b'resize_', b'as_strided_', b'untyped_storage'):
            with self.subTest(op=bad), self.assertRaises(ValueError):
                review.review_authored(source.replace(b'transpose', bad))
        with self.assertRaises(ValueError):
            review.review(b"targets = ('x',)\ndef kernel(x): return x.meta['val'].view(2, 4)")
