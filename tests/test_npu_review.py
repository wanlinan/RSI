"""Offline checks. No candidate is imported or executed."""
from pathlib import Path
import unittest

from graph_rsi.tools.graph.review import review


class NpuReviewTest(unittest.TestCase):
    def test_dsv41_examples_are_supported(self):
        root = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/dsv41"
        for file in ("gather.py", "sinkhorn.py", "spread_zero.py"):
            with self.subTest(file=file):
                self.assertIsNone(review((root / file).read_bytes()))

    def test_new_operators_and_local_helpers(self):
        self.assertIsNone(review(b'''
import torch
import math
import operator

def factors(value, axis=0):
    return math.prod(value.shape[axis:])

def rewrite(gm: torch.fx.GraphModule):
    ops = torch.ops.aten
    for n in list(gm.graph.nodes):
        if n.target is ops.relu.default and factors(n.meta["val"]):
            n.target = ops.clamp_min.default
            n.args = (n.args[0], 0)
'''))

    def test_rejects_unsafe_operations_even_inside_helpers(self):
        for expr in (
            'open("/tmp/p", "w")', 'exec("print(0)")', 'eval("x")', 'globals()', 'locals()',
            'vars(gm)', 'dir(gm)', 'getattr(gm, "graph")', 'setattr(gm, "graph", None)',
            'gm.__class__.__base__', 'type("C", (), {})', '__import__("os")', 'import socket',
            'import torch as t', 'import torch.distributed', 'from torch import load',
            'from torch._subclasses.fake_tensor import FakeTensor as X', 'import os; os.system("id")',
            'torch.load("p")', 'torch.save(gm,"p")', 'torch.ops.load_library("x")',
            'torch._C._dispatch_dump("aten::add")', 'torch.utils.cpp_extension.load("x")',
            'torch.hub.download_url_to_file("x","y")', 'torch.distributed.barrier()',
            'torch.npu.synchronize()', 'torch.ops.aten.from_file.default("x")',
            'aten = torch.ops.aten; aten = torch; aten.save(gm,"x")',
            'aten = torch; aten.load("x")', 't = torch; t.ops.load_library("x")',
            'gm.meta["loader"]("x")', 'gm.graph.python_code()', 'gm.graph = None',
            'torch.fx.map_arg = None', 'torch.Tensor.__init__ = None', 'while True: pass',
        ):
            with self.subTest(expr=expr):
                code = f"import torch\ndef rewrite(gm):\n    def helper():\n        {expr}\n"
                with self.assertRaisesRegex(ValueError, "第 .* 行"):
                    review(code.encode())

    def test_no_top_level_effects_or_ambiguous_entries(self):
        for code in (
            'import torch', 'def rewrite(): pass', 'def rewrite(gm, r): pass',
            'def rewrite(gm): pass\ndef rewrite(gm): pass',
            'def rewrite(gm): pass\nrewrite(None)', 'def rewrite(gm): pass\nx = 1',
            '@list\ndef rewrite(gm): pass', 'def rewrite(gm=list()): pass',
            'def rewrite(gm: list()): pass', 'def rewrite(gm: list().append): pass',
            'class C: pass\ndef rewrite(gm): pass',
            'def rewrite(gm):\n    global torch\n    torch = None',
            'def rewrite(gm):\n    return (lambda: 0)()',
        ):
            with self.subTest(code=code), self.assertRaises(ValueError):
                review(code.encode())

    def test_invalid_bytes_and_syntax(self):
        for raw in (None, b"", b"x" * 262145, b"\xff", b"def rewrite(gm): return \0",
                    b"# coding: latin-1\ndef rewrite(gm): pass", b"def rewrite(gm): break"):
            with self.subTest(length=len(raw or b"")), self.assertRaises(ValueError):
                review(raw)
