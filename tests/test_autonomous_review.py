"""Static checks only. Reuse existing FX fixtures without executing proposals."""
import ast
from pathlib import Path
from unittest import TestCase

from graph_rsi.tools.graph.chain import pack
from graph_rsi.tools.graph.review import hp_request, review, review_authored

if __package__:
    from . import test_comm_pass as comm
    from . import test_prof_replay as replay
else:
    import test_comm_pass as comm
    import test_prof_replay as replay


class AuthoredReviewTest(TestCase):
    # Nonexistent symbols. Neither review path may import the requested class.
    _HP = ("from hyper_parallel.compile.passes.fixture.module import FixturePass\n"
           "from hyper_parallel.compile.pass_config import PassConfig\n"
           "def rewrite(gm):\n    FixturePass().run(gm, PassConfig())\n")

    def test_literal_upstream_request(self):
        self.assertIsNone(hp_request(ast.parse(replay._MOVE)))
        self.assertIsNone(hp_request(ast.parse(comm.source("prefetch"))))
        config = dict(setting=True, number=-4, size=3.5, note="unit", missing=None)
        params = ", ".join(f"{k}={v!r}" for k, v in config.items())
        raw = self._HP.replace("PassConfig()", f"PassConfig({params})").replace(
            "    FixturePass()", "    return FixturePass()")
        a, b, fn = raw.split("\n", 2)
        for source in (self._HP, raw, f"{b}\n{a}\n{fn}"):
            self.assertEqual(hp_request(ast.parse(source)), dict(
                module="hyper_parallel.compile.passes.fixture.module", name="FixturePass",
                config={} if source == self._HP else config))
            review_authored(source.encode())
            review(pack([source, replay._MOVE.decode()]))

    def test_only_complete_declarative_request_is_permitted(self):
        invalid = [self._HP.replace(a, b) for a, b in [
            ("from hyper_parallel", "from .hyper_parallel"),
            ("fixture.module", "_hidden"), ("FixturePass", "_PrivatePass"),
            ("FixturePass", "Unrelated"), ("import FixturePass", "import FixturePass as Alias"),
            ("import FixturePass", "import FixturePass, AnotherPass"),
            ("import PassConfig", "import PassConfig as Config"),
            ("pass_config", "other"), ("rewrite(gm)", "rewrite(gm=None)"),
            ("def rewrite", "@list\ndef rewrite"), ("FixturePass()", "FixturePass(1)"),
            (".run(gm,", ".other(gm,"), (".run(gm,", ".run(gm.graph,"),
            (".run(gm,", ".run(gm, gm,"), ("PassConfig()", "PassConfig(7)"),
            ("PassConfig()", "PassConfig(data=gm)"), ("PassConfig()", "PassConfig(data=[])"),
            ("PassConfig()", "PassConfig(data=func())"), ("PassConfig()", "PassConfig(data=1e999)"),
            ("PassConfig()", "PassConfig(a=1, a=2)"), ("PassConfig()", "PassConfig(**{})"),
            ("PassConfig()", "PassConfig(__hidden=True)"),
        ]]
        invalid += [self._HP + "    gm.graph.lint()\n", "import torch\n" + self._HP]
        for source in invalid:
            with self.subTest(source=source):
                for check in (review, review_authored):
                    with self.assertRaises(ValueError):
                        check(source.encode())

    def test_existing_schedule_and_dataflow_fixtures(self):
        root = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/dsv41"
        for file in ("gather.py", "sinkhorn.py", "spread_zero.py"):
            with self.subTest(file=file):
                self.assertIsNone(review_authored((root / file).read_bytes()))
        self.assertIsNone(review_authored(replay._MOVE))

    def test_archive_and_new_layer_policies_are_distinct(self):
        raw = comm.source("grad_ready")
        for src in (raw, b"\xef\xbb\xbf" + raw, pack([replay._MOVE.decode(), raw.decode()])):
            with self.subTest(length=len(src)):
                self.assertIsNone(review(src))
                with self.assertRaises(ValueError):
                    review_authored(src)

    def test_rejects_unchanged_source_or_unused_helpers(self):
        for body in (
            "pass", "return gm", "gm.graph.lint()", "gm.graph.eliminate_dead_code()",
            "for n in gm.graph.nodes: n.target = n.target",
            "for n in gm.graph.nodes: n.meta.update({})",
            "items = []\n    for n in gm.graph.nodes: items.append(n)",
            "for n in gm.graph.nodes: n.append(n)",
            "for n in gm.graph.nodes: n.prepend(n.prev)",
            "for n in gm.graph.nodes: n.replace_all_uses_with(n)",
            "for n in gm.graph.nodes: n.replace_input_with(n, n)",
            "if False: gm.graph.erase_node(None)",
            "return gm\n    gm.graph.erase_node(None)",
        ):
            with self.subTest(body=body):
                raw = f"def rewrite(gm):\n    {body}\n".encode()
                with self.assertRaises(ValueError):
                    review_authored(raw)
        helper = replay._MOVE.replace(b"def rewrite(", b"def local(")
        with self.assertRaises(ValueError):
            review_authored(helper + b"\ndef rewrite(gm): return gm\n")
        self.assertIsNone(review_authored(helper + b"\ndef rewrite(gm): return local(gm)\n"))

    def test_imports_and_source_checks_still_apply(self):
        for prefix in (b"import graph_rsi", b"import hyper_parallel", b"import os", b"import torch.fx.passes"):
            with self.subTest(prefix=prefix), self.assertRaises(ValueError):
                review_authored(prefix + b"\n" + replay._MOVE)
        for raw in (None, b"", b"\xff", b"def rewrite(gm): return getattr(gm, 'graph')"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                review_authored(raw)
