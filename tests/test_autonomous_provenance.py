"""Static provenance checks. Never import or execute a proposed transform."""
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.tools import research
from graph_rsi.tools.graph.chain import pack


# Synthetic archive entry with a fixed digest to catch incompatible AST serialization.
LAYER = 'def rewrite(gm):\n    for n in gm.graph.nodes:\n        n.update_arg(1, 2)\n'
DIGEST = "fc345a81f044171b0e765285bb2da13fb4de8d4eb5d57a0fb4cdcfded7ba9fe6"
REVISION = "1" * 40
MODULE = "hyper_parallel.compile.passes.nonexistent.fixture"
FILE = MODULE.replace(".", "/") + ".py"
# Nonexistent module and synthetic source pages, with no implementation.
REQUEST = (f"from {MODULE} import FixturePass\n"
           "from hyper_parallel.compile.pass_config import PassConfig\n"
           "def rewrite(gm):\n    FixturePass().run(gm, PassConfig())\n")
AUTHOR = dict(source=REQUEST, observation="已读 fixture.py:11 和 fixture.py:27", kind="rewrite")
DECLARATION = dict(line=11, text="class FixturePass(Base):")
METHOD = dict(line=27, text="    def run(self, gm, config):")
BODY = dict(line=28, text="        raise NotImplementedError")


def page(*items, **changes):
    data = dict(path=FILE, revision=REVISION, operation="read", available=True,
                sha256="a" * 64, items=list(items))
    return {**data, **changes}


class AutonomousProvenanceTest(TestCase):
    @patch.object(research, "_ARCHIVED_PASSES", {DIGEST})
    def test_archived_pass_and_renamed_copy_both_rejected(self):
        renamed = LAYER.replace("gm", "module_arg").replace("for n in", "for node in").replace("n.", "node.")
        for text in (LAYER, "# new label\n" + renamed):
            with self.subTest(original=text == LAYER), self.assertRaisesRegex(ValueError, "RSI"):
                research.check_layer(text.encode())
        self.assertIsNone(research.check_layer(LAYER.replace("1, 2", "1, 3").encode()))

    def test_busy_devices_retry_without_losing_review_and_stop_before_budget(self):
        from types import SimpleNamespace
        from graph_rsi.controller import Controller

        loop = SimpleNamespace(autonomous=True, spec=dict(candidate_analysis=True, device={},
                                                         wait_devices_s=90, deadline=360))
        with patch("graph_rsi.controller.time.time", return_value=100), \
                patch("graph_rsi.backends.npu.transport.wait_idle", side_effect=[False, True]) as poll:
            self.assertTrue(Controller.wait_for_slot(loop))
            self.assertEqual(poll.call_count, 2)
        with patch("graph_rsi.controller.time.time", return_value=160), \
                patch("graph_rsi.backends.npu.transport.wait_idle", return_value=False) as poll:
            self.assertFalse(Controller.wait_for_slot(loop))
            self.assertEqual(poll.call_count, 1)

    def test_model_contract_includes_the_validator_module_allowlists(self):
        from graph_rsi.tools.graph import review as npu_review
        rules = npu_review.python_api()
        self.assertIn("getitem", rules["modules"]["operator"])
        self.assertNotIn("getitem", rules["members"])
        for module, names in npu_review._OTHER.items():
            self.assertEqual(set(rules["modules"][module]), names)

    @patch.object(research, "_ARCHIVED_PASSES", {DIGEST})
    def test_inherited_chain_checks_each_layer(self):
        second = REQUEST.replace("FixturePass", "SecondFixturePass")
        self.assertIsNone(research.check_parent(pack([REQUEST, second])))
        for layers in ([LAYER], [LAYER, REQUEST], [REQUEST, LAYER], [REQUEST, LAYER, second]):
            archive = pack(layers)
            with self.subTest(index=layers.index(LAYER)), self.assertRaisesRegex(ValueError, "RSI"):
                research.check_parent(archive)

    def test_verified_upstream_invocation_can_span_read_pages(self):
        history = [dict(pages=[page(DECLARATION)]), dict(pages=[page(METHOD, BODY)])]
        self.assertIsNone(research.check_layer(REQUEST.encode()))
        self.assertEqual(research.origin(AUTHOR, history, REVISION),
                         dict(mode="hyperparallel", module=MODULE, name="FixturePass", config={}))
        with self.assertRaises(ValueError):
            research.origin(dict(AUTHOR, kind="schedule"), history, REVISION)

    def test_source_evidence_must_cover_the_requested_class_and_its_run(self):
        valid = page(DECLARATION, METHOD, BODY)
        cases = {
            "no reads": [],
            "search only": [dict(valid, operation="search")],
            "wrong revision": [dict(valid, revision="2" * 40)],
            "other module": [dict(valid, path="hyper_parallel/other/fixture.py")],
            "missing declaration": [page(METHOD)],
            "missing method": [page(DECLARATION)],
            "signature only": [page(DECLARATION, METHOD)],
            "docstring only": [page(DECLARATION, METHOD, dict(BODY, text="        'description'"))],
            "truncated signature": [page(DECLARATION, dict(METHOD, text="    def run("),
                                        dict(BODY, text="        self, gm, config"))],
            "no executable code": [page(DECLARATION, METHOD, dict(BODY, text="        ..."))],
            "run belongs to next class": [page(DECLARATION, dict(line=20, text="class Other(Base):"), METHOD, BODY)],
            "redacted method": [page(DECLARATION, dict(METHOD, text="[redacted]"))],
        }
        for name, pages in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                research.origin(AUTHOR, [dict(pages=pages)], REVISION)

    def test_citing_only_an_unrelated_read_does_not_authorize_upstream(self):
        elsewhere = page(dict(line=2, text="class Other(Base):"), path="hyper_parallel/other.py")
        history = [dict(pages=[page(DECLARATION, METHOD, BODY), elsewhere])]
        with self.assertRaises(ValueError):
            research.origin(dict(AUTHOR, observation="已读 other.py:2"), history, REVISION)
