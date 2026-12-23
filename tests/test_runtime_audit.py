"""Runtime-only changes must run on each rank, including in the ABBA legs."""
import importlib
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.backends.npu import experiment, verify
from graph_rsi.experiment.records import sha
from graph_rsi.tools.graph import hp_patch


class TestRuntimeAudit(TestCase):
    def test_new_runtime_module_must_be_covered_independently_of_the_inherited_graph(self):
        graph = ("a"*64, "b"*64)
        original = dict(original=graph[0], traced=graph[1], modules={"graph": "c"*64})
        parent = (*graph, original)
        delta = dict(before={"optimizer": "d"*64}, lines={"optimizer": [31]})
        hp = dict(original, modules=dict(original["modules"], optimizer="e"*64), runtime_delta=delta)
        children = [(*graph, hp)]*8
        self.assertTrue(verify.changed_on_device([parent]*8, children))
        for broken in [dict(hp, modules=dict(hp["modules"], graph="f"*64)),
                       dict(hp, traced=None), dict(hp, traced=graph[0]),
                       dict(hp, runtime_delta=dict(delta, lines={"graph": [31]})),
                       dict(hp, runtime_delta=dict(delta, before={"optimizer": "e"*64}))]:
            self.assertFalse(verify.changed_on_device([parent]*8, children[:7]+[(*graph, broken)]))
        # A genuine graph change still uses the regular graph checks.
        self.assertTrue(verify.changed_on_device([parent]*8, [(graph[0], "f"*64, original)]*8))

    def test_same_graph_requires_matching_execution_on_every_rank(self):
        digest = "d"*64
        base = dict(before="a"*64, after="a"*64, edits=[dict(sha256=digest)], hits=[1])
        hp = dict(original=base["before"], traced=base["before"], modules={"m": "b"*64}, executed_lines={"m": [9]})
        def row(data):
            return dict(audit=dict(python=dict(base, hp=data)))
        experiment.check_pass([row(hp)]*8, digest)
        for broken in [None, {}, dict(hp, executed_lines={"m": []}), dict(hp, executed_lines={"n": [1]}),
                       dict(hp, original="e"*64), dict(hp, modules={"m": "fake"})]:
            with self.subTest(data=broken), self.assertRaises(ValueError):
                experiment.check_pass([row(hp)]*7 + [row(broken)], digest)
        a = (base["before"], base["after"], hp)
        self.assertFalse(verify.distinct(a, a))
        self.assertTrue(verify.distinct((*a[:2], None), a))
        self.assertFalse(verify.distinct(a, (*a[:2], dict(hp, executed_lines={"m": [12]}))))
        control = (*a[:2], None)
        self.assertFalse(verify.changed_on_device([control]*8, [a]*7 + [control]))
        self.assertTrue(verify.changed_on_device([control]*8, [a]*8))

    @skipUnless(hasattr(sys, "monitoring"), "Python 3.12 warmup monitor")
    def test_import_and_unexecuted_branch_do_not_count(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "path", [tmp, *sys.path]):
            file = Path(tmp) / "check_eager_source.py"
            file.write_text("def run(x):\n    if x:\n        return x + 1\n    return x\n")
            src = file.read_text().replace("x + 1", "x * 2")
            state = [sys.monitoring.get_tool(i) for i in range(6)]
            with hp_patch.overlay({file.stem: (file, src)}) as active:
                mod = importlib.import_module(file.stem)
                for key in ("python", "comparison"):
                    hp = dict(original="a"*64, traced="a"*64, modules=active.receipt())
                    with self.assertRaisesRegex(ValueError, "no_effect"):
                        with active.record_execution({key:dict(hp=hp)}):
                            mod.run(0)
                    self.assertFalse(verify.runtime_hit(hp))
                    with active.record_execution({key:dict(hp=hp)}):
                        self.assertEqual(mod.run(3),6)
                    self.assertEqual(hp["executed_lines"], {file.stem:[3]})
                    self.assertTrue(verify.runtime_hit(hp))
                    self.assertEqual(hp["modules"][file.stem], sha(src.encode()))
                    self.assertEqual(state, [sys.monitoring.get_tool(i) for i in range(6)])

    @skipUnless(hasattr(sys, "monitoring"), "Python 3.12 warmup monitor")
    def test_eager_layer_on_changed_graph_only_counts_new_lines_on_all_ranks(self):
        with TemporaryDirectory() as tmp, patch.object(sys, "path", [tmp, *sys.path]):
            file = Path(tmp) / "incremental_eager.py"
            name = file.stem
            file.write_text("def run(x):\n    if x:\n        return x + 1\n    return 0\n")
            prior = file.read_text().replace("return 0", "return -1")
            src = prior.replace("x + 1", "x * 2")
            old = dict(original="a"*64, traced="b"*64, modules={name: sha(prior.encode())})
            parent = (old["original"], old["traced"], old)
            with hp_patch.overlay({name: (file, src)}) as active:
                mod = importlib.import_module(name)
                for key in ("python", "comparison"):
                    hp = dict(old, modules=active.receipt())
                    child = (*parent[:2], hp)
                    with active.record_execution({key: dict(hp=hp)}, prior={name: prior}):
                        self.assertEqual(mod.run(0), -1)
                    self.assertNotIn("runtime_delta", hp)
                    self.assertFalse(verify.changed_on_device([parent]*8, [child]*8))
                    with active.record_execution({key: dict(hp=hp)}, prior={name: prior}):
                        self.assertEqual(mod.run(3), 6)
                    self.assertEqual(hp["runtime_delta"]["lines"], {name: [3]})
                    self.assertTrue(verify.changed_on_device([parent]*8, [child]*8))
                    for broken in [None, {}, dict(before=old["modules"], lines={name: []}),
                                   dict(before={name: "c"*64}, lines={name: [3]}),
                                   dict(before=old["modules"], lines={"other": [3]})]:
                        bad = (*parent[:2], dict(hp, runtime_delta=broken))
                        self.assertFalse(verify.changed_on_device([parent]*8, [child]*7+[bad]))
