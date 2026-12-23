"""Fresh parent and child graphs, profiler output, and both ABBA references."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipIf
from unittest.mock import patch

from graph_rsi.backends.npu import compare_worker, experiment, pass_worker, verify
from graph_rsi.tools.graph import chain as npu_chain, passes
from graph_rsi.backends.npu import worker
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.judge import MIB
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.contract import baseline

try:
    import torch
except ModuleNotFoundError:
    torch = None


def layer(old, new):
    return f"""import torch
def rewrite(gm):
    for n in gm.graph.nodes:
        if n.op == 'call_function' and n.target is torch.ops.aten.{old}.default:
            n.target = torch.ops.aten.{new}.default
"""


class ContinuousVerifyTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.parent = self.root / "parent.py"
        self.child = self.root / "child.py"
        first, second = layer("abs", "neg"), layer("neg", "relu")
        self.parent.write_bytes(npu_chain.pack([first]))
        self.child.write_bytes(npu_chain.pack([first, second]))
        self.a, self.b = sha(self.parent.read_bytes()), sha(self.child.read_bytes())
        self.env = dict(GRAPH_RSI_TRUST_PYTHON="1", GRAPH_RSI_PARENT_SHA256=self.a,
                        GRAPH_RSI_PARENT=str(self.parent), GRAPH_RSI_PASS=str(self.child),
                        GRAPH_RSI_SHA256=self.b, GRAPH_RSI_MIN_GAIN="0.005", RANK="0",
                        GRAPH_RSI_RECORD_FX="1", RSI_TRIAL_DIR=str(self.root))

    @skipIf(torch is None, "requires PyTorch")
    def test_workers_audit_and_execute_each_layer_in_order(self):
        def train():
            graph = torch.fx.Graph()
            x = graph.placeholder("x")
            y = graph.call_function(torch.ops.aten.abs.default, (x,))
            graph.output(y)
            gm = torch.fx.GraphModule({}, graph)
            self.audit = {}
            passes.ProfilePass([], self.audit).run(gm, None)
            self.op = y.target

        with patch.dict(os.environ, self.env), patch.object(worker, "main", train), redirect_stdout(StringIO()):
            pass_worker.main()
            preflight = self.audit["python"]
            self.assertEqual(preflight["layer_hits"], [1, 1])
            self.assertEqual(preflight["edits"][0]["sha256"], self.b)
            graph = load(self.root / "rank-0-graph.json")
            self.assertEqual(graph[1]["target"], "aten.relu.default")
            os.environ.update(GRAPH_RSI_RECORD_FX="0", GRAPH_RSI_VARIANT="A")
            compare_worker.main()
            self.assertIs(self.op, torch.ops.aten.neg.default)
            control = self.audit["comparison"]
            self.assertEqual(control["after"], preflight["layers"][0]["after"])
            self.assertEqual(control["parent_sha256"], self.a)
            os.environ["GRAPH_RSI_VARIANT"] = "B"
            compare_worker.main()
            self.assertIs(self.op, torch.ops.aten.relu.default)
            self.assertEqual(self.audit["comparison"]["after"], preflight["after"])
            self.assertEqual(self.audit["comparison"]["min_gain"], .005)
            os.environ.update(GRAPH_RSI_VARIANT="A", GRAPH_RSI_PARENT_SHA256="", GRAPH_RSI_PARENT="")
            compare_worker.main()
            self.assertIs(self.op, torch.ops.aten.abs.default)
            self.assertEqual(self.audit["comparison"]["after"], preflight["before"])

    def fixtures(self, parent=True):
        folders = ["baseline", f"preflight/{self.b}", *experiment.ORDER]
        if parent:
            folders.append(f"preflight/{self.a}")
        for name in folders:
            folder = self.root / name
            folder.mkdir(parents=True)
            save(folder / "request.json", dict(spec=baseline(), contract=verify.CONTRACT, profile=False))
            (folder / "exit.code").write_text("0")
            (folder / "config.sha256").write_text("c" * 64 + "  config.yaml")
            key = (self.a if parent else "") if name.startswith("A") else self.b
            if name.startswith("preflight"):
                key = folder.name
            if name == "baseline":
                key = ""
            ms = {"": 100, self.a: 99.6, self.b: 99.0}[key]
            before, after = "0" * 64, {"": "0", self.a: "1", self.b: "2"}[key] * 64
            audit = {}
            if name.startswith("preflight"):
                audit["python"] = dict(before=before, after=after, edits=[dict(sha256=key)], hits=[1])
            elif name in experiment.ORDER:
                audit["comparison"] = dict(variant=name[0], sha256=self.b, parent_sha256=self.a if parent else "",
                                           min_gain=.005, before=before, after=after)
            steps = [dict(step=i + 1, ms=ms, loss=1., grad_norm=2., sample=[3.], input_hash="a" * 64,
                          tokens=1024, peak_bytes=(1020 if key else 1000) * MIB,
                          reserved_bytes=2000 * MIB, captures=0, replays=0) for i in range(30)]
            for rank in range(8):
                save(folder / f"rank-{rank}.json", dict(rank=rank, world_size=8, spec=baseline(),
                     steps=steps, compile_ms=45, sample_names=["test"], audit=audit))

    def report(self):
        return verify.verify(self.root, self.child, parent_sha256=self.a, min_gain=.005)

    def test_dual_measurements_and_cumulative_limits(self):
        self.fixtures()
        with patch.dict(os.environ, self.env):
            experiment.plan(self.root, "A1", "c" * 64, self.b)
        report = self.report()
        self.assertEqual(report["status"], "accepted")
        self.assertAlmostEqual(report["gain"], .6 / 99.6)
        self.assertAlmostEqual(report["cumulative_gain"], .01)
        self.assertEqual(report["gate"], .005)
        self.assertEqual(report["original"]["step_ms"], 100.)
        path = self.root / "B4/rank-7.json"
        rank = load(path)
        rank["steps"][0]["peak_bytes"] = 1031 * MIB
        save(path, rank)
        w = self.report()["windows"][1]
        self.assertEqual(w["reasons"], ["B4_cumulative_memory"])
        self.assertEqual(w["memory"]["B4"]["max_extra_mib"], 11)
        self.assertEqual(w["cumulative_memory"]["B4"]["max_extra_mib"], 31)

    def test_second_window_noise_applies_to_both_windows_and_cli(self):
        self.fixtures()
        self.assertEqual(verify.WINDOWS, (("A1", "B1", "B2", "A2"), ("A3", "B3", "B4", "A4")))
        self.assertEqual(experiment.ORDER, sum(verify.WINDOWS, ()))
        path = self.root / "A4/rank-7.json"
        rank = load(path)
        for step in rank["steps"]:
            step["ms"] = 102.
        save(path, rank)
        output = StringIO()
        with redirect_stdout(output):
            code = verify.main(["--root", str(self.root), "--pass-py", str(self.child),
                                "--parent-sha256", self.a, "--min-gain", "0.005"])
        report = json.loads(output.getvalue())
        self.assertEqual((code, report["status"]), (1, "rejected"))
        self.assertAlmostEqual(report["gate"], (102 - 99.6) / 99.6)
        self.assertIn("steady_gain", report["windows"][0]["reasons"])
        self.assertNotIn("sample_names", output.getvalue())
        self.assertNotIn(self.root.name, output.getvalue())

    def test_wrong_parent_and_wrong_applied_graph_rejected(self):
        self.fixtures()
        path = self.root / "A3/rank-2.json"
        rank = load(path)
        for fields in (dict(parent_sha256="c" * 64), dict(after="7" * 64), dict(min_gain=.003)):
            with self.subTest(fields=fields):
                comparison = rank["audit"]["comparison"] | fields
                save(path, dict(rank, audit=dict(comparison=comparison)))
                self.assertEqual(self.report()["trial"], "A3")
        save(path, rank)
        path = self.root / "baseline/rank-6.json"
        rank = load(path)
        rank["steps"][1]["loss"] = .9
        save(path, rank)
        self.assertEqual(self.report()["status"], "invalid")

    def test_initial_promotion_pairs_with_raw_graph(self):
        self.fixtures(parent=False)
        report = verify.verify(self.root, self.child, min_gain=.005)
        self.assertEqual(report["status"], "accepted")
        self.assertEqual(report["parent_sha256"], "")
        self.assertEqual(verify.verify(self.root, self.child)["status"], "invalid")
        for i in range(8):
            item = self.root / f"baseline/rank-{i}.json"
            rank = load(item)
            for step in rank["steps"]:
                step["ms"] = 95.
            save(item, rank)
        report = verify.verify(self.root, self.child, min_gain=.005)
        self.assertEqual(report["status"], "rejected")
        self.assertIn("cumulative_gain", report["windows"][0]["reasons"])
