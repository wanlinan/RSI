"""Optimizer attribution, archive compatibility and source evidence. No model or device required."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from graph_rsi.experiment.records import load, save, sha
from graph_rsi.memory import refinement
from graph_rsi.tools import research


SOURCE = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
RUNTIME = ("import torch\ntargets = ('relu_default',)\ndef kernel(x):\n"
           "    return torch.ops.aten.clamp_min.default(x, 0)\n")
UPSTREAM = ("from hyper_parallel.compile.passes.relu import ReluPass\n"
            "from hyper_parallel.compile.pass_config import PassConfig\n"
            "def rewrite(gm):\n    return ReluPass().run(gm, PassConfig())\n")


class AuthorshipTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        out = Path(folder.name)
        self.sessions = out / ("api-" + "a"*32) / "sessions"
        for role in ("optimizer", "lead", "reviewer"):
            (self.sessions / role).mkdir(parents=True)
        self.loop = SimpleNamespace(out=out, revision="hp", team=SimpleNamespace(directory=self.sessions))
        self.tools = SimpleNamespace(out=out, device={"identity": {"hp": "hp"}}, spec={"autonomous": True})
        self.event = dict(parent=sha(b"parent"), sha256=sha(b"chain"), direction="relu", hypothesis={})
        self.view = dict(parent=self.event["parent"], task="submit_pass", autonomous=True)
        self.author = dict(action="propose", source=SOURCE, kind="rewrite", direction="relu",
                           observation="Prof", scope=dict(anchor="relu_default", purpose="improve"))
        self.history = [dict(pages=[dict(available=True, operation="read", revision="hp",
                                       path="hyper_parallel/compile/passes/relu.py", sha256=sha(b"hp"),
                                       items=[dict(line=i+1, text=line) for i, line in enumerate(
                                           ("class ReluPass(Base):", "    def run(self, gm, cfg):", "        return gm"))])])]

    def submit(self, role="optimizer", verdict="approve", reviewer_session="other"):
        save(self.sessions / role / "0001.json", dict(view=self.view, result=self.author, session_id="author"))
        layer, chain = sha(self.author["source"].encode()), self.event["sha256"]
        if role == "lead":
            review = dict(parent=self.view["parent"], proposal=self.author, layer_sha256=layer,
                          chain_sha256=chain, scope=self.author["scope"])
            save(self.sessions / "reviewer/0002.json", dict(view=review, session_id=reviewer_session,
                                                           result=dict(verdict=verdict)))
        if self.tools.spec["autonomous"]:
            digest = research.receipt(self.loop, role, 1, layer, chain, self.view, self.author,
                                      **({"review_turn": 2} if role == "lead" else {}))
            self.event["hypothesis"].update(authorship=digest, overlap_anchor="relu_default")

    def verify(self, **changes):
        args = dict(parent=self.event["parent"], chain=self.event["sha256"], source=self.author["source"],
                    anchor="relu_default", digest=self.event["hypothesis"]["authorship"])
        return research.verify(self.tools, **{**args, **changes})

    def test_direct_submit_and_refinement_without_review(self):
        self.submit()
        doc = self.verify()
        self.assertEqual((doc["role"], len(doc["files"]), doc["citations"]), ("optimizer", 1, []))
        self.assertEqual(refinement._submission(self.tools, self.event, SOURCE), ("rewrite", "relu_default"))
        for changes in (dict(parent=""), dict(source=SOURCE + " "), dict(anchor="other"), dict(direction="other")):
            with self.assertRaises(ValueError):
                self.verify(**changes)
        path = self.sessions / "optimizer/0001.json"
        record = load(path)
        record["result"]["scope"]["purpose"] = "probe"
        save(path, record)
        with self.assertRaisesRegex(ValueError, "role record"):
            self.verify()

    def test_staged_proposal_and_wrong_role(self):
        self.view.update(task="propose", plan=dict(developer="optimizer", query="relu_default"))
        self.author.pop("scope")
        self.submit()
        self.assertEqual(self.verify()["scope"], self.view["plan"])
        self.view["plan"]["developer"] = "lead"
        self.submit()
        with self.assertRaises(ValueError):
            self.verify()

    def test_runtime_requires_matching_kind(self):
        self.author.update(kind="runtime", source=RUNTIME)
        self.submit()
        self.assertEqual(self.verify()["kind"], "runtime")
        for kind, source in (("rewrite", RUNTIME), ("runtime", SOURCE),
                             ("runtime", RUNTIME.replace("relu_default", "other"))):
            self.author.update(kind=kind, source=source)
            self.submit()
            with self.assertRaises(ValueError):
                self.verify()

    def test_non_autonomous_refinement_checks_exact_layer(self):
        self.tools.spec["autonomous"] = self.view["autonomous"] = False
        self.submit()
        self.assertEqual(refinement._submission(self.tools, self.event, SOURCE), ("rewrite", "relu_default"))
        with self.assertRaises(ValueError):
            refinement._submission(self.tools, self.event, SOURCE + " ")

    def test_upstream_still_requires_read_and_all_citations_must_match(self):
        self.author["source"] = UPSTREAM
        with self.assertRaises(ValueError):
            self.submit()
        self.view["research_history"] = self.history
        self.author["observation"] = "relu.py:1 and absent.py:5"
        with self.assertRaises(ValueError):
            self.submit()
        self.author["observation"] = "relu.py:1"
        self.submit()
        self.assertEqual(self.verify()["origin"]["name"], "ReluPass")
        self.history[0]["pages"][0]["items"].pop()
        with self.assertRaises(ValueError):
            self.submit()

    def test_old_archive_still_requires_independent_approval_and_source(self):
        with self.assertRaises(ValueError):
            self.submit(role="lead")
        self.view["research_history"] = self.history
        self.author["observation"] = "relu.py:1"
        self.submit(role="lead")
        self.assertEqual(len(self.verify()["files"]), 2)
        for changes in (dict(verdict="reject"), dict(reviewer_session="author")):
            self.submit(role="lead", **changes)
            with self.assertRaises(ValueError):
                self.verify()

    def test_staged_optimizer_can_finish_research_without_reading_source(self):
        self.loop.directory = ["hyper_parallel/compile/passes/relu.py"]

        def ask(role, **view):
            self.assertEqual(role, "optimizer")
            self.assertTrue(view["can_finish"])
            self.assertEqual(view["research_catalog"], self.loop.directory)
            return dict(action="ready", requests="[]")

        self.loop.ask = ask
        self.assertEqual(research.investigate(self.loop, "optimizer", self.view, {}), [])
