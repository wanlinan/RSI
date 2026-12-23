"""Exercise proposal, controller, authorship and device ledger without network access."""
import time
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from graph_rsi.agents import persistent
from graph_rsi.agents.team import Team
from graph_rsi.controller import Controller
from graph_rsi.experiment.judge import DEFAULT
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.session import DeviceTools


KERNEL = """import torch
targets = ('relu_default',)
def kernel(x):
    return torch.ops.aten.clamp_min.default(x, 0)
"""


class ThreeAgentLoop(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = out = Path(temp.name)
        folder = out / ("api-" + "1" * 32)
        folder.mkdir()
        with patch("graph_rsi.agents.codex_backend.shutil.which", return_value="codex"):
            self.team = Team(Namespace(out=folder, backend="codex", model=None))
        self.team.start()
        spec = dict(memory=str(out / "memory"), autonomous=True, candidate_analysis=True,
                    continuous=dict(inherited="", min_gain=0.003), deadline=time.time() + 4000,
                    device=dict(scope="scope", identity=dict(hp="hp", resources=["config"])))
        baseline = dict(stage="baseline", decision="ok", sha256="", id="t00", metrics=dict(step_ms=100))
        save(out / "mission.json", spec)
        save(out / "campaign.json", dict(events=[baseline], closed=False, pending=None))
        self.tools = DeviceTools(out, persistent_lead=True)
        self.loop = Controller(self.team, self.tools, dict(rejections=[]), DEFAULT)
        self.loop.experience = lambda status: dict(lessons=[])
        self.lab = self.team.live = persistent.Research(self.loop)
        self.index = dict(sites=[], rows=[dict(position=0, name="relu_default", inputs=[],
                                               op="call_function", target="aten.relu.default")])
        self.lab._index = lambda status: self.index
        self.status = dict(history=[], context_id="ctx", next_action="trial", analysis_parent="",
                           best_sha256="", best_id=None, analysis_id="prof", diagnosis={}, target_speedup=1.02,
                           min_gain=0.003, attempts_left=4, measured=0, candidate_analysis=True, autonomous=True,
                           candidate_analyses=[], window_sha256="windows")
        self.loop.current_objective = self.loop.objective(self.status)
        self.actions = []
        self.tools._status = lambda state: self.status
        self.tools._rpc = self.device
        self.lab.exchange = self.optimizer
        self.candidate = dict(anchor="relu_default", kind="runtime", direction="replace_relu",
                              source=KERNEL, observation="hot", mechanism="replace", falsifier="slower")
        self.review_error = False

    def device(self, action, **kw):
        self.actions.append(action)
        if action == "start":
            self.assertTrue(load(self.tools.path)["pending"])
        elif action == "poll":
            record = load(self.out / "rounds.json")["rounds"][-1]
            self.assertEqual(record["decision"], "pending")
            return dict(result=dict(decision="discard", metrics=dict(step_ms=102, gain=-0.02, reason="slow")))
        else:
            self.fail(action)

    def optimizer(self, view):
        self.actions.append("optimizer")
        self.assertEqual(view["guidance"], "focus on step time")
        self.assertEqual(view["task"], "submit_pass")
        self.assertIn("runtime", persistent._contract(view)["fields"]["kind"]["enum"])
        return dict(result=persistent._proposal(view, self.candidate), queries=[])

    def turn(self, backend, role, skill, history, view, log):
        self.actions.append(role)
        if role == "lead":
            self.assertIn("objective", view)
            self.assertNotIn("source", view.get("proposal", {}))
            return dict(result=dict(guidance="focus on step time"))
        self.assertEqual(role, "reviewer")
        self.assertEqual(set(view), {"task", "mode", "source", "kind", "layer_sha256", "chain_sha256"})
        self.assertEqual(history, [])
        if self.review_error:
            raise RuntimeError("offline")
        return dict(result=dict(comments="check edge cases"))

    def propose(self):
        with patch("graph_rsi.agents.team.turn", self.turn), \
                patch("graph_rsi.tools.graph.window_index.fetch", return_value=self.index), \
                patch("graph_rsi.experiment.profiling.verify_decisions"):
            self.assertIsNone(self.loop.propose(self.status))

    def test_training_subprocess_drops_relative_pythonpath(self):
        import os
        from graph_rsi.backends.npu import transport

        with patch.dict(os.environ, PYTHONPATH=os.pathsep.join([str(self.out), "tests", ""])), \
                patch.object(transport, "_check_local"), patch.object(transport.subprocess, "run") as run:
            run.return_value.returncode = 0
            transport._run_local(self.out, "8,9,10,11,12,13,14,15", b"{}", 15)
            self.assertEqual(run.call_args.kwargs["env"]["PYTHONPATH"], str(self.out))

    def test_direct_validation_feedback_and_revision(self):
        self.propose()
        self.assertEqual(self.actions, ["lead", "optimizer", "start", "poll", "reviewer"])
        state = load(self.tools.path)
        event = state["events"][-1]
        row, = load(self.out / "rounds.json")["rounds"]
        self.assertEqual(row["review"]["comments"], "check edge cases")
        self.assertEqual(row["saved_ms"], -2)
        self.assertEqual(row["decision"], "discard")
        self.status["history"] = [dict(event, rolled_back=True)]
        feedback = self.loop.revision_context(self.status)
        self.assertEqual(feedback["failed_layer"], KERNEL)
        self.assertEqual(feedback["feedback"]["receipt"]["decision"], "discard")
        self.candidate["source"] = KERNEL.replace("clamp_min.default(x, 0)", "relu.default(x)")
        self.propose()
        self.assertEqual(self.actions.count("start"), 2)
        self.assertEqual(self.actions.count("lead"), 2)
        self.assertEqual(len(load(self.out / "rounds.json")["rounds"]), 2)

    def test_review_failure_cannot_veto_or_resubmit(self):
        self.review_error = True
        self.propose()
        self.assertEqual(self.actions.count("start"), 1)
        row, = load(self.out / "rounds.json")["rounds"]
        self.assertEqual(row["review"]["unavailable"], "RuntimeError")
        self.assertEqual(row["decision"], "discard")
        self.assertFalse(self.loop.refusals)

    def test_automatic_checks_return_to_optimizer_without_device(self):
        self.candidate["source"] = KERNEL.replace("relu_default", "other")
        self.propose()
        self.assertEqual(self.actions, ["lead", "optimizer"])
        context = self.loop.revision_context(self.status)
        self.assertIn("runtime", context["feedback"]["validation"]["reason"])
        self.assertEqual(context["failed_layer"], self.candidate["source"])
