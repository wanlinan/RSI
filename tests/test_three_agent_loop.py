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
        self.run = Path(temp.name).resolve()
        self.out = out = self.run / ".controller"
        out.mkdir()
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
                              source=KERNEL, report="hot\n\nreplace")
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
        if not getattr(self, "lead_offline", False):
            self.assertEqual(view["guidance"], "focus on step time")
        self.assertEqual(view["task"], "submit_pass")
        self.assertIn("runtime", persistent._contract(view)["fields"]["kind"]["enum"])
        result = persistent._proposal(view, self.candidate)
        if view.get("review_assessment"):
            self.assertEqual(view["review_assessment"], "other shapes only")
            result["review_response"] = "defer, current shape is safe"
        return dict(result=result, queries=[])

    def turn(self, backend, role, skill, history, view, log):
        self.actions.append(role)
        if role == "lead":
            if getattr(self, "lead_offline", False):
                raise RuntimeError("MCP 拒绝了 lead")
            self.assertIn("objective", view)
            self.assertNotIn("source", view.get("proposal", {}))
            result = dict(guidance="focus on step time")
            if view.get("review"):
                self.assertEqual(view["review"]["comments"], "check edge cases")
                result["review_assessment"] = "other shapes only"
            return dict(result=result)
        self.assertEqual(role, "reviewer")
        self.assertEqual(set(view), {"task", "mode", "source", "kind", "layer_sha256", "chain_sha256", "report"})
        self.assertEqual(view["report"], self.candidate["report"])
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

    def test_long_report_reaches_archive_review_and_next_lead_exactly_once(self):
        report = "第一段\n\n" + "核对关键路径与通信等待。\n" * 1200 + "最后一段"
        self.candidate["report"] = report
        self.propose()
        event = load(self.tools.path)["events"][-1]
        self.assertEqual(event["hypothesis"]["report"], report)
        self.assertFalse({"observation", "mechanism", "falsifier"} & event["hypothesis"].keys())
        row, = load(self.run / "rounds.json")["rounds"]
        self.assertEqual(row["hypothesis"], dict(report=report))
        rendered = (self.run / "rounds/001/agents/optimizer.md").read_text(encoding="utf8")
        self.assertEqual(rendered.count(report), 1)
        state = load(self.tools.path)
        save(self.out / "t00.json", state["events"][0])
        self.tools._check_archive(state)
        state["events"][-1]["hypothesis"]["report"] = "unexpected"
        save(self.out / (event["id"] + ".json"), state["events"][-1])
        with self.assertRaisesRegex(ValueError, "report"):
            self.tools._check_archive(state)
        save(self.out / (event["id"] + ".json"), event)
        self.status["history"] = [event]
        with patch("graph_rsi.agents.team.turn", self.turn):
            self.loop.steer(self.status)
        folder = self.team.directory / "lead"
        latest = load(sorted(folder.glob("0*.json"))[-1])
        self.assertEqual(latest["view"]["proposal"], dict(direction="replace_relu", report=report))
        self.assertEqual(str(latest["view"]).count("最后一段"), 1)

    def test_followup_belongs_to_reviewed_round_and_does_not_gate_validation(self):
        self.propose()
        trial = load(self.tools.path)["events"][-1]
        self.status["history"] = [trial]
        self.lab.workspace = self.out  # direct path reuses steering on a packaging rejection
        self.propose()  # duplicate submission, not a second measured trial
        self.assertEqual(self.actions.count("start"), 1)
        self.candidate["source"] = KERNEL.replace("clamp_min.default(x, 0)", "relu.default(x)")
        self.propose()
        self.assertEqual(self.actions.count("lead"), 2)
        self.assertEqual(self.actions.count("start"), 2)
        before = load(self.out / "rounds.json")
        first, second = before["rounds"]
        self.assertEqual(first["lead_assessment"]["text"], "other shapes only")
        self.assertEqual(first["review_status"], "responded")
        refused, sent = first["optimizer_handling"]
        self.assertIsNone(refused["submitted_trial"])
        self.assertEqual(sent["submitted_trial"], second["id"])
        self.assertEqual(sent["text"], "defer, current shape is safe")
        self.assertIsNone(second["lead_assessment"])
        self.assertEqual(second["optimizer_handling"], [])
        self.assertEqual(second["review_status"], "awaiting_optimizer")
        public, later = load(self.run / "rounds.json")["rounds"]
        notes = self.run / "rounds/001/agents"
        self.assertIn("focus on step time", (notes / "lead.md").read_text(encoding="utf8"))
        self.assertIn("other shapes only", (notes / "lead.md").read_text(encoding="utf8"))
        self.assertIn("check edge cases", (notes / "reviewer.md").read_text(encoding="utf8"))
        self.assertIn(later["id"], (notes / "optimizer.md").read_text(encoding="utf8"))
        self.assertTrue((self.run / public["lead_assessment"]["record"]).is_file())
        self.assertEqual(public["optimizer_handling"][1]["submitted_trial"], later["id"])
        self.assertIsNone(later["lead_assessment"])
        self.tools.index_rounds()
        self.assertEqual(load(self.out / "rounds.json"), before)

    def test_assessment_unavailable_and_handling_absent_do_not_block_training(self):
        self.propose()
        self.status["history"] = [load(self.tools.path)["events"][-1]]
        self.lead_offline = True
        self.candidate["source"] = KERNEL.replace("clamp_min.default(x, 0)", "relu.default(x)")
        self.propose()
        self.assertEqual(self.actions.count("lead"), 2)
        self.assertEqual(self.actions.count("start"), 2)
        first, second = load(self.out / "rounds.json")["rounds"]
        self.assertIsNone(first["lead_assessment"])
        self.assertEqual(first["review_status"], "not_reported")
        self.assertEqual(first["optimizer_handling"][0]["submitted_trial"], second["id"])
        self.assertIsNone(first["optimizer_handling"][0]["text"])

    def test_finish_assesses_last_review_without_new_optimizer_or_trial(self):
        self.propose()
        trial = load(self.tools.path)["events"][-1]
        self.status.update(next_action="finish", history=[trial], seconds_left=149,
                           stop_reason="insufficient_trial_time", lesson_ids_due=[])
        self.loop.review = None  # also exercise recovery after restart
        def close(action, args):
            if action == "inspect":
                return self.status
            self.assertEqual(action, "finish")
            state = load(self.tools.path)
            save(self.tools.path, dict(state, closed=True))
            self.tools.index_rounds()
            return {"closed": True}
        self.loop.call = close
        with patch("graph_rsi.agents.team.turn", self.turn):
            self.assertTrue(self.loop.run()["closed"])
        self.assertEqual(self.actions, ["lead", "optimizer", "start", "poll", "reviewer", "lead"])
        row, = load(self.out / "rounds.json")["rounds"]
        self.assertEqual(row["lead_assessment"]["text"], "other shapes only")
        self.assertEqual(row["review_status"], "no_further_turn")
        self.assertEqual(row["optimizer_handling"], [])
        self.assertEqual(row["decision"], "discard")

    def test_deadline_skips_final_role(self):
        self.propose()
        self.status.update(next_action="finish", seconds_left=0, stop_reason="deadline", lesson_ids_due=[])
        self.loop.call = lambda action, args: self.status if action == "inspect" else {"closed": True}
        with patch.object(self.team, "ask", side_effect=AssertionError("expired")):
            self.assertTrue(self.loop.run()["closed"])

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
