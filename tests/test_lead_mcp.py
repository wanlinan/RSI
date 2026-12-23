"""Exercise the Codex evidence subprocess without a model, an SSH server or NPUs."""
import json
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.agents import codex_backend, lead_mcp
from graph_rsi.agents.team import Team
from graph_rsi.experiment.records import load, save

if __package__:
    from . import test_autonomous_research as source, test_npu_continuous as fixture
else:
    import test_autonomous_research as source, test_npu_continuous as fixture


def settings(cmd):
    prefix = "mcp_servers." + lead_mcp.SERVER + "."
    return {k[len(prefix):]: json.loads(value) for k, value in
            (s.split("=", 1) for s in cmd if s.startswith(prefix))}


class LeadMCPTest(TestCase):
    def setUp(self):
        case = fixture.DeviceFixture()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.prepare()
        case.call("baseline")
        self.status = case.call("profile")
        case.call("inspect_communication")
        self.out = case.tools.out
        self.folder = self.out / ("api-" + "1" * 32)
        self.folder.mkdir()
        self.enterContext(patch.object(codex_backend.shutil, "which", return_value="codex"))
        self.team = Team(SimpleNamespace(out=self.folder, npu="mock", write_pass=True,
                                         backend="codex", model=None))
        self.team.start()
        self.view = dict(mode="npu", task="diagnose", profile_id=self.status["analysis_id"], autonomous=False)

    def test_stdio_and_isolated_review(self):
        # Only replace the inference call. Start the real evidence server from the exact CLI config.
        run = subprocess.run

        def model(cmd, **kwargs):
            events = [dict(type="turn.completed")]
            options = settings(cmd)
            if options:
                self.assertNotIn("hp_source", options["enabled_tools"])
                calls = [
                    ("initialize", dict(protocolVersion="2025-06-18")),
                    ("tools/list", {}),
                    ("tools/call", dict(name="trial", arguments={})),
                    ("tools/call", dict(name="prof_view", arguments=dict(view="communication"))),
                    ("tools/call", dict(name="prof_query", arguments=dict(script='{"path":"communication.by_op"}')))]
                stdin = "".join(json.dumps(dict(id=i, method=m, params=p)) + "\n" for i, (m, p) in enumerate(calls))
                env = {k[4:]: v for k, v in options.items() if k.startswith("env.")}
                env["PATH"] = os.environ["PATH"]
                proc = run([options["command"], *options["args"]], cwd=options["cwd"], env=env,
                           input=stdin.encode(), capture_output=True, timeout=20)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                replies = [json.loads(line)["result"] for line in proc.stdout.splitlines()]
                self.assertEqual([t["name"] for t in replies[1]["tools"]], options["enabled_tools"])
                self.assertTrue(replies[2]["isError"])
                for reply in replies[3:]:
                    self.assertFalse(reply["isError"])
                    self.assertIn("allgather", reply["content"][0]["text"])
                for name in ("prof_view", "prof_query"):
                    events.insert(0, dict(type="item.completed", item=dict(
                        type="mcp_tool_call", server=lead_mcp.SERVER, tool=name)))
                answer = fixture.NOTES
            else:
                prompt = kwargs["input"].decode()
                self.assertIn('"own_history": []', prompt)
                self.assertIn("prof_queries", prompt)
                self.assertNotIn(fixture.NOTES["risks"], prompt)
                answer = dict(verdict="reject", reason="证据不足")
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(answer))
            return SimpleNamespace(returncode=0, stdout=b"\n".join(json.dumps(e).encode() for e in events))

        with patch.object(subprocess, "run", side_effect=model):
            self.team.ask("lead", 1, self.view)
            self.team.ask("reviewer", 2, dict(mode="npu", profile_id=self.view["profile_id"]))
        lead = load(self.folder / "sessions/lead/0001.json")
        review = load(self.folder / "sessions/reviewer/0002.json")
        self.assertNotEqual(lead["session_id"], review["session_id"])
        self.assertEqual(len(lead["queries"]), 2)
        self.assertEqual(review["view"]["prof_queries"][1]["result"]["rows"][0]["exposed_us"], 15)

    def test_bound_source_read_and_stale_context(self):
        cmd = []
        lead_mcp.configure(cmd, self.folder, self.out, dict(task="propose", autonomous=True))
        path = Path(settings(cmd)["args"][-1])
        svc = lead_mcp.Evidence(path)
        svc.tools.device = dict(svc.tools.device, identity=dict(hp=source.REV))
        svc.tools._rpc = source.remote
        args = dict(requests=json.dumps([source.READ]))
        with patch.object(lead_mcp.window_index, "fetch", return_value=source.INDEX):
            result = svc.call("hp_source", args)
        self.assertEqual(result["pages"][0]["items"][1]["line"], 11)
        self.assertEqual(load(svc.log)[0]["result"], result)
        svc.context = "stale"
        with self.assertRaisesRegex(ValueError, "Expired"):
            svc.call("prof_view", dict(view="communication"))

    def test_no_ambient_tools_or_source_outside_proposal(self):
        with self.assertRaisesRegex(ValueError, "Profile changed"):
            lead_mcp.configure([], self.folder, self.out, dict(self.view, profile_id="previous"))
        cmd = []
        lead_mcp.configure(cmd, self.folder, self.out, self.view)
        svc = lead_mcp.Evidence(Path(settings(cmd)["args"][-1]))
        for name in ("trial", "hp_source", "prof_candidate", "wait", "submit_reviewer"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                svc.call(name, {})
        svc.rows = [{}] * lead_mcp.LIMIT
        with self.assertRaises(ValueError):
            svc.call("prof_compare", {})

    def test_disallow_unbound_tool_events_for_both_roles(self):
        def model(cmd, **kwargs):
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text("{}")
            event = dict(type="item.started", item=dict(type="mcp_tool_call", server=lead_mcp.SERVER,
                                                         tool="trial" if settings(cmd) else "prof_view"))
            return SimpleNamespace(returncode=0, stdout=json.dumps(event).encode())

        with patch.object(subprocess, "run", side_effect=model):
            for role in ("lead", "reviewer"):
                with self.subTest(role=role), self.assertRaisesRegex(RuntimeError, "外部工具"):
                    self.team.ask(role, 1, self.view)

    def test_accuracy_is_a_lead_task_and_does_not_replace_proposal(self):
        folder = self.folder / "sessions/lead"
        save(folder / "0001.json", {"proposal": True})
        with patch.object(self.team.sessions["lead"]["backend"], "decide",
                          return_value=dict(action="inspect_mismatch", payload="{}")):
            self.team.ask("lead", 1, dict(mode="accuracy"))
        self.assertEqual(load(folder / "0001.json"), {"proposal": True})
        self.assertEqual(load(folder / "accuracy-0001.json")["session_id"], self.team.sessions["lead"]["log"]["session_id"])
        self.assertEqual(set(self.team.sessions), {"lead", "reviewer"})

    def test_lead_locator_is_saved_only_after_a_verified_repair(self):
        from graph_rsi.agents.accuracy import Accuracy
        from graph_rsi.agents.accuracy.locate import assess, project

        accuracy = Accuracy(SimpleNamespace(out=self.folder, accuracy_skills=None, accuracy_steps=5))
        error = dict(rank=0, step=5, field="grad_norm", absolute_error=.2, tolerance=.1)
        first = dict(error, rank=7, step=1, absolute_error=.11)
        failed = dict(id="failed", sha256="a" * 64, parent="", failure="numerical_mismatch", mismatch=error)
        locator = 'def score(row, events):\n    return max(row["structural"], row["delta"] - row["tolerance"])'
        with self.assertRaisesRegex(ValueError, "counterexample"):
            assess("def score(row, events):\n    return 1", project(error, [first]))
        decisions = [
            dict(action="inspect_mismatch", payload="{}"),
            dict(action="query_trace", payload="{}"),
            dict(action="run_locator", payload=locator),
            dict(action="save_accuracy_skill", payload="{}"),
            dict(action="finish", payload='{"next_test":"preserve_accumulation"}'),
        ]
        with patch.object(self.team.sessions["lead"]["backend"], "decide", side_effect=decisions):
            report = accuracy.device(self.team, failed, "mm_1", dict(accuracy_trace=[first]), {})
        self.assertEqual(report["status"], "located")
        self.assertEqual(report["validation"]["first"]["row"]["rank"], 7)
        self.assertEqual(report["validation"]["priority"]["row"]["rank"], 0)
        self.assertEqual(self.team.sessions["lead"]["log"]["turns"], 5)
        self.assertEqual(self.team.sessions["reviewer"]["log"]["turns"], 0)
        self.assertEqual(accuracy.library.recall("grad_norm"), {})

        fixed = dict(id="fixed", stage="verify", decision="accepted", sha256="b" * 64, parent="")
        verification = dict(status="accepted", pass_sha256=fixed["sha256"], parent_sha256="",
                            max_error=dict(loss=0.0, grad_norm=0.0, sample=0.0))
        feedback = accuracy.device(self.team, fixed, "mm_1", {}, verification)
        recalled = accuracy.library.recall("grad_norm")
        self.assertEqual(recalled[feedback["skill"]]["source"], locator)
        self.assertEqual(accuracy.library.recall("loss"), {})

    def test_source_queries_survive_in_the_actual_proposal_receipt(self):
        def model(cmd, **kwargs):
            options = settings(cmd)
            self.assertIn("hp_source", options["enabled_tools"])
            path = Path(options["args"][-1]).with_name("queries.json")
            save(path, [dict(tool="hp_source", result=dict(requests=[source.READ], pages=[source.page(source.READ)]))])
            answer = dict(action="propose", kind="schedule", **fixture.DRAFT)
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text(json.dumps(answer))
            return SimpleNamespace(returncode=0, stdout=b'{"type":"turn.completed"}')

        with patch.object(subprocess, "run", side_effect=model):
            self.team.ask("lead", 3, dict(self.view, task="propose", autonomous=True, kinds=["schedule"],
                                          research_catalog=[source.FILE]))
        view = load(self.folder / "sessions/lead/0003.json")["view"]
        self.assertEqual(self.team.source_reads, view["research_history"])
        self.assertEqual(view["research_history"][0]["pages"][0]["path"], source.FILE)
