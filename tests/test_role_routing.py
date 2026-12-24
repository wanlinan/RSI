"""Offline checks of the three roles, MCP boundaries and Codex session ownership."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch
from uuid import uuid4

from graph_rsi.agents import client, codex_backend, server, team
from graph_rsi.experiment.records import load


class RoleRoutingTests(unittest.TestCase):
    def test_permissions_and_advisory_outputs(self):
        self.assertCountEqual(server.ROLES, ("optimizer", "reviewer", "lead"))
        for role, task, key in [("lead", "steer", "guidance"), ("reviewer", "review", "comments")]:
            view = dict(mode="npu", task=task)
            fields = server.catalog(role, view)[1]["inputSchema"]["properties"]
            self.assertEqual(list(fields), [key])
            for other in set(server.ROLES) - {role}:
                with self.assertRaises(ValueError):
                    server.catalog(other, view)
            for forbidden in (dict(mode="npu", task="diagnose"), dict(mode="accuracy")):
                with self.assertRaises(ValueError):
                    server.catalog(role, forbidden)
            with client.channel(role, view) as rpc:
                read, submit = rpc("tools/list")["tools"]
                self.assertFalse(rpc("tools/call", name=read["name"], arguments={})["isError"])
                self.assertTrue(rpc("tools/call", name=submit["name"], arguments={"verdict": "reject"})["isError"])
                self.assertTrue(rpc("tools/call", name=submit["name"], arguments={key: "x" * 4097})["isError"])
                self.assertFalse(rpc("tools/call", name=submit["name"], arguments={key: "line 1\nline 2"})["isError"])

    def test_lead_assessment_is_only_advice(self):
        view = dict(mode="npu", task="steer", review=dict(comments="risk"))
        with client.channel("lead", view) as rpc:
            read, submit = rpc("tools/list")["tools"]
            self.assertFalse(rpc("tools/call", name=read["name"], arguments={})["isError"])
            advice = dict(guidance="continue", review_assessment="not applicable\ncheck shape")
            self.assertTrue(rpc("tools/call", name=submit["name"], arguments=dict(advice, veto=True))["isError"])
            self.assertFalse(rpc("tools/call", name=submit["name"], arguments=advice)["isError"])

    def test_optimizer_contracts(self):
        view = dict(mode="npu", task="plan")
        answer = dict(developer="optimizer", reason="test", query="relu")
        self.assertEqual(server.check_optimizer(view, answer), answer)
        with self.assertRaises(ValueError):
            server.check_optimizer(view, dict(answer, developer="lead"))
        self.assertEqual(server.catalog("optimizer", dict(mode="accuracy"))[0]["name"], "read_optimizer")
        proposal = dict(action="propose", kind="runtime", source="targets = ('relu',)\ndef kernel(x): return x",
                        report="段落\n" * 3000, direction="runtime_test")
        view = dict(mode="npu", task="propose", kinds=["schedule", "rewrite", "runtime"])
        self.assertEqual(server.check_optimizer(view, proposal), proposal)
        with self.assertRaises(ValueError):
            server.check_optimizer(dict(view, kinds=["schedule"]), proposal)

    @patch("shutil.which", return_value="codex")
    def test_models(self, _):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "offline"}, clear=True):
            for backend in (codex_backend.Codex, client.Responses):
                for role in server.ROLES:
                    self.assertEqual(backend(role, None).model, "gpt-6.2-sol")
                    self.assertEqual(backend(role, "custom").model, "custom")
                    with patch.dict(os.environ, {f"GRAPH_RSI_{role.upper()}_MODEL": "specific"}):
                        self.assertEqual(backend(role, "custom").model, "specific")
            with patch.dict(os.environ, {"OPENAI_MODEL": "global"}):
                self.assertEqual(client.Responses("lead", None).model, "global")
                self.assertEqual(client.Responses("lead", "custom").model, "custom")

    @patch("shutil.which", return_value="codex")
    def test_only_optimizer_gets_live_session_and_prof_queries(self, _):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            group = team.Team(SimpleNamespace(out=out, backend="codex", model="offline"))
            group.start()
            self.assertEqual(len({s["log"]["session_id"] for s in group.sessions.values()}), 3)
            group.live = Mock()
            group.live.exchange.return_value = dict(result={"findings": "slow"},
                                                    queries=[dict(tool="prof_files", result="sensitive")])
            group.ask("optimizer", 1, dict(mode="npu", task="diagnose", profile_id="parent"))
            roles = [("reviewer", "review", "comments"), ("lead", "steer", "guidance"),
                     ("reviewer", "review", "comments")]
            for i, (role, task, key) in enumerate(roles, 2):
                backend = group.sessions[role]["backend"]
                self.assertIsNone(backend.campaign)
                with patch.object(backend, "decide", return_value={key: "ok"}) as decide:
                    group.ask(role, i, dict(mode="npu", task=task, profile_id="parent", source="code",
                                            code_context={"caller": "source only"},
                                            guidance="private", prof_queries=["trace"], history=["prior"],
                                            proposal={"source": "code", "direction": "compute"}))
                    self.assertEqual(decide.call_args.args[1], [])
                    expected = dict(mode="npu", task=task)
                    if role == "reviewer":
                        expected["source"] = "code"
                        expected["code_context"] = {"caller": "source only"}
                    else:
                        expected["proposal"] = {"direction": "compute"}
                    self.assertEqual(json.loads(decide.call_args.args[2]), expected)
                    self.assertEqual(load(group.directory / role / f"{i:04}.json")["view"], expected)
            group.ask("optimizer", 5, dict(mode="npu", task="diagnose", profile_id="parent"))
            self.assertEqual(group.live.exchange.call_count, 2)
            self.assertIn("prof_queries", group.live.exchange.call_args.args[0])

    @patch.dict(os.environ, {"OPENAI_API_KEY": "offline"})
    @patch.object(client, "post")
    def test_responses_api_exposes_only_role_data(self, post):
        def respond(key, body):
            name = body["tool_choice"]["name"]
            self.assertFalse(body["store"])
            self.assertNotIn("previous_response_id", body)
            self.assertNotIn("optimizer_only", json.dumps(body))
            self.assertEqual(json.loads(body["input"][0]["content"])["own_history"], [])
            answer = {"comments": "ok"} if name == "submit_reviewer" else {}
            return dict(status="completed", output=[dict(type="function_call", name=name, call_id=name,
                                                         arguments=json.dumps(answer))])

        post.side_effect = respond
        with TemporaryDirectory() as tmp:
            group = team.Team(SimpleNamespace(out=Path(tmp), backend="openai", model="offline"))
            group.start()
            for i in range(2):
                answer = group.ask("reviewer", i, dict(mode="npu", task="review", source="kernel",
                                                        profile="optimizer_only", guidance="optimizer_only"))
                self.assertEqual(answer["comments"], "ok")
            self.assertEqual(post.call_count, 4)

    @patch("shutil.which", return_value="codex")
    def test_resume_uses_optimizer_thread_and_selected_model(self, _):
        for help_text in (b"legacy CLI", b"--no-subagents"):
            with self.subTest(help_text=help_text):
                self._check_resume(help_text)

    def _check_resume(self, help_text):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "api-new"
            out.mkdir()
            group = team.Team(SimpleNamespace(out=out, backend="codex", model="offline"))
            group.start()
            for role in ("optimizer", "lead"):
                folder = root / "api-old" / "sessions" / role
                folder.mkdir(parents=True)
                event = dict(type="thread.started", thread_id=str(uuid4()))
                (folder / "events.jsonl").write_text(json.dumps(event), encoding="utf8")
                if role == "optimizer":
                    thread_id = event["thread_id"]
            lab = SimpleNamespace(out=root, folder=out / "sessions" / "optimizer", team=group)
            with (patch.object(codex_backend.subprocess, "Popen") as popen,
                  patch.object(codex_backend.subprocess, "run", return_value=Mock(stdout=help_text))):
                lab.process = codex_backend.start(lab, "http://127.0.0.1", "offline")
                cmd = popen.call_args.args[0]
                self.assertIn("multi_agent", cmd)
                self.assertNotIn("--no-subagents", cmd)
                self.assertEqual(cmd[cmd.index("--model") + 1], group.sessions["optimizer"]["backend"].model)
                self.assertEqual(cmd[cmd.index("resume") + 1], thread_id)
                self.assertIn(b"submit_candidate", lab.process.stdin.write.call_args.args[0])
                lab.process.returncode = 0
                codex_backend.stop(lab)
            self.assertEqual(load(lab.folder / "session.json")["exit_code"], 0)
            self.assertNotIn("exit_code", load(out / "sessions" / "lead" / "session.json"))
