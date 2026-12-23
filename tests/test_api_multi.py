"""Multi-role retention, transport and deadline boundaries. No network or device."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment.records import load
from graph_rsi.main import cli
from graph_rsi.agents import client, codex_backend, team as runner
from graph_rsi.agents.server import ROLES


class Boundaries(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("network")))
        self.http = self.enterContext(patch("http.client.HTTPSConnection"))

    def test_proxy_tunnels_to_fixed_host_and_does_not_forward_api_header(self):
        conn = self.http.return_value
        conn.getresponse.return_value.status = 429
        conn.getresponse.return_value.read.return_value = b'{"error":{"code":"insufficient_quota","message":"private"}}'
        with patch.object(client, "getproxies", return_value={"https": "http://proxy.example:8080"}), \
                patch.object(client, "proxy_bypass", return_value=False):
            with self.assertRaisesRegex(RuntimeError, "^Responses API 返回 HTTP 429 insufficient_quota$"):
                client.post("fake-key", dict(input="private"))
            self.http.assert_called_once_with("proxy.example", 8080, timeout=180)
            conn.set_tunnel.assert_called_once_with("api.openai.com", 443, headers={})
            self.assertEqual(conn.request.call_args.kwargs["headers"]["Authorization"], "Bearer fake-key")
            conn.close.assert_called_once()
        with patch.object(client, "proxy_bypass", return_value=True):
            client._connection()
            self.http.assert_called_with("api.openai.com", timeout=180)

    def test_model_keys_do_not_reach_ssh(self):
        spec = dict(recipe="/example", host="example", container="test", devices="0,1,2,3,4,5,6,7", run="e"*32)
        env = dict(OPENAI_API_KEY="secret", GRAPH_RSI_LEAD_API_KEY="secret", PATH="test")
        with patch("os.environ", env), patch("subprocess.run") as launch:
            launch.return_value.returncode = 0
            npu_transport._ssh("true", b"{}", spec=spec)
            self.assertEqual(launch.call_args.kwargs["env"], dict(PATH="test"))

    def test_trust_and_model_configuration_are_required_before_deployment(self):
        args = ["api-multi", "--backend", "openai", "--npu", "example", "--container", "train",
                "--devices", "0,1,2,3,4,5,6,7", "--recipe", "/example", "--out", str(self.root / "new")]
        with patch.dict(os.environ, clear=True), patch.object(npu_transport, "deploy") as deploy:
            for option in ("--write-pass", "--trust-python"):
                with self.subTest(option=option), self.assertRaisesRegex(ValueError, "--trust-python"):
                    cli([*args, option])
            with self.assertRaisesRegex(ValueError, "API Key"):
                cli([*args, "--write-pass", "--trust-python"])
            deploy.assert_not_called()
        self.assertFalse((self.root / "new").exists())

    def test_budget_checked_before_and_after_model_turn(self):
        with patch.object(runner, "Responses", return_value=SimpleNamespace(model="fixture")):
            team = runner.Team(SimpleNamespace(out=self.root, backend="openai", model=None, budget_s=60))
        team.start()
        with patch.object(runner, "turn") as turn:
            team.deadline = 0
            with self.assertRaises(client.BudgetExpired):
                team.ask("reviewer", 1, {})
            turn.assert_not_called()
            team.deadline = float("inf")
            with patch.object(runner, "seconds_left", side_effect=[1, client.BudgetExpired()]), \
                    self.assertRaises(client.BudgetExpired):
                team.ask("reviewer", 2, {})
            turn.assert_called_once()
        self.assertEqual(team.sessions["reviewer"]["history"], [])
        self.assertEqual(load(self.root / "sessions/reviewer/session.json")["turns"], 0)

    def test_codex_turn_isolated_and_local_tools_blocked(self):
        events = [dict(type="turn.completed", usage=dict(input_tokens=10, output_tokens=3))]

        def run(argv, **kw):
            self.assertIn("--ephemeral", argv)
            self.assertNotIn("OPENAI_API_KEY", kw["env"])
            self.assertNotIn("GRAPH_RSI_REVIEWER_API_KEY", kw["env"])
            self.assertIn(b"own_history", kw["input"])
            Path(argv[argv.index("--output-last-message")+1]).write_bytes(b'{"verdict":"reject","reason":"unverified"}')
            return SimpleNamespace(returncode=0, stdout=b"\n".join(json.dumps(t).encode() for t in events))

        env = dict(OPENAI_API_KEY="fake", GRAPH_RSI_REVIEWER_API_KEY="fake")
        with patch.object(codex_backend.shutil, "which", return_value="codex"), \
                patch("os.environ", {**os.environ, **env}), patch("subprocess.run", side_effect=run):
            backend = codex_backend.Codex("reviewer", None)
            usage = dict(responses=0, input_tokens=0, output_tokens=0)
            tool = dict(description="submit", inputSchema={})
            self.assertEqual(backend.decide("skill", [], "{}", tool, usage), {"verdict": "reject", "reason": "unverified"})
            self.assertEqual(usage["input_tokens"], 10)
            events.insert(0, dict(type="item.started", item={"type": "command_execution"}))
            with self.assertRaises(RuntimeError):
                backend.decide("skill", [], "{}", tool, usage)

    def test_http_error_neither_follows_redirect_nor_logs_body(self):
        response = self.http.return_value.getresponse.return_value
        response.status = 307
        with self.assertRaisesRegex(RuntimeError, "^Responses API 返回 HTTP 307$"):
            client.post("private-key", {"input": "private input"})
        response.read.assert_not_called()
        self.http.return_value.request.assert_called_once()

    def test_each_role_has_separate_instructions_and_private_tools(self):
        self.assertEqual(ROLES, ("lead", "reviewer"))
        self.assertEqual(len({runner.instructions(role) for role in ROLES}), 2)
        with client.channel("reviewer", {"mode": "npu"}) as rpc:
            self.assertEqual([tool["name"] for tool in rpc("tools/list")["tools"]],
                             ["read_reviewer", "submit_reviewer"])

            def denied(name, **fields):
                self.assertTrue(rpc("tools/call", name=name, arguments=fields)["isError"])

            valid = dict(verdict="approve", reason="核对依赖")
            denied("submit_reviewer", **valid)
            denied("read_lead")
            denied("read_reviewer", role="lead")
            denied("trial")
            self.assertFalse(rpc("tools/call", name="read_reviewer", arguments={})["isError"])
            denied("read_reviewer")
            denied("submit_reviewer", **valid, memory_slack=1)
            denied("submit_reviewer", **dict(valid, verdict="promote"))
            denied("submit_reviewer", **dict(valid, reason="a\nb"))
            denied("submit_reviewer", **dict(valid, reason="a" * 601))
            self.assertFalse(rpc("tools/call", name="submit_reviewer", arguments=valid)["isError"])
            denied("submit_reviewer", **valid)
