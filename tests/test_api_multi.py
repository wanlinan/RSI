"""No credentials, remote model, or accelerator required."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.main import cli
from graph_rsi.experiment.records import load
from graph_rsi.agents import client, offline
from graph_rsi.agents.server import ROLES


class MultiAgentTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        # Any unmocked HTTPS request, even on an API-enabled developer machine, fails the test.
        self.enterContext(patch("http.client.HTTPSConnection", side_effect=AssertionError("live API")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("network")))

    def command(self, *args):
        with redirect_stdout(io.StringIO()):
            return cli(["api-multi", "--out", str(self.out), *args])

    def session(self, name, index):
        return load(self.out / "sessions" / name / f"{index:04}.json")

    def test_offline_loop_and_scoped_evidence(self):
        with patch("os.environ", dict(os.environ, OPENAI_API_KEY="never-use-this")):
            self.assertEqual(self.command(), 0)
        summary = load(self.out / "summary.json")
        self.assertEqual(summary["backend"], "offline")
        self.assertTrue(summary["simulation"])
        agents = summary["sessions"]
        self.assertEqual(set(agents), set(ROLES))
        for field in ("session_id", "skill_sha256"):
            self.assertEqual(len({v[field] for v in agents.values()}), len(ROLES))
        for name, session in agents.items():
            self.assertGreater(session["turns"], 0)
            self.assertEqual(session["input_tokens"] + session["output_tokens"], 0)
            for path in (self.out / "sessions" / name).glob("[0-9]*.json"):
                data = load(path)
                self.assertEqual(data["session_id"], session["session_id"])
                self.assertEqual(data["tools"], ["read_" + name, "submit_" + name])
        first, second, third, fourth = summary["rounds"]
        self.assertEqual(first["observed"]["failure"], "memory")
        self.assertFalse(first["observed"]["promoted"])
        self.assertEqual(first["observed"]["memory"]["max_extra_mib"], 1536)
        self.assertEqual(self.session("planner", 2)["view"]["reflection"], first["reflection"])
        self.assertEqual(self.session("planner", 2)["view"]["previous"], first["observed"])
        self.assertEqual(second["developer"], "memory")
        self.assertEqual(second["observed"]["spec"]["max_in_flight_gb"], .0625)
        self.assertEqual(load(self.out / "proposal-0002.json")["reflection"], first["reflection"]["lesson"])
        self.assertEqual(load(self.out / "proposal-0003.json")["parent"], "best")
        self.assertEqual(third["action"], "overlap")
        self.assertEqual(fourth["observed"]["hits"], [1])
        for r in [second, third, fourth]:
            self.assertEqual(len(r["observed"]["window_gains"]), 2)
            self.assertTrue(r["observed"]["promoted"])
        self.assertAlmostEqual(summary["best_gain"], .104)
        self.assertEqual(set(self.session("profiler", 4)["view"]), {"profile", "sites"})
        self.assertNotIn("proposal", self.session("reflection", 4)["view"])
        self.assertNotIn("previous_memory", self.session("comm", 3)["view"])
        self.assertNotIn("comm_fraction", self.session("memory", 2)["view"])
        self.assertNotIn("hypothesis", self.session("planner", 2)["view"]["previous"])
        with self.assertRaises(FileExistsError):
            self.command()

    def test_real_stdio_mcp_confines_role_order_and_fields(self):
        with client.channel("comm", {"options": {"bucket": {}}}) as rpc:
            self.assertEqual([t["name"] for t in rpc("tools/list")["tools"]], ["read_comm", "submit_comm"])

            def denied(name, **fields):
                self.assertTrue(rpc("tools/call", name=name, arguments=fields)["isError"])

            valid = dict(action="bucket", evidence="测量结果", hypothesis="尝试分桶")
            denied("submit_comm", **valid)
            denied("read_reviewer")
            denied("read_comm", role="reviewer")
            denied("trial")
            self.assertFalse(rpc("tools/call", name="read_comm", arguments={})["isError"])
            denied("read_comm")
            denied("submit_comm", **valid, memory_slack=1)
            denied("submit_comm", **dict(valid, action="small_prefetch"))
            denied("submit_comm", **dict(valid, evidence="a\nb"))
            denied("submit_comm", **dict(valid, evidence="a" * 601))
            denied("submit_reviewer", verdict="approve", reason="伪造")
            self.assertFalse(rpc("tools/call", name="submit_comm", arguments=valid)["isError"])
            denied("submit_comm", **valid)

    def test_missing_api_config_fails_before_init(self):
        with patch("os.environ", {}), self.assertRaisesRegex(ValueError, "API Key"):
            self.command("--backend", "openai")
        self.assertFalse(self.out.exists())

    def test_review_veto_prevents_experiment(self):
        real = offline.decide

        def veto(role, view):
            return dict(verdict="reject", reason="拒绝") if role == "reviewer" else real(role, view)

        with patch.object(offline, "decide", veto):
            self.assertEqual(self.command(), 2)
        self.assertEqual(load(self.out / "summary.json")["status"], "review_rejected")
        self.assertEqual(load(self.out / "experiment/state.json")["history"], [])
        self.assertFalse((self.out / "experiment/round-0002").exists())

    def test_regression_overrides_screen_and_informs_next_plan(self):
        self.assertEqual(self.command("--scenario", "regression", "--max-rounds", "3"), 0)
        previous = self.session("planner", 3)["view"]["previous"]
        self.assertGreater(previous["screen_gain"], .02)
        self.assertLess(previous["window_gains"][0], 0)
        self.assertEqual(previous["failure"], "regression")
        self.assertFalse(previous["promoted"])
        self.assertEqual(self.session("planner", 3)["result"]["developer"], "graph")
        self.assertEqual(load(self.out / "proposal-0003.json")["parent"], "baseline")
        self.assertIsNone(load(self.out / "summary.json")["best_round"])

    def test_wrong_function_rejected_no_fallback(self):
        bad = dict(status="completed", output=[dict(type="function_call", name="submit_reviewer",
                                                    call_id="1", arguments="{}")])
        with patch("os.environ", dict(os.environ, OPENAI_API_KEY="dummy", OPENAI_MODEL="mock")), \
                patch.object(client, "post", return_value=bad) as send, \
                self.assertRaisesRegex(RuntimeError, "工具调用"):
            self.command("--backend", "openai")
        send.assert_called_once()
        self.assertEqual(load(self.out / "summary.json")["status"], "aborted")
        self.assertEqual(load(self.out / "experiment/state.json")["history"], [])

    def test_failure_after_measurement_preserves_evidence(self):
        decide = offline.decide

        def interrupt(role, view):
            if role == "reflection":
                raise RuntimeError("复盘中断")
            return decide(role, view)

        with patch.object(offline, "decide", interrupt), self.assertRaisesRegex(RuntimeError, "复盘中断"):
            self.command()
        summary = load(self.out / "summary.json")
        self.assertEqual(summary["status"], "aborted")
        self.assertEqual(summary["sessions"]["reflection"]["responses"], 1)
        entry, = summary["rounds"]
        self.assertIsNone(entry["reflection"])
        self.assertEqual(entry["observed"]["failure"], "memory")

    def test_numerical_failure_stops_without_promotion(self):
        self.assertEqual(self.command("--scenario", "quality"), 0)
        summary = load(self.out / "summary.json")
        self.assertEqual(summary["status"], "reflection_stop")
        self.assertEqual(summary["rounds"][0]["observed"]["failure"], "invalid")
        self.assertIsNone(summary["best_round"])

    def test_http_error_neither_follows_redirect_nor_logs_body(self):
        with patch("http.client.HTTPSConnection") as https:
            response = https.return_value.getresponse.return_value
            response.status = 307
            with self.assertRaisesRegex(RuntimeError, "^Responses API 返回 HTTP 307$"):
                client.post("private-key", {"input": "private input"})
            response.read.assert_not_called()
            https.return_value.request.assert_called_once()

    def test_mock_http_role_keys_isolated_history_and_usage(self):
        calls = []
        fixture = offline.Offline()

        def simulate(method, path, body, headers):
            payload = json.loads(body)
            name = payload["tool_choice"]["name"]
            phase, role = name.split("_", 1)
            self.assertEqual((method, path), ("POST", "/v1/responses"))
            self.assertEqual(headers["Authorization"], "Bearer secret_" + role)
            self.assertEqual(payload["model"], "model_" + role)
            self.assertFalse(payload["store"])
            self.assertFalse(payload["parallel_tool_calls"])
            self.assertNotIn("previous_response_id", payload)
            self.assertNotIn("conversation", payload)
            self.assertIn("name: " + role + "\n", payload["instructions"])
            function, = payload["tools"]
            self.assertEqual(function["name"], name)
            self.assertTrue(function["strict"])
            self.assertFalse(function["parameters"]["additionalProperties"])
            items = payload["input"]
            old = json.loads(items[0]["content"])["own_history"]
            self.assertEqual(old, [r for k, r in calls if k == role][-3:])
            if phase == "read":
                self.assertEqual(len(items), 1)
            else:
                self.assertEqual(items[-1]["type"], "function_call_output")
                self.assertEqual(items[-1]["call_id"], "mock_read_" + role)
                self.assertEqual(items[1]["encrypted_content"], "private_" + role)
            answer = fixture.request(payload)
            if phase == "submit":
                calls.append((role, json.loads(answer["output"][0]["arguments"])))
            answer["output"].insert(0, dict(type="reasoning", encrypted_content="private_" + role))
            answer["usage"] = {"input_tokens": 10, "output_tokens": 5}
            connection.getresponse.return_value.status = 200
            connection.getresponse.return_value.read.return_value = json.dumps(answer).encode()

        env = {f"GRAPH_RSI_{role.upper()}_{kind}": prefix + role
               for role in ROLES for kind, prefix in [("MODEL", "model_"), ("API_KEY", "secret_")]}
        with patch("os.environ", {**os.environ, **env}), patch("http.client.HTTPSConnection") as https, \
                patch("subprocess.Popen", wraps=client.subprocess.Popen) as popen:
            connection = https.return_value
            connection.request.side_effect = simulate
            self.assertEqual(self.command("--backend", "openai"), 0)
            self.assertEqual(connection.request.call_count, 40)
            for start in popen.call_args_list:
                self.assertFalse(set(start.kwargs["env"]) & set(env))
        for session in load(self.out / "summary.json")["sessions"].values():
            self.assertEqual(session["input_tokens"], session["turns"] * 20)
            self.assertEqual(session["output_tokens"], session["turns"] * 10)
        for path in self.out.rglob("*.json"):
            data = path.read_bytes()
            self.assertNotIn(b"secret_", data)
            self.assertNotIn(b"private_", data)

    @skipUnless(find_spec("torch"), "requires PyTorch for real FX")
    def test_real_cpu_fx_without_simulated_gain(self):
        self.assertEqual(self.command("--scenario", "transpose", "--max-rounds", "1"), 0)
        summary = load(self.out / "summary.json")
        self.assertEqual(summary["rounds"][0]["developer"], "graph")
        self.assertIsNone(summary["best_round"])
        audit = load(self.out / "experiment/round-0002/03-screen/rank-0.json")["audit"]
        self.assertNotEqual(audit["before"], audit["after"])
        self.assertTrue(audit["cpu_check"]["loss_equal"])
        self.assertTrue(audit["cpu_check"]["grad_equal"])
        self.assertTrue(audit["cpu_check"]["simulated_rank_metrics"])
