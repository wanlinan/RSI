"""Multi-role retention, transport and deadline boundaries. No network or device."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from graph_rsi.memory import experience as npu_memory
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save
from graph_rsi.backends.cpu import authoring as author
from graph_rsi.memory import cpu_bank as bank
from graph_rsi.agents import client, codex_backend, team as runner
from graph_rsi.backends.simulation import synthesis

if __package__:
    from .test_multi_author import cat_view, context
else:
    from test_multi_author import cat_view, context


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
        env = dict(OPENAI_API_KEY="secret", GRAPH_RSI_COMM_API_KEY="secret", PATH="test")
        with patch("os.environ", env), patch("subprocess.run") as launch:
            launch.return_value.returncode = 0
            npu_transport._ssh("true", b"{}", spec=spec)
            self.assertEqual(launch.call_args.kwargs["env"], dict(PATH="test"))

    def test_budget_checked_before_and_after_model_turn(self):
        team = runner.Team(SimpleNamespace(out=self.root, write_pass=True, backend="offline", model=None))
        team.start()
        with patch.object(runner, "turn") as turn:
            team.deadline = 0
            with self.assertRaises(client.BudgetExpired):
                team.ask("graph", 1, {})
            turn.assert_not_called()
            team.deadline = float("inf")
            with patch.object(runner, "seconds_left", side_effect=[1, client.BudgetExpired()]), \
                    self.assertRaises(client.BudgetExpired):
                team.ask("graph", 2, {})
            turn.assert_called_once()
        self.assertEqual(team.sessions["graph"]["history"], [])
        self.assertEqual(load(self.root / "sessions/graph/session.json")["turns"], 0)

    def test_codex_turn_isolated_and_local_tools_blocked(self):
        events = [dict(type="turn.completed", usage=dict(input_tokens=10, output_tokens=3))]

        def run(argv, **kw):
            self.assertIn("--ephemeral", argv)
            self.assertNotIn("OPENAI_API_KEY", kw["env"])
            self.assertNotIn("GRAPH_RSI_GRAPH_API_KEY", kw["env"])
            self.assertIn(b"own_history", kw["input"])
            Path(argv[argv.index("--output-last-message")+1]).write_bytes(b'{"action":"stop"}')
            return SimpleNamespace(returncode=0, stdout=b"\n".join(json.dumps(t).encode() for t in events))

        env = dict(OPENAI_API_KEY="fake", GRAPH_RSI_GRAPH_API_KEY="fake")
        with patch.object(codex_backend.shutil, "which", return_value="codex"), \
                patch("os.environ", {**os.environ, **env}), patch("subprocess.run", side_effect=run):
            backend = codex_backend.Codex("graph", None)
            usage = dict(responses=0, input_tokens=0, output_tokens=0)
            tool = dict(description="submit", inputSchema={})
            self.assertEqual(backend.decide("skill", [], "{}", tool, usage), {"action": "stop"})
            self.assertEqual(usage["input_tokens"], 10)
            events.insert(0, dict(type="item.started", item={"type": "command_execution"}))
            with self.assertRaises(RuntimeError):
                backend.decide("skill", [], "{}", tool, usage)

    def test_controller_timeout_requires_clean_matching_receipt(self):
        self.enterContext(patch.object(author.campaign, "_trial", side_effect=RuntimeError("crash")))
        after = dict(history=[dict(id="trial", decision="crash")], stop_reason="time_budget_exhausted", pending=None)
        self.enterContext(patch.object(author.planner, "context", return_value=after))
        path = self.root / "trials/trial/result.json"
        path.parent.mkdir(parents=True)
        for cleanup, reason in [("FAIL", "TimeoutExpired:"), ("PASS", "ValueError: invalid")]:
            save(path, dict(cleanup=cleanup, reason=reason))
            with self.assertRaises(RuntimeError):
                author._trial(None, self.root, dict(history=[]))
        save(path, dict(cleanup="PASS", reason="TimeoutExpired: command"))
        result = author._trial(None, self.root, dict(history=[]))
        self.assertEqual(result["history"][0]["failure"], "time_budget_exhausted")

    def test_fixed_binding_can_reuse_unsubmitted_bytes(self):
        answer = synthesis.decide_pass("graph", cat_view())
        decisions = [dict(answer, node="invisible"), answer]
        def ask(role, index, view):
            if role == "graph":
                return decisions.pop(0)
            if role == "reviewer":
                return dict(verdict="reject", reason="test")
            return synthesis.decide_pass(role, view)
        attempts = set()
        for index, reason in enumerate(["proposal_invalid", "review_rejected"]):
            _, result, _ = author._round(None, self.root, context(), SimpleNamespace(ask=ask), index,
                                         self.root / str(index), None, None, attempts, 2)
            self.assertEqual(result["failure"], reason)
            self.assertEqual(len(attempts), index)

    def test_cpu_and_device_memories_are_separate(self):
        bank.Bank(self.root, "e"*64)
        with self.assertRaises(ValueError):
            npu_memory.history(self.root, "e"*64)
        (self.root / "device/graph-rsi-npu-v1").mkdir(parents=True)
        with self.assertRaises(ValueError):
            bank.Bank(self.root / "device", "e"*64)

    def test_experience_coordinates_and_restore_deduplication(self):
        mem = bank.Bank(self.root, "f"*64)
        obs = dict(id="old", decision="crash", pass_sha256="e"*64)
        mem.record(dict(observed=obs))
        mem.record(dict(observed=obs, reflection=dict(lesson="首处 [75,0]，保留分支")))
        for i in range(8):
            mem.record(dict(observed=dict(obs, layer=0, id=f"replay-{i}")))
        self.assertEqual(len(mem.recall()), 2)
        self.assertIn("(75,0)", mem.recall()[1]["lesson"])
        self.assertIsNone(bank._text("secret [75,0]"))

    def _fixture(self):
        args = SimpleNamespace(workload_py=None, trust_python=True, backend="openai", max_rounds=1,
                               prof=None, target_speedup=None, hp=self.root / "hp")
        workload = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/python/workload.py"
        ctx = dict(context(), workload_sha256=source.sha(source.read(workload)), target_confirmed=False,
                   history=[dict(profile=None, decision="baseline")], stop_reason=None)
        ctl = Mock()
        ctl.exclusive.return_value = nullcontext()
        self.enterContext(patch.object(author.upstream, "controller", return_value=ctl))
        for name in ("_initialize", "_check", "_refresh", "_trial", "_finish"):
            self.enterContext(patch.object(author.campaign, name, return_value=ctx))
        self.enterContext(patch.object(author.planner, "context", return_value=ctx))
        mem = self.enterContext(patch.object(bank, "Bank")).return_value
        mem.workload, mem.scope = ctx["workload_sha256"], "scope"
        mem.layers.return_value = mem.recall.return_value = []
        mem.record.return_value = mem.promote.return_value = True
        return args, ctx, mem

    def test_rejected_drafts_do_not_count_as_measured(self):
        args, ctx, mem = self._fixture()
        summary, team = dict(rounds=[]), Mock(spec=["ask"])
        team.ask.return_value = dict(next_focus="stop")
        def blocked(*a, **kw):
            a[5].mkdir()
            return ctx, dict(decision="blocked", failure="review_rejected"), None
        with patch.object(author, "_round", side_effect=blocked):
            self.assertEqual(author.experiment(args, team, self.root, summary), "no_valid_trial")
        self.assertEqual(summary["executed_trials"], 0)
        mem.promote.assert_not_called()

    def test_restore_feedback_passed_and_reflection_error_keeps_confirmation(self):
        args, ctx, mem = self._fixture()
        summary, team = dict(rounds=[]), Mock(spec=["ask"])
        team.ask.side_effect = RuntimeError("model unavailable")
        last = dict(id="restore", decision="discard", failure="numerical_mismatch")
        def restore(*a):
            a[-1]["restoration"].append(last)
            return ctx
        def accepted(*a, **kw):
            self.assertEqual(a[6], last)
            a[5].mkdir()
            return (dict(ctx, next_action="finalize", parent="new", target_confirmed=True),
                    dict(id="new", decision="keep", paired_cpu=dict(speedup=1.2)), None)
        with patch.object(author, "_restore", side_effect=restore), patch.object(author, "_round", side_effect=accepted):
            with self.assertRaisesRegex(RuntimeError, "model unavailable"):
                author.experiment(args, team, self.root, summary)
        self.assertEqual(summary["reflection_failed_at"], 1)
        self.assertTrue(summary["published"])
        self.assertIsNone(summary["rounds"][0]["reflection"])
        self.assertEqual(mem.record.call_count, 2)

    def test_confirmed_partial_restore_never_publishes(self):
        args, ctx, mem = self._fixture()
        summary = dict(rounds=[])
        def restore(*a):
            a[-1]["restoration"].append(dict(id="A", decision="keep", paired_cpu={"speedup": 1.4}))
            return dict(ctx, next_action="finalize", parent="A", target_confirmed=True, stop_reason="target_confirmed")
        with patch.object(author, "_restore", side_effect=restore):
            self.assertEqual(author.experiment(args, Mock(spec=[]), self.root, summary), "target_confirmed")
        mem.promote.assert_not_called()
