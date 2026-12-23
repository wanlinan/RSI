"""Mock only model replies and transport. Run real MCP servers, DeviceTools and banks."""
import json
import time
from types import SimpleNamespace
from unittest.mock import patch

from graph_rsi.memory import best as npu_bank
from graph_rsi.experiment import session, profiling
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.main import cli
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load
from graph_rsi.agents import team as runner

if __package__:
    from . import test_npu_continuous as fixture
else:
    import test_npu_continuous as fixture


FIRST, SECOND, THIRD = fixture.FIRST, fixture.SECOND, fixture.THIRD
FLAGS = ["--npu", "test", "--write-pass", "--trust-python", "--backend", "openai"]
DEVICE = ["--container", "train", "--recipe", "/recipe", "--devices", "0,1,2,3,4,5,6,7"]


class TeamFixture(fixture.DeviceFixture):
    def setUp(self):
        super().setUp()
        self.views, self.proposals, self.reviews = [], [FIRST], []
        self.drop = self.reject_replay = False
        self.clock = time.time()

        def backend(role, model):
            self.assertIn(role, ("lead", "reviewer"))
            return SimpleNamespace(model="fixture", request=self.reply)

        for mock in (patch("http.client.HTTPSConnection", side_effect=AssertionError("No network")),
                     patch("subprocess.run", side_effect=AssertionError("No external CLI")),
                     patch.object(runner, "Responses", side_effect=backend),
                     patch.object(runner, "Codex", side_effect=backend)):
            mock.start()
            self.addCleanup(mock.stop)

    def rpc(self, device, action, **args):
        if action == "poll" and self.starts[args["token"]]["stage"] == "preflight":
            self.clock += 86400
        if self.reject_replay and action == "replay":
            self.reject_replay = False
            return dict(valid=False, available=True, reason="dependency")
        result = super().rpc(device, action, **args)
        if self.drop and action == "start":
            self.drop = False
            raise RuntimeError("Lost connection")
        return result

    def reply(self, body):
        name = body["tool_choice"]["name"]
        stage, role = name.split("_", 1)
        self.assertIn(role, ("lead", "reviewer"))
        args = {}
        if stage == "submit":
            view = json.loads(body["input"][-1]["output"])
            self.assertEqual(view["mode"], "npu")
            self.assertNotIn("host", view)
            task = "review" if role == "reviewer" else view["task"]
            self.views.append((task, view))
            if role == "reviewer":
                history = json.loads(body["input"][0]["content"])["own_history"]
                for prior in history:
                    self.assertEqual(set(prior), {"verdict", "reason"})
                args = dict(verdict=self.reviews.pop(0) if self.reviews else "approve", reason="核对依赖")
            elif task == "diagnose":
                self.assertTrue(set(profiling.VIEWS) <= set(view["reports"]))
                args = fixture.NOTES
            elif task == "plan":
                args = dict(developer="lead", reason="检查等待", query="mm")
            elif task == "propose":
                args = dict(fixture.DRAFT, action="propose", kind="schedule", source=self.proposals.pop(0))
            elif task == "reflect":
                self.results.pop("preflight", None)
                args = dict(trigger="出现等待", mechanism="移动等待", limits="限本次测试",
                            claim="实验结论为" + view["receipt"]["decision"])
            else:
                self.fail(task)
        return dict(status="completed", output=[dict(
            type="function_call", name=name, call_id=name, arguments=json.dumps(args))])

    def launch(self, label, *extra):
        return cli(["api-multi", "--out", str(self.root / label), *FLAGS, *DEVICE, "--max-rounds", "1",
                    "--memory", str(self.root / "knowledge"), *extra])

    def resume(self, label, *extra):
        return cli(["api-multi", "--out", str(self.root / label), *FLAGS, "--resume", *extra])

    def assert_pair(self, label):
        sessions, = (self.root / label).glob("api-*/sessions")
        self.assertEqual({p.name for p in sessions.iterdir()}, {"lead", "reviewer"})
        ids = set()
        for role in ("lead", "reviewer"):
            folder = sessions / role
            log = load(folder / "session.json")
            self.assertEqual(log["role"], role)
            self.assertTrue(log["session_id"])
            ids.add(log["session_id"])
            turns = [load(p) for p in sorted(folder.glob("[0-9]*.json"))]
            self.assertEqual(len(turns), log["turns"])
            self.assertTrue(turns)
            for turn in turns:
                self.assertEqual(turn["session_id"], log["session_id"])
                self.assertEqual(turn["tools"], ["read_" + role, "submit_" + role])
            if role == "lead":
                self.assertTrue({"diagnose", "plan", "propose", "reflect"} <= {t["view"]["task"] for t in turns})
            else:
                for turn in turns:
                    self.assertEqual(set(turn["result"]), {"verdict", "reason"})
                    self.assertEqual(sha(turn["view"]["proposal"]["source"].encode()), turn["view"]["layer_sha256"])
        self.assertEqual(len(ids), 2)


class MultiDeviceTest(TeamFixture):
    def test_continuous_lead_command_uses_the_same_reviewer(self):
        out = self.root / "continuous"
        self.reviews = ["reject", "approve"]
        self.proposals = [FIRST, SECOND]
        with patch("shutil.which", return_value="codex"):
            result = cli(["lead", "--trust-python", "--continuous", "--npu", "test", *DEVICE,
                          "--max-trials", "1", "--out", str(out)])
            self.assertEqual(result, 0)
            summary = out / "summary.json"
            accepted = load(summary)
            self.assertEqual(accepted["best_sha256"], sha(SECOND.encode()))
            summary.unlink()
            self.assertEqual(cli(["lead", "--trust-python", "--resume", "--out", str(out)]), result)
        self.assertEqual(load(summary)["context_id"], accepted["context_id"])
        self.assert_pair("continuous")
        self.assertEqual([task for task, _ in self.views].count("review"), 2)
        self.assertEqual(sum(t["stage"] == "preflight" for t in self.starts.values()), 1)

    def test_inherit_archive_review_recapture_rollback(self):
        self.assertEqual(self.launch("first", "--investigate-accuracy"), 0)
        self.assert_pair("first")
        original = load(self.root / "first" / "summary.json")
        self.assertEqual((original["promotions"], original["measured"]), (1, 1))
        self.assertEqual(original["best_sha256"], sha(FIRST.encode()))
        self.views.clear()
        self.proposals = [SECOND, SECOND]
        self.results["verify"] = "rejected"
        self.assertEqual(self.launch("next", "--profile-run", str(self.root / "first"), "--backend", "codex"), 1)
        self.assert_pair("next")
        drafts = [view for task, view in self.views if task == "propose"]
        self.assertEqual([row["phase"] for row in drafts], ["draft", "trial"])
        self.assertEqual(drafts[0]["last_layer"], [FIRST])
        self.assertEqual(drafts[0]["lessons"][0]["qualification"], "validated")
        self.assertEqual(drafts[1]["archived_draft"]["source"], SECOND)
        self.assertIn("comparison", [v for task, v in self.views if task == "diagnose"][-1]["reports"])
        status = load(self.root / "next" / "summary.json")
        self.assertEqual(status["best_sha256"], original["best_sha256"])
        self.assertEqual(status["lessons"][0]["qualification"], "negative")
        self.assertEqual(status["history"][-1]["decision"], "rejected")
        self.assertTrue(status["history"][-1]["rolled_back"])
        scope = load(self.root / "next" / "mission.json")["device"]["scope"]
        self.assertEqual(npu_bank.load_best(self.root / "knowledge", scope)["chain"], [FIRST])

    def test_veto_then_replay_rejection_then_trial(self):
        self.reviews = ["reject", "approve", "approve"]
        self.proposals = [FIRST, SECOND, THIRD]
        self.reject_replay = True
        self.assertEqual(self.launch("review"), 0)
        trials = [job for job in self.starts.values() if job["stage"] == "preflight"]
        self.assertEqual([job["candidate"] for job in trials], [THIRD])
        replans = [view for task, view in self.views if task == "plan"]
        self.assertEqual(replans[1]["rejected"][0]["reason"], "核对依赖")
        self.assertEqual(replans[2]["rejected"][1]["reason"]["reason"], "dependency")
        self.assertEqual(len(load(self.root / "review" / "summary.json")["lessons"]), 1)

    def test_measured_failure_feeds_next_plan(self):
        self.results["preflight"] = "discard"
        self.proposals = [FIRST, SECOND]
        self.assertEqual(self.launch("retry", "--max-rounds", "2"), 0)
        plans = [v for task, v in self.views if task == "plan"]
        self.assertEqual(plans[1]["lessons"][0]["qualification"], "negative")
        self.assertEqual(plans[1]["recent"][-1]["reason"], "synthetic_failure")
        author = [v for task, v in self.views if task == "propose"][-1]
        self.assertEqual(author["failed_layer"]["source"], FIRST)
        self.assertEqual(author["limits"]["memory_slack"], .03)
        status = load(self.root / "retry" / "summary.json")
        self.assertEqual(status["best_sha256"], sha(SECOND.encode()))
        self.assertEqual(status["measured"], 2)

    def test_pause_after_repeated_static_rejection(self):
        self.proposals = ["import os\n" + FIRST] * 3
        self.assertEqual(self.launch("syntax"), 2)
        self.assertEqual([job["stage"] for job in self.starts.values()], ["baseline", "profile"])
        self.assertFalse(load(self.root / "syntax" / "campaign.json")["closed"])
        log = load(next((self.root / "syntax").glob("api-*/summary.json")))
        self.assertEqual(log["status"], "paused")
        self.assertEqual(log["stop_reason"], "rejections_limit")
        self.assertFalse(any(task == "review" for task, _ in self.views))

    def test_expired_receipt_closes_without_further_model_calls(self):
        self.results["preflight"] = "discard"
        clock = SimpleNamespace(time=lambda: self.clock, monotonic=time.monotonic)
        with patch.object(session, "time", clock):
            self.assertEqual(self.launch("expired"), 1)
        status = load(self.root / "expired" / "summary.json")
        self.assertEqual(status["stop_reason"], "deadline")
        self.assertEqual(status["lessons"][0]["qualification"], "negative")
        self.assertFalse(any(task == "reflect" for task, _ in self.views))

    def test_resume_pending_and_closed_never_starts_twice(self):
        self.drop = True
        with self.assertRaisesRegex(RuntimeError, "Lost connection"):
            self.launch("interrupted")
        self.assertEqual(len(self.starts), 1)
        npu_transport.rpc.reset_mock()
        with self.assertRaises(ValueError):
            self.resume("interrupted", "--npu", "other")
        with self.assertRaises(ValueError):
            self.resume("interrupted", "--budget-s", "80000")
        npu_transport.rpc.assert_not_called()
        self.assertEqual(self.resume("interrupted"), 0)
        self.assertEqual(npu_transport.rpc.call_args_list[0].args[1], "poll")
        self.assertEqual(sum(job["stage"] == "baseline" for job in self.starts.values()), 1)
        npu_transport.rpc.reset_mock()
        summary = self.root / "interrupted" / "summary.json"
        expected = load(summary)
        summary.unlink()
        self.assertEqual(self.resume("interrupted"), 0)
        self.assertEqual(load(summary)["context_id"], expected["context_id"])
        npu_transport.rpc.assert_not_called()

    def test_reject_unsafe_flags_before_binding(self):
        for flags in (["--profile-run", "missing"], ["--min-gain", "0"], ["--max-rounds", "0"]):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                self.launch("blocked", *flags)
        npu_transport.deploy.assert_not_called()
        npu_transport.rpc.assert_not_called()
