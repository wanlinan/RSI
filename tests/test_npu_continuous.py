"""Drive the continuous experiment tools and persistence with synthetic device replies."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu.verify import WINDOWS
from graph_rsi.main import parser
from graph_rsi.memory import best as npu_bank
from graph_rsi.experiment import session, profiling
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load
from graph_rsi.tools.graph.chain import pack, unpack


CONFIG = "c" * 64
FIRST = "def rewrite(gm):\n    gm.graph.lint()\n"
SECOND = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
THIRD = "def rewrite(gm):\n    gm.recompile()\n"


NOTES = dict(findings="通信 20us，主要是 AllGather。", opportunities="先移动等待，再看计算热点。",
             risks="旧采样仅有单卡，无法推断卡间偏差。", falsifier="暴露缩短但整步不变。")
DRAFT = dict(direction="delay_wait", source=SECOND, observation="通信后立即等待",
             mechanism="延迟等待到独立计算后", falsifier="整步没有改善")


class DeviceFixture(TestCase):
    """Stub device measurements, keeping the real parser, session, tools and receipts."""
    missing = False

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.starts = {}
        self.inspections = []
        self.results = {}
        for mocked in (patch.object(npu_transport, "_ssh", side_effect=AssertionError("Unexpected SSH")),
                       patch.object(npu_transport, "deploy", return_value={"resources": [CONFIG]}),
                       patch.object(npu_transport, "rpc", side_effect=self.rpc)):
            mocked.start()
            self.addCleanup(mocked.stop)

    def rpc(self, device, action, **args):
        if action == "analyze":
            exposed = 20 if "archive" in args else 15
            report = {name: dict(available=True, rank=0) for name in profiling.VIEWS}
            report["rank_imbalance"] = dict(available=False, reason="single_rank")
            report["communication_path"]["upstream"] = dict(available=True, rows=[{"step": 9}])
            report["communication"].update(
                steps=[dict(step=9, exposed_us=exposed, comm_us=20, overlap_us=20 - exposed)],
                by_op=[dict(step=9, op="allgather", exposed_us=exposed)])
            report["step_breakdown"].update(steps=[dict(step=9, stage_us=100, exposed_us=exposed)])
            return dict(metrics={"step_ms": 100.}, report=report)
        if action == "replay":
            return dict(available=True, valid=True, measured=False)
        if action == "inspect":
            self.inspections.append(args)
            return {"items": [] if args["query"] == "missing" else [{"op": "mm"}]}
        token = args["token"]
        if action == "start":
            self.assertNotIn(token, self.starts)
            request = args["request"]
            self.assertEqual(request["config_sha256"], CONFIG)
            if request["stage"] == "preflight":
                self.assertEqual(sha(request["candidate"].encode()), request["sha256"])
            self.starts[token] = request
            return {"started": True}
        self.assertEqual(action, "poll")
        if self.missing:
            return {"missing": True}
        request = self.starts[token]
        stage = request["stage"]
        decision = self.results.get(stage, {"preflight": "keep", "verify": "accepted"}.get(stage, "ok"))
        metrics = dict(step_ms=100.)
        if stage == "preflight":
            metrics.update(parent_sha256=request["parent_sha256"], gain=.04, cumulative_gain=.08)
        if stage == "verify":
            parent = request["parent_sha256"]
            gain = .01 if parent else .04
            total = .06 if parent else .04
            accept = decision == "accepted"
            windows = [dict(runs=list(names), gain=gain, total_gain=.01, throughput_gain=gain,
                            cumulative_gain=total, cumulative_total_gain=.02,
                            accepted=accept, reasons=[] if accept else ["steady_gain"]) for names in WINDOWS]
            metrics = dict(pass_sha256=request["sha256"], parent_sha256=parent, config_sha256=CONFIG,
                           min_gain=request["min_gain"], gate=request["min_gain"], gain=gain,
                           windows=windows, status=decision, cumulative_gain=total, cumulative_total_gain=.02)
        if decision in ("failed", "discard", "blocked"):
            metrics["reason"] = "synthetic_failure"
        return {"result": dict(decision=decision, metrics=metrics)}

    def prepare(self, *extra, name="first"):
        args = parser().parse_args([
            "api-multi", "--backend", "openai", "--npu", "test", "--container", "train",
            "--devices", "0,1,2,3,4,5,6,7", "--recipe", "/recipe", "--trust-python", "--write-pass",
            "--out", str(self.root / name), *extra,
        ])
        self.out, spec = session.prepare(args, args.out)
        self.scope = spec["device"]["scope"]
        self.memory = Path(spec["memory"])
        self.tools = session.DeviceTools(self.out)
        return self.call("inspect")

    def call(self, name, **args):
        schema = next(item["inputSchema"] for item in self.tools.catalog if item["name"] == name)
        if "context_id" in schema["required"] and "context_id" not in args:
            args["context_id"] = self.tools.call("inspect", {})["context_id"]
        return self.tools.call(name, args)

    def read_views(self):
        self.assertEqual(self.call("inspect")["next_action"], "diagnose")
        for name in profiling.READ:
            self.call(name)
        for view in ("profile", "graph"):
            self.call("inspect", view=view)
        return self.call("inspect")["views_due"]

    def diagnose(self):
        if "compare" in self.read_views():
            self.call("compare_profiles")
        return self.call("diagnose", **NOTES)

    def ready(self, *args):
        self.prepare(*args)
        self.assertEqual(self.call("baseline")["next_action"], "profile")
        self.assertEqual(self.call("profile")["next_action"], "diagnose")
        self.assertEqual(self.diagnose()["next_action"], "trial")

    def trial(self, layer, direction="lookup"):
        return self.call("trial", source=layer, direction=direction, mode="new",
                         observation="算子耗时较长", mechanism="减少访存", falsifier="核开销可能增加")

    def confirm(self, layer):
        candidate = self.trial(layer)
        self.assertEqual(candidate["next_action"], "confirm")
        return self.call("confirm", trial_id=candidate["confirm_id"])

    def reflect(self):
        status = self.call("inspect")
        self.assertEqual(status["next_action"], "reflect")
        key, = status["lesson_ids_due"]
        note = dict(trial_id=key, trigger="矩阵热点", mechanism="合并计算",
                    limits="限同配置", claim="测量记录" + key)
        result = self.call("reflect", lessons=[note])
        self.assertEqual(result["lesson_ids_due"], [])
        self.assertEqual(result["lessons"][0]["trial_id"], key)
        return result

    def finish(self, reason):
        result = self.call("finish", reason="达到停止条件", lessons=[])
        self.assertEqual(result["next_action"], "closed")
        self.assertEqual(result["stop_reason"], reason)
        self.assertEqual(load(self.out / "summary.json"), result)
        return result


class ContinuousToolsTest(DeviceFixture):
    def test_milestone_refresh_stack_and_reuse_in_new_task(self):
        self.ready("--max-rounds", "2")
        old_profile = self.call("inspect")["profile_id"]
        first = self.confirm(FIRST)
        self.assertTrue(first["target_confirmed"])
        self.assertEqual(first["best_sha256"], sha(FIRST.encode()))
        self.assertEqual(first["promotions"], 1)
        with self.assertRaises(ValueError):
            self.call("finish", reason="已达标", lessons=[])
        self.assertEqual(self.reflect()["next_action"], "profile")
        with self.assertRaises(ValueError):
            self.trial(SECOND)
        for view in ("graph", "profile"):
            with self.subTest(view=view), self.assertRaisesRegex(ValueError, "Capture the incumbent profile first"):
                self.call("inspect", view=view)
        fresh = self.call("profile")
        self.assertNotEqual(fresh["profile_id"], old_profile)
        self.call("inspect", view="graph", trial_id=old_profile)
        self.call("inspect", view="graph", query="missing")
        self.assertIn("graph", self.call("inspect")["views_due"])
        self.diagnose()
        self.assertEqual(self.inspections[-1]["winner"], sha(FIRST.encode()))
        with self.assertRaises(ValueError):
            self.trial(FIRST)
        second = self.confirm(SECOND)
        self.assertEqual(second["promotions"], 2)
        self.assertEqual(second["best_sha256"], sha(pack([FIRST, SECOND])))
        self.assertTrue(second["target_confirmed"])
        self.assertEqual(second["cumulative_verified_gain"], .06)
        self.assertEqual(second["history"][-1]["parent"], first["best_sha256"])
        self.assertEqual(self.call("inspect", view="source", trial_id=second["best_id"])["layers"],
                         [FIRST, SECOND])
        self.reflect()
        self.assertEqual(self.call("profile")["stop_reason"], "trials")
        done = self.finish("trials")
        self.assertEqual(len(done["lessons"]), 2)
        fresh_task = self.prepare("--max-rounds", "1", name="restart")
        self.assertEqual(fresh_task["lessons"], done["lessons"])
        self.assertEqual(fresh_task["history"], [])
        self.assertEqual(fresh_task["inherited"], second["best_sha256"])
        self.assertEqual(self.call("baseline")["next_action"], "restore")
        restored = self.call("restore")
        self.assertEqual(restored["best_sha256"], second["best_sha256"])
        self.assertEqual(restored["attempts_left"], 1)
        self.assertTrue(restored["history"][-1]["restore"])
        self.assertEqual(self.call("profile")["history"][-1]["stage"], "profile-pass")
        self.diagnose()
        self.results["preflight"] = "discard"
        loss = self.trial(THIRD)
        self.assertTrue(loss["history"][-1]["rolled_back"])
        self.assertEqual(loss["best_sha256"], restored["best_sha256"])
        proposed = list(self.starts.values())[-1]
        self.assertEqual(unpack(proposed["candidate"].encode()), [s.encode() for s in (FIRST, SECOND, THIRD)])
        self.assertEqual(self.reflect()["lessons"][0]["qualification"], "negative")
        self.finish("trials")
        self.assertEqual(npu_bank.load_best(self.memory, self.scope)["chain"], [FIRST, SECOND])

    def test_rejection_rolls_back_and_promotion_resets_patience(self):
        self.ready("--patience", "2")
        self.results["verify"] = "rejected"
        rejected = self.confirm(FIRST)
        self.assertEqual(rejected["best_sha256"], "")
        self.assertEqual(rejected["consecutive_misses"], 1)
        self.assertTrue(rejected["history"][-1]["rolled_back"])
        self.assertIsNone(npu_bank.load_best(self.memory, self.scope))
        self.assertEqual(self.reflect()["next_action"], "trial")
        with self.assertRaises(ValueError):
            self.trial(FIRST)
        self.results.clear()
        winner = self.confirm(SECOND)
        self.assertEqual(winner["consecutive_misses"], 0)
        self.assertEqual(winner["missed_directions"], [])
        self.assertEqual(npu_bank.load_best(self.memory, self.scope)["chain"], [SECOND])
        self.reflect()
        self.call("profile")
        self.diagnose()
        self.results["preflight"] = "failed"
        for layer in (FIRST, THIRD):
            failed = self.trial(layer)
            self.assertEqual(failed["best_id"], winner["best_id"])
            self.assertEqual(failed["history"][-1]["parent"], winner["best_sha256"])
            self.reflect()
        self.finish("patience")

    def test_direction_cutoff_and_reflection_cannot_be_skipped(self):
        self.ready("--direction-limit", "2")
        self.results["preflight"] = "discard"
        result = self.trial(FIRST)
        with self.assertRaises(ValueError):
            self.trial(SECOND)
        with self.assertRaises(ValueError):
            self.call("reflect", lessons=[{"trial_id": "other"}])
        self.reflect()
        with self.assertRaises(ValueError):
            self.call("finish", context_id=result["context_id"], lessons=[], reason="旧状态")
        self.trial(SECOND, "layout")
        self.assertEqual(self.reflect()["missed_directions"], ["layout", "lookup"])
        self.finish("directions")

    def test_time_reserve_and_deadline(self):
        self.ready()
        deadline = self.tools.spec["deadline"]
        for seconds, reason in ((149, "insufficient_trial_time"), (0, "deadline")):
            with patch("time.time", return_value=deadline - seconds):
                self.assertEqual(self.call("inspect")["stop_reason"], reason)
                with self.assertRaises(ValueError):
                    self.trial(FIRST)
        with patch("time.time", return_value=deadline - 1199):
            self.assertEqual(self.trial(FIRST)["stop_reason"], "insufficient_verification_time")
            self.finish("insufficient_verification_time")
        self.assertIsNone(npu_bank.load_best(self.memory, self.scope))

    def test_corrupt_parent_receipt_cannot_promote(self):
        self.ready()
        candidate = self.trial(FIRST)

        def wrong_parent(device, action, **kwargs):
            response = self.rpc(device, action, **kwargs)
            if action == "poll":
                response["result"]["metrics"]["parent_sha256"] = "1" * 64
            return response

        with patch.object(npu_transport, "rpc", side_effect=wrong_parent), self.assertRaises(ValueError):
            self.call("confirm", trial_id=candidate["confirm_id"])
        self.assertIsNone(npu_bank.load_best(self.memory, self.scope))
        self.assertEqual(self.call("inspect")["next_action"], "wait")
        self.assertEqual(self.call("wait")["best_sha256"], sha(FIRST.encode()))

    def test_late_failure_still_needs_a_lesson(self):
        self.ready()
        self.results["preflight"] = "discard"
        key, = self.trial(FIRST)["lesson_ids_due"]
        with patch("time.time", return_value=self.tools.spec["deadline"] + 1):
            with self.assertRaises(ValueError):
                self.call("finish", reason="预算耗尽", lessons=[])
            note = dict(trial_id=key, trigger="核耗时", mechanism="减少计算", limits="同一模型", claim="收益不足")
            status = self.call("finish", reason="预算耗尽", lessons=[note])
            self.assertEqual(status["stop_reason"], "deadline")
            self.assertEqual(status["lesson_ids_due"], [])
            self.assertEqual(status["lessons"][0]["qualification"], "negative")

    def test_safety_stop_cannot_be_retried_as_a_new_trial(self):
        self.ready()
        self.results["preflight"] = "blocked"
        result = self.trial(FIRST)
        self.assertEqual(result["stop_reason"], "blocked")
        self.assertEqual(result["lesson_ids_due"], [])
        with self.assertRaises(ValueError):
            self.trial(SECOND)
        self.finish("blocked")

    def test_failed_restore_does_not_replace_persistent_best(self):
        self.ready("--max-rounds", "1")
        self.confirm(FIRST)
        self.reflect()
        self.call("profile")
        self.finish("trials")
        self.prepare(name="next")
        self.call("baseline")
        self.results["preflight"] = "discard"
        loss = self.call("restore")
        self.assertEqual(loss["best_sha256"], "")
        self.assertEqual(loss["lesson_ids_due"], [])
        self.finish("restore_failed")
        self.assertEqual(npu_bank.load_best(self.memory, self.scope)["chain"], [FIRST])

    def test_default_min_gain_reaches_preflight_and_verification(self):
        self.ready()
        result = self.confirm(FIRST)
        self.assertEqual(result["min_gain"], .003)
        requests = [r for r in self.starts.values() if r["stage"] in ("preflight", "verify")]
        self.assertEqual([r["min_gain"] for r in requests], [.003, .003])
        self.assertEqual(result["target_speedup"], 1.02)

    def test_resume_verification_without_duplicate_launch(self):
        self.ready("--min-gain", "0.005")
        trial = self.trial(FIRST)
        with patch.object(npu_transport, "rpc", side_effect=lambda device, action, **kw:
                          self.rpc(device, action, **kw) if action == "start" else {"pending": True}), \
                patch("time.monotonic", side_effect=[0, 110]):
            pending = self.call("confirm", trial_id=trial["confirm_id"])
        self.assertEqual(pending["next_action"], "wait")
        self.tools = session.DeviceTools(self.out)
        self.assertEqual(self.call("inspect")["min_gain"], .005)
        self.assertEqual(self.call("wait")["next_action"], "reflect")
        self.assertEqual([v["stage"] for v in self.starts.values()].count("verify"), 1)
        self.reflect()
        self.assertEqual(self.call("inspect")["promotions"], 1)

    def test_invalid_options_before_deployment(self):
        for flag, value in (("--min-gain", "nan"), ("--patience", "0"), ("--max-rounds", "101"),
                            ("--direction-limit", "0"), ("--budget-s", "0")):
            with self.assertRaises(ValueError):
                self.prepare(flag, value)
        npu_transport.deploy.assert_not_called()

    def test_competing_promotion_stops_without_losing_or_repeating_receipt(self):
        self.ready()
        with patch.object(npu_bank, "save_best", side_effect=npu_bank.StaleParent):
            status = self.confirm(FIRST)
        self.assertEqual(status["next_action"], "finish")
        self.assertIsNone(status["pending"])
        self.assertEqual(status["history"][-1]["reason"], "stale_parent")
        self.assertEqual(status["promotions"], 0)
        self.assertEqual(self.call("wait")["next_action"], "finish")
        self.finish("blocked")

    def test_missing_ticket_after_grace_period_blocks_campaign_without_relaunch(self):
        self.prepare()
        self.missing = True
        with self.assertRaises(ValueError):
            self.call("baseline")
        submitted = load(self.out / "campaign.json")["pending"]["submitted"]
        with patch("time.time", return_value=submitted + 90), self.assertRaises(ValueError):
            self.call("wait")
        with patch("time.time", return_value=submitted + 91):
            result = self.call("wait")
        self.assertIsNone(result["pending"])
        self.assertEqual(result["next_action"], "finish")
        self.assertEqual(result["history"][-1]["decision"], "blocked")
        self.assertEqual(result["history"][-1]["failure"], "missing_ticket")
        with self.assertRaises(ValueError):
            self.call("baseline")
        self.assertFalse(self.call("finish", reason="提交回执缺失", lessons=[])["target_confirmed"])
        self.assertEqual(len(self.starts), 1)

    def test_corrupt_chain_and_nested_wrapper(self):
        frozen = pack([FIRST, SECOND])
        for bad in (frozen + b"# Extra source", frozen.replace(b"lint", b"other", 1)):
            with self.assertRaises(ValueError):
                unpack(bad)
        with self.assertRaises(ValueError):
            pack([frozen.decode(), THIRD])
