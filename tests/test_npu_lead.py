"""Exercise the device MCP loop with scripted receipts. No SSH, hardware or model."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.agents import lead
from graph_rsi.experiment import session as npu_lead
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load, save


SEED = "def rewrite(gm):\n    return None\n"
REVISED = "def rewrite(gm):\n    return gm\n"
HYPOTHESIS = dict(observation="采样显示矩阵乘法重复", mechanism="检查分支输入能否共享", falsifier="图未改变就放弃")
CONFIG = "c" * 64


def note(trial_id, claim):
    return dict(trial_id=trial_id, trigger="双分支乘法", mechanism="识别相同输入",
                claim=claim, limits="写入别名时保留两次计算")


class DeviceLeadTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "run"
        self.seed = self.root / "seed.py"
        self.seed.write_bytes(SEED.encode())
        self.starts = {}
        self.pending = False
        self.missing = False
        self.outcome = "accepted"
        self.gain = .07
        for mocked in (
            patch.object(npu_transport, "_ssh", side_effect=AssertionError("No SSH from a unit test")),
            patch.object(npu_transport, "deploy", return_value={"resources": [CONFIG]}),
            patch.object(npu_transport, "rpc", side_effect=self.remote),
        ):
            mocked.start()
            self.addCleanup(mocked.stop)

    def remote(self, device, action, **args):
        if action == "inspect":
            self.assertIn(args["view"], {"graph", "profile"})
            return dict(items=[] if args["query"] == "miss" else [{"op": "mm"}])
        token = args["token"]
        if action == "start":
            self.assertNotIn(token, self.starts)
            self.starts[token] = args["request"]
            self.assertEqual(args["request"]["config_sha256"], CONFIG)
            return {"started": True}
        self.assertEqual(action, "poll")
        request = self.starts[token]
        stage = request["stage"]
        if self.missing:
            return {"missing": True}
        if self.pending:
            return dict(pending=True, progress=dict(stage=stage))
        decision, metrics = "ok", dict(step_ms=100.)
        if stage in ("profile", "profile-pass"):
            metrics = dict(items=[{"op": "mm"}])
        if stage == "preflight":
            raw = request["candidate"]
            self.assertEqual(sha(raw.encode()), request["sha256"])
            if raw == SEED:
                decision, metrics = "failed", dict(reason="no_effect", pass_lines=[2])
            else:
                decision, metrics = "keep", dict(gain=.09, step_ms=91., hits=[1] * 8)
        if stage == "verify":
            # One remote request covers the eight fresh launches.
            self.assertEqual(request["candidate"], "")
            self.assertEqual(request["sha256"], sha(REVISED.encode()))
            decision = self.outcome
            windows = [dict(runs=names, gain=self.gain, throughput_gain=.08, total_gain=.03,
                            accepted=decision == "accepted", reasons=[] if decision == "accepted" else ["steady_gain"])
                       for names in (["A1", "B1", "B2", "A2"], ["A3", "B3", "B4", "A4"])]
            metrics = dict(status=decision, pass_sha256=request["sha256"], config_sha256=CONFIG,
                           gain=self.gain, gate=.02, windows=windows)
        return dict(result=dict(decision=decision, metrics=metrics))

    def args(self, *extra, out=None, resume=False):
        parser = argparse.ArgumentParser()
        lead.arguments(parser.add_subparsers(dest="cmd"))
        mode = ["--resume"] if resume else [
            "--npu", "ascend-test", "--container", "train", "--recipe", "/test", "--devices", "0,1,2,3,4,5,6,7",
            "--seed-pass", str(self.seed)]
        return parser.parse_args(["lead", "--out", str(out or self.out), "--trust-python", *mode, *extra])

    def prepare(self, *extra, out=None):
        location, _ = lead.prepare(self.args(*extra, out=out))
        self.tools = npu_lead.DeviceTools(location)
        return self.call("inspect")

    def call(self, operation, **fields):
        if operation not in ("inspect", "wait") and "context_id" not in fields:
            fields["context_id"] = self.tools.call("inspect", {})["context_id"]
        result = self.tools.dispatch("tools/call", dict(name=operation, arguments=fields))
        text = result["content"][0]["text"]
        if result["isError"]:
            raise ValueError(text)
        return json.loads(text)

    def ready(self, *extra):
        self.assertEqual(self.prepare(*extra)["next_action"], "baseline")
        self.assertEqual(self.call("baseline")["next_action"], "profile")
        self.assertIn("sampling", self.call("profile"))
        self.assertTrue(self.call("inspect", view="profile")["items"])
        self.assertTrue(self.call("inspect", view="graph")["items"])

    def candidate(self):
        result = self.call("trial", mode="new", source=REVISED, **HYPOTHESIS)
        self.assertFalse(result["target_confirmed"])
        self.assertEqual(result["history"][-1]["decision"], "keep")
        return result["history"][-1]["id"]

    def test_mcp_failure_revision_abba_profile_archive_and_distinct_task_recall(self):
        self.ready("--max-trials", "2")
        hello = self.tools.dispatch("initialize", dict(protocolVersion="2025-06-18"))
        self.assertIn("tools", hello["capabilities"])
        self.assertEqual({t["name"] for t in self.tools.dispatch("tools/list", {})["tools"]},
                         {"inspect", "baseline", "profile", "trial", "confirm", "wait", "finish"})
        self.assertEqual(self.call("inspect", view="seed")["source"], SEED)
        failed = self.call("trial", mode="seed", **HYPOTHESIS)["history"][-1]
        self.assertEqual(failed["decision"], "failed")
        key = failed["id"]
        self.assertEqual(self.call("inspect", view="failure", trial_id=key)["result"]["failure"], "no_effect")
        self.assertEqual(self.call("inspect", view="source", trial_id=key)["source"], SEED)
        with self.assertRaises(ValueError):
            self.call("trial", mode="new", source=SEED, **HYPOTHESIS)
        winner = self.candidate()
        self.assertEqual(self.call("inspect")["attempts_left"], 0)
        with self.assertRaises(ValueError):
            self.call("confirm", trial_id=key)
        with self.assertRaises(ValueError):
            self.call("trial", mode="new", source=REVISED + "\n", **HYPOTHESIS)
        result = self.call("confirm", trial_id=winner)
        self.assertTrue(result["target_confirmed"])
        verified = result["history"][-1]["id"]
        receipt = self.call("inspect", view="verification", trial_id=verified)
        self.assertEqual([r["runs"] for r in receipt["windows"]],
                         [["A1", "B1", "B2", "A2"], ["A3", "B3", "B4", "A4"]])
        with self.assertRaises(ValueError):
            self.call("confirm", trial_id=winner)
        self.assertIn("sampling", self.call("profile", trial_id=winner))
        with self.assertRaises(ValueError):
            self.call("finish", reason="完成", lessons=[note(verified, "等价分支合并")])
        done = self.call("finish", reason="完成", lessons=[note(key, "先核对实际输入形状"), note(verified, "等价分支合并")])
        self.assertEqual(done["next_action"], "closed")
        self.assertTrue(done["learning_complete"])
        self.assertTrue(load(self.out / "summary.json")["target_confirmed"])
        self.assertEqual([r["stage"] for r in self.starts.values()],
                         ["baseline", "profile", "preflight", "preflight", "verify", "profile-pass"])
        with self.assertRaises(ValueError):
            self.call("profile", trial_id=winner)
        new = self.prepare(out=self.root / "again")
        self.assertEqual(new["history"], [])
        self.assertFalse(new["target_confirmed"])
        self.assertEqual(new["lessons"], done["lessons"])
        self.assertEqual({l["trial_id"]: l["qualification"] for l in new["lessons"]},
                         {key: "negative", verified: "validated"})

    def test_pending_resume_no_relaunch_stale_context_and_missing_receipt(self):
        original = self.prepare()
        self.pending = True
        with patch("time.monotonic", side_effect=[0, 200]):
            pending = self.call("baseline")
        self.assertEqual(pending["pending"], "baseline")
        self.assertEqual(pending["next_action"], "wait")
        with self.assertRaises(ValueError):
            self.call("baseline")
        with self.assertRaises(ValueError):
            self.call("finish", reason="仍在运行", lessons=[])
        with self.assertRaises(ValueError):
            lead.prepare(self.args("--budget-s", "100", resume=True))
        location, mission = lead.prepare(self.args(resume=True))
        self.assertEqual(mission, self.tools.spec)
        self.tools = npu_lead.DeviceTools(location)
        self.missing = True
        with self.assertRaises(ValueError):
            self.call("wait")
        self.assertEqual(self.call("inspect")["pending"], "baseline")
        self.pending = self.missing = False
        self.assertEqual(self.call("wait")["next_action"], "profile")
        with self.assertRaises(ValueError):
            self.call("profile", context_id=original["context_id"])
        self.assertEqual(len(self.starts), 1)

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

    def test_graph_read_and_source_review_required_before_preflight(self):
        self.prepare()
        self.call("baseline")
        self.call("profile")
        self.call("inspect", view="graph", query="miss")
        self.assertEqual(self.call("inspect")["next_action"], "inspect_graph")
        with self.assertRaises(ValueError):
            self.call("trial", mode="seed", **HYPOTHESIS)
        self.call("inspect", view="graph")
        for mode, raw in (("new", "import os\ndef rewrite(gm): pass"), ("seed", REVISED)):
            with self.assertRaises(ValueError):
                self.call("trial", mode=mode, source=raw, **HYPOTHESIS)
        self.assertEqual(len(self.starts), 2)

    def test_failed_preflight_exhausts_budget_and_tampering_blocks_archive(self):
        self.ready("--max-trials", "1")
        status = self.call("trial", mode="seed", **HYPOTHESIS)
        key = status["history"][-1]["id"]
        self.assertEqual(status["next_action"], "finish")
        self.assertFalse(status["target_confirmed"])
        with self.assertRaises(ValueError):
            self.call("confirm", trial_id=key)
        path = self.out / (key + ".json")
        save(path, dict(load(path), decision="keep"))
        with self.assertRaisesRegex(ValueError, "Changed receipt"):
            self.call("finish", reason="首轮失败", lessons=[note(key, "先核对形状")])
        self.assertFalse(self.call("inspect")["learning_complete"])

    def test_rejected_abba_not_confirmed_or_archived_as_positive(self):
        self.ready()
        self.outcome, self.gain = "rejected", .01
        winner = self.candidate()
        result = self.call("confirm", trial_id=winner)
        self.assertFalse(result["target_confirmed"])
        self.assertEqual(result["next_action"], "trial")
        with self.assertRaises(ValueError):
            self.call("confirm", trial_id=winner)
        with self.assertRaises(ValueError):
            self.call("finish", reason="未达到目标", lessons=[])
        rejected = note(result["history"][-1]["id"], "复测波动时不应启用")
        done = self.call("finish", reason="未达到目标", lessons=[rejected])
        self.assertEqual(done["lessons"][0]["qualification"], "negative")
        self.assertFalse(done["target_confirmed"])

    def test_unbound_or_partial_verify_receipts_never_confirm_or_restart(self):
        self.ready()
        winner = self.candidate()
        self.pending = True
        with patch("time.monotonic", side_effect=[0, 200]):
            self.assertEqual(self.call("confirm", trial_id=winner)["pending"], "verify")
        self.pending = False
        token = next(reversed(self.starts))
        good = self.remote(None, "poll", token=token)["result"]
        metrics = good["metrics"]
        left, right = metrics["windows"]
        for change in (dict(config_sha256="f" * 64), dict(pass_sha256="0" * 64), dict(status="rejected"),
                       dict(gain=.11), dict(gate=.08), dict(gate=.01), dict(windows=[left]),
                       dict(windows=[right, left]), dict(windows=[left, dict(right, total_gain=0)]),
                       dict(windows=[left, dict(right, accepted=False)])):
            bad = dict(good, metrics=metrics | change)
            with self.subTest(change=change), patch.object(npu_transport, "rpc", return_value={"result": bad}), \
                    self.assertRaisesRegex(ValueError, "ABBA"):
                self.call("wait")
            self.assertFalse(self.call("inspect")["target_confirmed"])
        with patch.object(npu_transport, "rpc", return_value={"result": dict(good, id="replacement")}), \
                self.assertRaises(ValueError):
            self.call("wait")
        self.assertTrue(self.call("wait")["target_confirmed"])
        self.assertEqual(len(self.starts), 4)

    def test_stricter_user_goal_can_remain_unmet_even_when_verified(self):
        self.ready("--target-speedup", "1.20")
        result = self.call("confirm", trial_id=self.candidate())
        self.assertEqual(result["history"][-1]["decision"], "accepted")
        self.assertFalse(result["target_confirmed"])

    def test_deadline_and_trial_limits_are_not_resettable(self):
        for flag, value in (("--max-trials", "33"), ("--budget-s", "86401"), ("--target-speedup", "1")):
            with self.assertRaises(ValueError):
                self.prepare(flag, value)
        self.prepare()
        with patch("time.time", return_value=self.tools.spec["deadline"] + 1):
            with self.assertRaises(ValueError):
                self.call("baseline")
            self.assertEqual(self.call("finish", reason="预算耗尽", lessons=[])["next_action"], "closed")
        self.assertEqual(self.starts, {})

    def test_cli_explicit_trust_host_and_independent_npu_skill(self):
        from graph_rsi.main import cli
        for extra in (["--npu", "ascend-test"], ["--npu", "--trust-python"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                cli(["lead", "--out", str(self.out), *extra])
        npu_transport.deploy.assert_not_called()
        with patch("shutil.which", return_value="codex"), redirect_stdout(io.StringIO()), \
                patch("subprocess.run", side_effect=subprocess.TimeoutExpired("codex", 5)) as run, \
                self.assertRaisesRegex(RuntimeError, "超时"):
            lead.execute(self.args())
        command = run.call_args.args[0]
        self.assertTrue(any("graph_rsi.experiment.session" in flag and "--trust-python" in flag for flag in command))
        self.assertIn("read-only", command)
        self.assertIn((lead.SKILL / "references/npu-lead.md").read_text(encoding="utf-8"),
                      run.call_args.kwargs["input"].decode())
        self.assertEqual(self.starts, {})

    def test_cpu_input_overrides_and_unreviewed_seed_rejected_before_deploy(self):
        for flag in ("--hp", "--workload-py", "--prof"):
            with self.assertRaises(ValueError):
                self.prepare(flag, str(self.seed))
        self.seed.write_text("import os\ndef rewrite(gm): pass", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.prepare()
        npu_transport.deploy.assert_not_called()
        self.assertFalse(self.out.exists())

    def test_cli_can_reconnect_without_relaunching_a_lost_job(self):
        def reconnect(cmd, **kwargs):
            self.tools = npu_lead.DeviceTools(self.out)
            if not self.starts:
                self.pending = True
                with patch("time.monotonic", side_effect=[0, 200]):
                    self.assertEqual(self.call("baseline")["next_action"], "wait")
                return subprocess.CompletedProcess(cmd, 1)
            self.pending = False
            self.assertEqual(self.call("wait")["next_action"], "profile")
            self.call("finish", reason="无可行假设", lessons=[])
            Path(cmd[cmd.index("--output-last-message") + 1]).write_text("done", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        with patch("shutil.which", return_value="codex"), redirect_stdout(io.StringIO()), patch("time.sleep"), \
                patch("subprocess.run", side_effect=reconnect) as run:
            self.assertEqual(lead.execute(self.args()), 1)
        self.assertEqual(len(self.starts), 1)
        self.assertEqual(run.call_count, 2)
        self.assertEqual(npu_transport.deploy.call_count, 1)

    def test_cli_result_distinguishes_closed_without_gain_from_confirmed(self):
        for success in (False, True):
            self.out = self.root / f"job-{success}"

            def report(cmd, **kwargs):
                self.tools = npu_lead.DeviceTools(self.out)
                self.call("baseline")
                self.call("profile")
                self.call("inspect", view="graph")
                lessons = []
                if success:
                    verified = self.call("confirm", trial_id=self.candidate())["history"][-1]
                    lessons = [note(verified["id"], "共享输入需核对梯度")]
                self.call("finish", reason="结案", lessons=lessons)
                Path(cmd[cmd.index("--output-last-message") + 1]).write_text("done", encoding="utf-8")
                return subprocess.CompletedProcess(cmd, 0)

            with patch("shutil.which", return_value="codex"), redirect_stdout(io.StringIO()), \
                    patch("subprocess.run", side_effect=report):
                self.assertEqual(lead.execute(self.args()), 0 if success else 1)
