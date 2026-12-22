"""Candidate Profiler gates and role handoff with synthetic transport and model responses."""
import json
from unittest import TestCase

from graph_rsi.experiment import session as npu_lead, profiling as prof_lead
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load, save

if __package__:
    from . import test_candidate_views as fixture, test_multi_device as device
else:
    import test_candidate_views as fixture, test_multi_device as device


RESULT = dict(findings="两步的平均重叠增加十微秒", bottleneck_shift="慢卡仍在等通信",
              degradation="核时间缺失，未能排除计算开销", counterevidence="慢卡总时长未下降",
              next_test="只调整下一段独立计算", falsifier="第二步等待若增加则放弃")


class CandidateReviewTest(TestCase):
    setUp = fixture.CandidateViewsTest.setUp
    call = fixture.CandidateViewsTest.call
    trial = fixture.CandidateViewsTest.trial
    reflect = fixture.CandidateViewsTest.reflect
    finish = fixture.CandidateViewsTest.finish
    rpc = fixture.CandidateViewsTest.rpc
    captures = 0
    no_sample = False

    def pending(self, decision="discard"):
        fixture.CandidateViewsTest.prepare(self, "--profile-candidates", "--profile-memory", "--measured-trials", "1")
        path = self.out / "mission.json"
        save(path, dict(load(path), candidate_analysis=True))
        self.tools = npu_lead.DeviceTools(self.out)
        self.call("baseline")
        self.call("profile")
        for name in prof_lead.READ:
            self.call(name)
        for view in ("profile", "graph"):
            self.call("inspect", view=view)
        ready = self.call("diagnose", **fixture.fixture.NOTES)
        self.results["preflight"] = decision
        status = self.trial(device.FIRST)
        self.key = status["history"][-1]["id"]
        self.assertEqual(status["next_action"], "diagnose_candidate")
        self.assertEqual(status["candidate_due"], self.key)
        self.assertEqual(status["candidate_analyses"], [])
        self.stale = ready["context_id"]
        return status

    def evidence(self):
        return self.call("inspect_candidate_evidence", trial_id=self.key)

    def submit(self, recommendation="refine", **updates):
        return self.call("diagnose_candidate", trial_id=self.key, recommendation=recommendation,
                         **dict(RESULT, **updates))

    def test_report_rechecks_pair_offline_and_keeps_gates_separate(self):
        from graph_rsi.experiment import overlap_report
        self.pending()
        self.evidence()
        self.submit()
        self.reflect()
        self.finish("measured_trials")
        real = (self.out / "overlap-report.md").read_text(encoding="utf8")
        self.assertIn("初筛未通过", real)
        self.assertIn("未掩盖通信变化", real)
        self.assertIn(self.key, real)
        npu_transport.rpc.reset_mock()
        state = load(self.out / "campaign.json")
        self.assertEqual(overlap_report.render(self.tools, state), real)
        path = self.out / ("prof-candidate-" + self.key + ".json")
        path.write_bytes(path.read_bytes() + b" ")
        with self.assertRaisesRegex(ValueError, "Changed candidate"):
            overlap_report.render(self.tools, state)
        npu_transport.rpc.assert_not_called()

    def test_report_export_failure_does_not_break_finish(self):
        from unittest.mock import patch
        self.pending()
        self.evidence()
        self.submit()
        self.reflect()
        with patch("graph_rsi.experiment.overlap_report.write", side_effect=PermissionError("locked")), \
                patch("sys.stderr") as stderr:
            self.finish("measured_trials")
            self.assertTrue(stderr.write.called)
        self.assertTrue(load(self.out / "campaign.json")["closed"])

    def test_veto_reports_actual_parent_memory(self):
        from graph_rsi.experiment.overlap_report import _memory
        m = dict(memory=dict(allocated_growth=.001, reserved_growth=.001), pressure=dict(by_rank=[
            dict(rank=7, vs_parent=dict(allocated_delta_mib=11, reserved_delta_mib=704)),
            dict(rank=1, vs_parent=dict(allocated_delta_mib=12, reserved_delta_mib=650))]))
        self.assertIn("+704.00 MiB（卡 7）", _memory(m, True))
        self.assertIn("+12.00 MiB（卡 1）", _memory(m, True))
        self.assertIn("+0.10%", _memory(m, False))

    def test_report_missing_sample_is_not_zero(self):
        from graph_rsi.experiment import overlap_report
        self.no_sample = True
        self.pending()
        self.evidence()
        state = load(self.out / "campaign.json")
        report = overlap_report.render(self.tools, state)
        self.assertIn("跳过掩盖率判断", report)
        self.assertIn("| — | — | — |", report)

    def test_joint_report_requires_verification_and_paired_measurements(self):
        from graph_rsi.experiment.overlap_report import _joint
        check = {"decision": "accepted"}
        cross = dict(available=True, complete=True, delta={"overlap_pp": 1},
                     by_step=[{"delta": {"overlap_pp": v}} for v in (-.1, 2.1)])
        self.assertIn("未同时达标", _joint(None, cross))
        self.assertIn("未同时达标", _joint({"decision": "rejected"}, cross))
        self.assertIn("缺少完整", _joint(check, dict(cross, complete=False)))
        self.assertIn("掩盖率未提高", _joint(check, dict(cross, delta={"overlap_pp": 0})))
        self.assertIn("未确认逐步一致", _joint(check, cross))
        cross["by_step"][0]["delta"]["overlap_pp"] = .1
        self.assertIn("各采样步方向一致", _joint(check, cross))

    def test_discard_requires_current_diagnosis_before_reflection(self):
        status = self.pending()
        lesson = dict(trial_id=self.key, trigger="出现等待", mechanism="调整等待", limits="本次实验", claim="结果未达标")
        with self.assertRaises(ValueError):
            self.call("reflect", lessons=[lesson])
        with self.assertRaises(ValueError):
            self.submit()
        doc = self.evidence()
        self.assertEqual(doc["cross_rank"]["delta"]["mean_overlap_us"], 10.)
        self.assertEqual(doc["decision"], "discard")
        self.assertEqual(set(doc["report_hashes"]), {doc["reference_id"], doc["current_id"]})
        with self.assertRaises(ValueError):
            self.submit(context_id=self.stale)
        with self.assertRaises(ValueError):
            self.submit("promote")
        with self.assertRaises(ValueError):
            self.submit(next_test="缺少\n单行")
        after = self.submit()
        self.assertEqual(after["next_action"], "reflect")
        self.assertNotEqual(after["context_id"], status["context_id"])
        with self.assertRaises(ValueError):
            self.submit()
        note, = after["candidate_analyses"]
        self.assertEqual(note["trial_id"], self.key)
        self.assertEqual(note["next_test"], RESULT["next_test"])
        self.assertEqual(note["evidence_sha256"], sha((self.out / f"candidate-evidence-{self.key}.json").read_bytes()))
        self.reflect()
        self.finish("measured_trials")
        npu_transport.rpc.reset_mock()
        self.tools = npu_lead.DeviceTools(self.out)
        self.assertEqual(self.evidence(), doc)
        self.assertEqual(self.call("inspect_candidate_diagnosis", trial_id=self.key), note)
        npu_transport.rpc.assert_not_called()

    def test_keep_requires_diagnosis_and_abba_can_still_reject(self):
        self.pending("keep")
        with self.assertRaises(ValueError):
            self.call("confirm", trial_id=self.key)
        self.evidence()
        with self.assertRaises(ValueError):
            self.submit("refine")
        status = self.submit("promote")
        self.assertEqual(status["next_action"], "confirm")
        self.assertFalse(status["best_sha256"])
        self.results["verify"] = "rejected"
        status = self.call("confirm", trial_id=self.key)
        self.assertEqual(status["next_action"], "reflect")
        self.assertFalse(status["best_sha256"])
        verification, = status["lesson_ids_due"]
        note = self.call("inspect_candidate_diagnosis", trial_id=verification)
        self.assertEqual(note["trial_id"], self.key)
        self.assertEqual(self.captures, 1)
        self.reflect()
        self.assertEqual(self.finish("measured_trials")["promotions"], 0)

    def test_missing_capture_allows_only_insufficient(self):
        self.no_sample = True
        self.pending()
        doc = self.evidence()
        self.assertFalse(doc["available"])
        self.assertEqual(doc["timed"]["candidate"]["step_ms"], 100.)
        self.assertEqual(doc["reason"], "profile_failed")
        with self.assertRaises(ValueError):
            self.submit("pivot")
        note, = self.submit("insufficient")["candidate_analyses"]
        self.assertFalse(note["available"])
        self.reflect()
        self.assertEqual(self.finish("measured_trials")["measured"], 1)
        self.assertEqual(self.captures, 0)

    def test_changed_evidence_capture_or_record_blocks_verification(self):
        self.pending("keep")
        doc = self.evidence()
        for file in (f"candidate-evidence-{self.key}.json", f"prof-{doc['reference_id']}.json",
                     f"prof-{doc['current_id']}.json"):
            path = self.out / file
            data = path.read_bytes()
            save(path, {})
            with self.subTest(file=file), self.assertRaises(ValueError):
                self.submit("promote")
            path.write_bytes(data)
        self.submit("promote")
        save(self.out / f"candidate-diagnosis-{self.key}.json", {})
        with self.assertRaises(ValueError):
            self.call("inspect_candidate_diagnosis", trial_id=self.key)
        with self.assertRaises(ValueError):
            self.call("confirm", trial_id=self.key)
        self.assertFalse(any(r["stage"] == "verify" for r in self.starts.values()))

    def test_changed_diagnosis_blocks_direct_reflection_before_memory_write(self):
        self.pending()
        self.evidence()
        self.submit()
        save(self.out / f"candidate-diagnosis-{self.key}.json", {})
        with self.assertRaises(ValueError):
            self.reflect()
        self.assertEqual(self.call("inspect")["lesson_ids_due"], [self.key])
        self.assertEqual(self.call("inspect_experience")["items"], [])


class CandidateRoleLoopTest(TestCase):
    """Real CLI, role MCP, DeviceLoop, state transitions and experience bank."""
    setUp = device.MultiDeviceTest.setUp
    launch = device.MultiDeviceTest.launch
    resume = device.MultiDeviceTest.resume
    captures = 0
    no_sample = False
    interrupt = False

    def rpc(self, device_id, action, **args):
        reply = fixture.CandidateViewsTest.rpc(self, device_id, action, **args)
        if action == "poll":
            request = self.starts[args["token"]]
            metrics = reply["result"]["metrics"]
            if request["stage"] in ("baseline", "preflight"):
                digest = request["sha256"] or "a" * 64
                metrics["audit"] = [dict(before="a" * 64, after=digest) for _ in range(8)]
            if request["stage"] == "preflight" and reply["result"]["decision"] == "discard":
                metrics.update(step_ms=99.9, gain=.001, reason="insufficient_gain", tokens_per_s=30., total_ms=800.,
                               memory=dict(max_extra_mib=0., allocated_growth=0., reserved_growth=0.),
                               max_error=dict(loss=0., grad_norm=0., sample=0.))
        return reply

    def reply(self, body):
        name = body["tool_choice"]["name"]
        if name in ("submit_profiler", "submit_planner"):
            view = json.loads(body["input"][-1]["output"])
            if name == "submit_profiler" and view.get("task") == "candidate":
                if self.interrupt:
                    self.interrupt = False
                    raise RuntimeError("Interrupted after candidate read")
                self.views.append(("candidate", view))
                doc = view["evidence"]
                action = "promote" if doc["decision"] == "keep" else "refine"
                args = dict(RESULT, recommendation=action if doc["available"] else "insufficient")
            elif name == "submit_planner" and "refinement" in view:
                self.views.append(("planner", view))
                args = dict(developer="comm", strategy="refine", reason="验证缩窄后的窗口", query="mm")
            else:
                return device.MultiDeviceTest.reply(self, body)
            return dict(status="completed", output=[dict(
                type="function_call", name=name, call_id=name, arguments=json.dumps(args))])
        return device.MultiDeviceTest.reply(self, body)

    def test_two_rounds_refine_a_near_miss_on_original_parent(self):
        self.proposals = [device.FIRST, device.SECOND]
        self.results["preflight"] = "discard"
        self.assertEqual(self.launch("rounds", "--profile-candidates", "--profile-memory", "--max-rounds", "2"), 0)
        first, second = [v for role, v in self.views if role == "candidate"]
        self.assertEqual(first["changed_layer"], device.FIRST)
        self.assertEqual(second["changed_layer"], device.SECOND)
        self.assertEqual(self.captures, 2)
        status = load(self.root / "rounds" / "summary.json")
        a, b = status["candidate_analyses"]
        self.assertEqual([a["recommendation"], b["recommendation"]], ["refine", "promote"])
        self.assertEqual([a, b], [v["candidate_diagnosis"] for role, v in self.views if role == "reflection"])
        self.assertEqual([v["receipt"]["stage"] for role, v in self.views if role == "reflection"],
                         ["preflight", "verify"])
        plan = [v for role, v in self.views if role == "planner"][-1]
        self.assertEqual(plan["candidate_analyses"], [a])
        self.assertEqual(plan["refinement"]["trial_id"], a["trial_id"])
        self.assertNotIn("source", plan["refinement"])
        author = [v for role, v in self.views if role == "comm"][-1]
        self.assertEqual(author["revision_source"], device.FIRST)
        self.assertEqual(author["last_layer"], [])
        self.assertEqual(second["preceding_revision"], a)
        self.assertEqual(b["revision_of"], a["trial_id"])
        self.assertEqual(status["best_sha256"], sha(device.SECOND.encode()))
        self.assertEqual((status["measured"], status["promotions"]), (2, 1))

    def test_missing_profile_reaches_profiler_and_reflection(self):
        self.no_sample = True
        self.results["preflight"] = "discard"
        self.assertEqual(self.launch("missing", "--profile-candidates", "--profile-memory"), 1)
        candidate, = [v for role, v in self.views if role == "candidate"]
        self.assertFalse(candidate["evidence"]["available"])
        self.assertEqual(candidate["evidence"]["reason"], "profile_failed")
        reflection, = [v for role, v in self.views if role == "reflection"]
        self.assertEqual(reflection["candidate_diagnosis"]["recommendation"], "insufficient")
        self.assertFalse(reflection["profile_comparison"]["available"])
        self.assertEqual(self.captures, 0)

    def test_resume_after_evidence_read_does_not_restart_or_resample(self):
        self.results["preflight"] = "discard"
        self.interrupt = True
        with self.assertRaisesRegex(RuntimeError, "Interrupted after candidate read"):
            self.launch("interrupted", "--profile-candidates", "--profile-memory")
        path = self.root / "interrupted"
        state = load(path / "campaign.json")
        key = state["events"][-1]["id"]
        self.assertIn(key, state["candidate_reads"])
        self.assertNotIn(key, state.get("candidate_diagnoses", {}))
        starts = list(self.starts)
        self.assertEqual(self.resume("interrupted"), 1)
        self.assertEqual(list(self.starts), starts)
        self.assertEqual(self.captures, 1)
        self.assertEqual([r for r, v in self.views][-2:], ["candidate", "reflection"])
        note, = load(path / "summary.json")["candidate_analyses"]
        self.assertEqual(note["trial_id"], key)
        npu_transport.rpc.reset_mock()
        self.assertEqual(self.resume("interrupted"), 1)
        npu_transport.rpc.assert_not_called()
