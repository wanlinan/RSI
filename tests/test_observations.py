from unittest import TestCase

from graph_rsi.agents.observations import summarize
from graph_rsi.agents.server import check_optimizer
from graph_rsi.memory import bank


class ObservationTests(TestCase):
    def summary(self, task, **data):
        view = dict(mode="npu", task=task, **data)
        note = summarize(view)
        if task == "diagnose_candidate":
            view["task"] = "candidate"
        check_optimizer(view, note)
        if task == "reflect":
            bank._check(dict(trial_id=data["receipt"]["id"], **note))
        return note

    def test_no_model_attribution_or_submission(self):
        note = self.summary("diagnose", parent="", min_gain=.003)
        self.assertIn("自动归档当前原图", note["findings"])
        self.assertIn("0.300%", note["falsifier"])
        for task in ("submit_pass", "review", "steer", "propose"):
            with self.assertRaises(ValueError):
                summarize(dict(task=task))

    def test_candidate_records_observations_and_preserves_revision_options(self):
        doc = dict(available=True, decision="keep", timed=dict(parent=dict(step_ms=1729.46),
                   candidate=dict(step_ms=1698.1)), cross_rank=dict(delta=dict(slowest_stage_us=-1234.0)))
        note = self.summary("candidate", evidence=doc)
        self.assertIn("1698.100", note["findings"])
        self.assertIn("历史父版", note["findings"])
        self.assertIn("-1.234", note["bottleneck_shift"])
        self.assertEqual(note["recommendation"], "promote")
        doc.update(decision="discard")
        doc["timed"]["candidate"]["reason"] = "insufficient_gain"
        self.assertEqual(self.summary("diagnose_candidate", evidence=doc)["recommendation"], "refine")
        doc["timed"]["candidate"]["reason"] = "memory_limit"
        self.assertEqual(self.summary("candidate", evidence=doc)["recommendation"], "insufficient")

    def test_no_effect_does_not_claim_that_no_code_was_written(self):
        event = dict(id="t30", stage="preflight", decision="discard", reason="no_effect", step_ms=1564.)
        doc = dict(available=False, decision="discard", timed=dict(candidate=event))
        for text in (self.summary("candidate", evidence=doc)["findings"],
                     self.summary("reflect", receipt=event)["claim"]):
            self.assertIn("仅供诊断", text)
            self.assertNotIn("未产生改动", text)

    def test_missing_sample_does_not_imply_measured_gain(self):
        doc = dict(available=False, decision="failed", timed=dict(candidate=dict(reason="numerical_mismatch")))
        note = self.summary("candidate", evidence=doc)
        self.assertIn("精度超差", note["findings"])
        self.assertNotIn("毫秒", note["findings"])
        self.assertEqual(note["recommendation"], "insufficient")

    def test_earliest_failure_across_ranks_uses_diagnostic_label(self):
        mismatch = dict(rank=0, step=7, field="sample", absolute_error=.03, tolerance=.001)
        receipt = dict(id="t18", stage="preflight", decision="failed", reason="numerical_mismatch",
                       mismatch=mismatch, accuracy_diagnostic=dict(observed_ms=1618.298))
        note = self.summary("reflect", receipt=receipt, hypothesis=dict(mechanism="来自 /private/path"),
                            first_mismatch_by_rank=[mismatch, dict(mismatch, rank=3, step=4)])
        self.assertIn("第 4 步第 3 卡抽样参数", note["claim"])
        self.assertIn("容差 0.001", note["claim"])
        self.assertIn("诊断步时 1618.298 毫秒，不计收益", note["claim"])
        self.assertNotIn("/private", str(note))

    def test_verification_carries_both_windows_and_marks_hypothesis(self):
        event = dict(id="t17", stage="verify", decision="rejected",
                     windows=[dict(gain=.004), dict(gain=-.002)])
        note = self.summary("reflect", receipt=event, hypothesis=dict(mechanism="减少冗余取行"))
        self.assertIn("复验落选", note["claim"])
        self.assertIn("+0.400%、-0.200%", note["claim"])
        self.assertIn("假设", note["mechanism"])
        self.assertIn("减少冗余取行", note["mechanism"])
