"""Offline, parent-bound diagnostics from the real profiler archive protocol."""
import json
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment import candidate_evidence as evidence

if __package__:
    from . import test_candidate_views as fixture
else:
    import test_candidate_views as fixture


class EvidenceTest(TestCase):
    setUp = fixture.CandidateViewsTest.setUp
    prepare = fixture.CandidateViewsTest.prepare
    call = fixture.CandidateViewsTest.call
    trial = fixture.CandidateViewsTest.trial
    start = fixture.CandidateViewsTest.start
    captures = 0
    no_sample = False

    def rpc(self, device, action, **args):
        data = fixture.CandidateViewsTest.rpc(self, device, action, **args)
        if action == "analyze":
            report = data["report"]
            is_candidate = args.get("candidate_profile", False)
            report["step_breakdown"].update(step_count=2, steps=[dict(step=s) for s in (11, 12)])
            op = dict(op="Gemm", shape="2,3;3,5", dtype="DT_BF16", calls=3, summed_us=71. if is_candidate else 60.,
                      source="forbidden", counters={"aic_mac_ratio": .3, "secret": "forbidden"})
            kernels = [op, dict(op, shape="?", summed_us=80.), dict(op, op="Ambiguous"), dict(op, op="Ambiguous")]
            if not is_candidate:
                kernels.append(dict(op, op="Gone"))
            report["kernel_hardware"]["hot"] = kernels
            path = report["communication_path"]
            for row in path["steps"]:
                row["async_streams"] = dict(work_us=8, notify_wait_us=1, streams=[dict(stream=3, work_us=6)])
            member = path["upstream"]["rows"][0]["members"][1]
            member.update(leading_collective=dict(op="allreduce", outside_compute_us=35., source="forbidden"),
                          leading_family=dict(op="allreduce", calls=4, ranks=[2, 7]), top_op="sk-forbidden")
            report["allocation_pressure"].update(fx=dict(peak_known_bytes=432),
                                                 measured=dict(by_rank=[dict(rank=2, allocated_peak_mb=128)]))
            report["memory_lifetime"].update(paired_with_free=6)
        return data

    def collect(self):
        self.trial_id = self.start()
        self.pair = self.call("compare_candidate_profiles", trial_id=self.trial_id)
        self.state = load(self.out / "campaign.json")

    def read(self, key=None):
        return evidence.build(self.tools, self.state, key or self.trial_id, self.pair)

    def edit_capture(self, change):
        label = self.pair["current_id"]
        path = self.out / ("prof-" + label + ".json")
        data = load(path)
        change(data)
        save(path, data)
        self.state["report_sha256"][label] = sha(path.read_bytes())

    def test_two_steps_chain_and_only_unambiguous_kernels(self):
        self.collect()
        result = self.read()
        self.assertTrue(result["diagnostic_only"] and result["available"])
        self.assertEqual(result["timed"]["decision"], "discard")
        self.assertEqual(result["cross_rank"]["delta"]["mean_overlap_us"], 10.)
        self.assertEqual([r["step"] for r in result["after"]["slow_path"]["steps"]], [11, 12])
        self.assertEqual(result["before"]["slow_path"]["steps"][0]["async_streams"]["notify_wait_us"], 1)
        self.assertEqual(result["after"]["wait_causes"][0]["leading_short"]["outside_compute_us"], 35.)
        self.assertEqual(result["after"]["wait_causes"][0]["family_short"]["calls"], 4)
        self.assertEqual(result["after"]["allocation"]["by_rank"][0]["allocated_peak_mb"], 128)
        self.assertEqual(result["after"]["lifetime"]["paired_with_free"], 6)
        change, = result["kernel_changes"]
        self.assertEqual((change["op"], change["summed_delta_us"]), ("Gemm", 11.))
        encoded = json.dumps(result, allow_nan=False)
        self.assertLessEqual(len(encoded), evidence.MAX_BYTES)
        self.assertNotIn("forbidden", encoded)
        self.assertEqual(self.captures, 1)

    def test_no_capture_keeps_timing(self):
        self.no_sample = True
        self.collect()
        result = self.read()
        self.assertEqual(result["gaps"], ["profile_failed"])
        self.assertEqual(result["timed"]["decision"], "discard")
        self.assertNotIn("after", result)
        self.assertFalse(result["available"])

    def test_rejects_wrong_pair_or_changed_capture(self):
        self.collect()
        original = self.pair
        for field in ("reference_id", "current_id", "candidate", "parent", "trial_id", "profile_memory"):
            self.pair = dict(original, **{field: "other"})
            with self.assertRaises(ValueError):
                self.read()
        self.pair = original
        save(self.out / ("prof-" + original["current_id"] + ".json"), {})
        with self.assertRaisesRegex(ValueError, "Changed"):
            self.read()

    def test_verification_after_parent_rotation(self):
        self.collect()
        trial = self.state["events"][-1]
        verify = dict(trial, stage="verify", id="verify-event")
        save(self.out / "verify-event.json", verify)
        self.state["events"].extend([verify, dict(trial, id="later", stage="profile-pass", decision="ok")])
        result = self.read(verify["id"])
        self.assertEqual(result["trial_id"], trial["id"])
        self.assertEqual(result["reference_id"], self.pair["reference_id"])

    def test_incomplete_steps_do_not_manufacture_deltas(self):
        self.collect()
        self.edit_capture(lambda d: d["step_breakdown"]["steps"].pop())
        self.assertIn("whole_capture_kernels_not_comparable", self.read()["gaps"])
        self.edit_capture(lambda d: d["rank_imbalance"]["steps"].pop())
        result = self.read()
        self.assertIn("partial_rank_steps", result["gaps"])
        self.assertNotIn("kernel_changes", result)
        self.assertEqual(result["cross_rank"]["steps"], [11])
        self.edit_capture(lambda d: d.pop("rank_imbalance"))
        result = self.read()
        self.assertFalse(result["available"])
        self.assertIn("missing_or_ambiguous_rank_steps", result["gaps"])

    def test_budget_preserves_both_steps_and_counterexamples(self):
        self.collect()

        def add_windows(report):
            path = report["communication_path"]
            path["steps"][0]["wait_exposed_us"] = 60
            path["steps"][1]["wait_exposed_us"] = 10
            path["windows"] = [dict(step=s, rank=2, op="allgather", next_gap_us=i)
                               for s in (11, 12) for i in range(8)]

        self.edit_capture(add_windows)
        limit = len(json.dumps(self.read())) - 1
        with patch.object(evidence, "MAX_BYTES", limit):
            result = self.read()
        self.assertIn("details_truncated", result["gaps"])
        self.assertLessEqual(len(json.dumps(result)), limit)
        self.assertIn("slowest_wait_exposed_direction_varies_by_step", result["cross_rank"]["signals"])
        self.assertEqual([r["step"] for r in result["after"]["slow_path"]["windows"]], [11, 12])

    def test_mismatched_rank_sets_disable_comparison(self):
        self.collect()

        def change_ranks(report):
            report["rank_imbalance"]["ranks"] = [2, 8]
            for row in report["rank_imbalance"]["steps"]:
                row["by_rank"][1]["rank"] = 8

        self.edit_capture(change_ranks)
        result = self.read()
        self.assertFalse(result["available"])
        self.assertEqual(result["gaps"], ["rank_set_mismatch"])
