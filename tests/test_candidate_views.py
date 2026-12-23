"""Parent-bound profiler interfaces with the real controller and a synthetic transport."""
from graph_rsi.experiment.records import load, save

if __package__:
    from . import test_npu_continuous as fixture, test_prof_cause
else:
    import test_npu_continuous as fixture, test_prof_cause


RESULT = dict(findings="两步的平均重叠增加十微秒", bottleneck_shift="慢卡仍在等通信",
              degradation="核时间缺失，未能排除计算开销", counterevidence="慢卡总时长未下降",
              next_test="只调整下一段独立计算", falsifier="第二步等待若增加则放弃")


class CandidateFixture(fixture.DeviceFixture):
    captures = 0
    no_sample = False

    def rpc(self, device, action, **args):
        if action == "window_index":
            return dict(available=True, rows=[{"name": "arg0"}], sites=[], capabilities={"available": False})
        response = super().rpc(device, action, **args)
        if action == "analyze":
            report = response["report"]
            report.update(test_prof_cause.capture())
            report["fx_dependency"]["nodes"] = 1
            if args.get("candidate_profile"):
                self.captures += 1
                for step in report["rank_imbalance"]["steps"]:
                    for member in step["by_rank"]:
                        member["overlap_us"] += 10
                        member["exposed_us"] -= 10
        if action == "poll":
            req = self.starts[args["token"]]
            if req["stage"] == "preflight":
                self.assertTrue(req["profile_candidate"] and req["candidate_memory"])
                response["result"]["metrics"]["candidate_profile"] = (
                    dict(available=False, reason="profile_failed") if self.no_sample else
                    dict(available=True, sha256=req["sha256"], parent_sha256=req["parent_sha256"],
                         profile_memory=True, metrics={"step_ms": 100.}))
        return response

    def pending(self, decision="discard"):
        self.prepare("--profile-candidates", "--profile-memory", "--measured-trials", "1")
        self.call("baseline")
        self.call("profile")
        self.assertEqual(self.read_views(), [])
        self.assertTrue(self.call("inspect_wait_causes")["available"])
        self.assertEqual(self.call("inspect_communication_windows")["sites"], 0)
        self.stale = self.call("diagnose", **fixture.NOTES)["context_id"]
        self.results["preflight"] = decision
        status = self.trial(fixture.FIRST)
        self.key = status["history"][-1]["id"]
        self.assertEqual(status["next_action"], "diagnose_candidate")
        self.assertEqual(status["candidate_due"], self.key)
        self.assertEqual(status["candidate_analyses"], [])
        return status

    def start(self):
        self.assertEqual(self.pending()["measured"], 1)
        return self.key

    def evidence(self):
        return self.call("inspect_candidate_evidence", trial_id=self.key)

    def submit(self, recommendation="refine", **updates):
        return self.call("diagnose_candidate", trial_id=self.key, recommendation=recommendation,
                         **dict(RESULT, **updates))


class CandidateViewsTest(CandidateFixture):
    def test_pair_survives_close_and_detects_change(self):
        trial = self.start()
        result = self.call("compare_candidate_profiles", trial_id=trial)
        self.assertEqual(result["cross_rank"]["delta"]["mean_overlap_us"], 10.)
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(result["reference_id"], self.call("inspect")["profile_id"])
        self.evidence()
        self.submit("insufficient" if self.no_sample else "refine")
        self.reflect()
        self.finish("measured_trials")
        self.assertEqual(self.call("compare_candidate_profiles", trial_id=trial), result)
        self.assertEqual(self.captures, 1)
        save(self.out / ("prof-candidate-" + trial + ".json"), {})
        with self.assertRaises(ValueError):
            self.call("compare_candidate_profiles", trial_id=trial)

    def test_missing_capture_never_erases_timing(self):
        self.no_sample = True
        trial = self.start()
        pair = self.call("compare_candidate_profiles", trial_id=trial)
        self.assertFalse(pair["available"])
        self.assertEqual(pair["reason"], "profile_failed")
        self.evidence()
        self.submit("insufficient" if self.no_sample else "refine")
        self.reflect()
        self.assertEqual(self.finish("measured_trials")["measured"], 1)
        self.assertEqual(self.captures, 0)

    def test_reject_wrong_parent_and_stale_index(self):
        trial = self.start()
        state = load(self.out / "campaign.json")
        event = state["events"][-1]
        event["metrics"]["candidate_profile"]["parent_sha256"] = "a" * 64
        save(self.out / (trial + ".json"), event)
        save(self.out / "campaign.json", state)
        with self.assertRaises(ValueError):
            self.call("compare_candidate_profiles", trial_id=trial)
        save(next(self.out.glob("index-*.json")), {})
        with self.assertRaises(ValueError):
            self.call("inspect_communication_windows")
