"""Parent-bound profiler interfaces with the real controller and a synthetic transport."""
from unittest import TestCase
from graph_rsi.experiment.records import load, save

if __package__:
    from . import test_prof_lead as fixture, test_prof_cause
else:
    import test_prof_lead as fixture, test_prof_cause


class CandidateViewsTest(TestCase):
    setUp = fixture.ProfileLeadTest.setUp
    prepare = fixture.ProfileLeadTest.prepare
    call = fixture.ProfileLeadTest.call
    trial = fixture.ProfileLeadTest.trial
    reflect = fixture.ProfileLeadTest.reflect
    finish = fixture.ProfileLeadTest.finish
    captures = 0
    no_sample = False

    def rpc(self, device, action, **args):
        if action == "window_index":
            return dict(available=True, rows=[{"name": "arg0"}], sites=[], capabilities={"available": False})
        response = fixture.ProfileLeadTest.rpc(self, device, action, **args)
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

    def start(self):
        self.prepare("--profile-candidates", "--profile-memory", "--measured-trials", "1")
        self.call("baseline")
        self.call("profile")
        for name in fixture.prof_lead.READ:
            self.call(name)
        for view in ("profile", "graph"):
            self.call("inspect", view=view)
        self.assertEqual(self.call("inspect")["views_due"], [])
        self.assertTrue(self.call("inspect_wait_causes")["available"])
        self.assertEqual(self.call("inspect_communication_windows")["sites"], 0)
        self.call("diagnose", **fixture.NOTES)
        self.results["preflight"] = "discard"
        status = self.trial(fixture.fixture.FIRST)
        self.assertEqual(status["next_action"], "reflect")
        self.assertEqual(status["measured"], 1)
        return status["history"][-1]["id"]

    def test_pair_survives_close_and_detects_change(self):
        trial = self.start()
        result = self.call("compare_candidate_profiles", trial_id=trial)
        self.assertEqual(result["cross_rank"]["delta"]["mean_overlap_us"], 10.)
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(result["reference_id"], self.call("inspect")["profile_id"])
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
