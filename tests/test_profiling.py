"""Check profiler evidence, archived drafts and resumption without SSH."""
from copy import deepcopy
from unittest.mock import patch

from graph_rsi.memory import best as npu_bank
from graph_rsi.experiment import session, profiling
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load, save
from graph_rsi.tools.graph.chain import unpack

if __package__:
    from . import test_npu_continuous as fixture
else:
    import test_npu_continuous as fixture


class ProfileTest(fixture.DeviceFixture):
    def archive(self):
        self.prepare("--max-rounds", "1")
        self.call("baseline")
        self.call("profile")
        self.read_views()
        self.call("diagnose", **fixture.NOTES)
        self.confirm(fixture.FIRST)
        self.reflect()
        self.call("profile")
        self.finish("trials")
        self.previous = self.out
        self.old_device = self.tools.device
        self.parent = sha(fixture.FIRST.encode())
        self.starts.clear()
        npu_transport.rpc.reset_mock()

    def restart(self, *more):
        self.archive()
        return self.prepare("--profile-run", str(self.previous), *more, name="new")

    def read_views(self):
        status = self.call("inspect")
        self.assertEqual(status["next_action"], "diagnose")
        self.assertTrue({*profiling.VIEWS, "graph", "profile"} <= set(status["views_due"]))
        for method in profiling.READ:
            result = self.call(method)
            self.assertEqual(result["analysis_id"], status["analysis_id"])
            if method == "inspect_rank_imbalance":
                self.assertEqual(result["reason"], "single_rank")
        self.call("inspect", view="profile")
        self.call("inspect", view="graph", query="missing")
        self.assertIn("graph", self.call("inspect")["views_due"])
        self.call("inspect", view="graph", query="mm")
        return self.call("inspect")["views_due"]

    def test_archive_draft_resume_recapture_reject_and_rollback(self):
        old = self.restart("--max-rounds", "1", "--wait-devices-s", "90")
        self.assertEqual((old["analysis_id"], old["analysis_parent"]), ("archive", self.parent))
        self.assertEqual(self.call("inspect", view="source")["layers"], [fixture.FIRST])
        self.assertTrue(npu_transport.deploy.call_args.kwargs["defer_idle"])
        with self.assertRaises(ValueError):
            self.call("baseline")
        with self.assertRaises(ValueError):
            self.call("diagnose", **fixture.NOTES)
        self.assertEqual(self.read_views(), [])
        self.assertEqual(self.inspections[-1]["archive"], self.old_device["run"])
        self.assertEqual(self.inspections[-1]["winner"], self.parent)
        self.assertEqual(self.call("compare_profiles")["reason"], "no_reference")
        self.assertEqual(self.call("inspect_upstream")["rows"], [{"step": 9}])
        self.assertEqual(self.call("inspect_communication_path")["upstream"]["tool"], "inspect_upstream")
        result = self.call("run_profile_analysis", script='{"path":"communication.by_op","where":{"step":9}}')
        self.assertEqual(result["rows"][0]["exposed_us"], 20)
        diagnosed = self.call("diagnose", **fixture.NOTES)
        self.assertEqual(diagnosed["next_action"], "draft")
        note = load(self.out / "diagnosis-archive.json")
        self.assertEqual(note["parent"], self.parent)
        self.assertEqual(note["report_sha256"], sha((self.out / "prof-archive.json").read_bytes()))
        with self.assertRaises(ValueError):
            self.call("draft", context_id=old["context_id"], **fixture.DRAFT)
        drafted = self.call("draft", **fixture.DRAFT)
        self.assertEqual(drafted["next_action"], "baseline")
        self.assertEqual(drafted["draft_sha256"], sha(fixture.DRAFT["source"].encode()))
        self.assertFalse(self.starts)
        self.tools = session.DeviceTools(self.out)
        self.assertEqual(self.call("inspect_draft")["source"], fixture.DRAFT["source"])
        self.assertEqual(self.call("baseline")["next_action"], "restore")
        self.assertEqual(self.call("restore")["best_sha256"], self.parent)
        fresh = self.call("profile")
        self.assertNotEqual(fresh["analysis_id"], old["analysis_id"])
        self.assertIsNone(fresh["diagnosis"])
        started = list(self.starts.values())
        self.assertTrue(all(r["wait_devices_s"] == 90 for r in started))
        self.assertEqual([r["stage"] for r in started if r.get("profile_all_ranks")], ["profile-pass"])
        with self.assertRaises(ValueError):
            self.trial(fixture.SECOND)
        self.assertEqual(self.read_views(), ["compare"])
        self.assertNotIn("archive", self.inspections[-1])
        with self.assertRaises(ValueError):
            self.call("diagnose", **fixture.NOTES)
        diff = self.call("compare_profiles")
        self.assertEqual((diff["reference_id"], diff["current_id"]), ("archive", fresh["profile_id"]))
        self.assertEqual(diff["communication"]["delta"]["exposed_us"], -5)
        with patch("graph_rsi.tools.profiler.query.compare", return_value={"available": False}), patch(
                "graph_rsi.tools.profiler.cause.compare", return_value={"available": True}):
            self.assertTrue(self.call("compare_profiles")["available"])
        analyzes = [r for r in npu_transport.rpc.call_args_list if r.args[1] == "analyze"]
        self.assertEqual(len(analyzes), 2)
        self.assertEqual(self.call("diagnose", **fixture.NOTES)["next_action"], "trial")
        replay = self.call("replay_schedule", source=fixture.DRAFT["source"])
        self.assertFalse(replay["replay"]["measured"])
        self.assertNotIn("archive", npu_transport.rpc.call_args.kwargs)
        self.results["verify"] = "rejected"
        rejected = self.confirm(fixture.DRAFT["source"])
        self.assertTrue(rejected["history"][-1]["rolled_back"])
        self.assertEqual(rejected["best_sha256"], self.parent)
        challenger = list(self.starts.values())[-2]
        self.assertEqual(unpack(challenger["candidate"].encode()), [fixture.FIRST.encode(), fixture.SECOND.encode()])
        self.assertEqual(self.reflect()["lessons"][0]["qualification"], "negative")
        self.assertEqual(self.finish("trials")["promotions"], 0)
        self.assertEqual(npu_bank.load_best(self.memory, self.scope)["chain"], [fixture.FIRST])

    def test_fresh_only_then_promote_and_require_full_new_evidence(self):
        first = self.prepare("--max-rounds", "2")
        self.assertEqual(first["next_action"], "baseline")
        names = {item["name"] for item in self.tools.catalog}
        self.assertTrue({item["name"] for item in profiling.catalog()} <= names)
        with self.assertRaises(ValueError):
            self.call("inspect_communication")
        self.call("baseline")
        profile = self.call("profile")
        self.assertEqual(profile["analysis_parent"], "")
        self.assertEqual(self.read_views(), [])
        self.assertEqual(self.call("diagnose", **fixture.NOTES)["next_action"], "trial")
        self.confirm(fixture.FIRST)
        self.reflect()
        after = self.call("profile")
        self.assertEqual(after["analysis_parent"], sha(fixture.FIRST.encode()))
        self.assertIn("compare", after["views_due"])
        self.call("inspect", view="graph", trial_id=profile["profile_id"])
        self.assertIn("graph", self.call("inspect")["views_due"])
        self.assertEqual(self.read_views(), ["compare"])
        self.assertEqual(self.call("compare_profiles")["reference_id"], profile["profile_id"])
        self.assertEqual(self.call("diagnose", **fixture.NOTES)["next_action"], "trial")

    def test_replay_absent_invalid_or_unavailable_cannot_authorize_allocation(self):
        self.restart()
        self.read_views()
        status = self.call("diagnose", **fixture.NOTES)
        for result in (dict(available=False, reason="missing_rank_zero_graph"), dict(available=False, valid=True),
                       dict(available=True, valid=False), dict(available=True), {}):
            with self.subTest(result=result), patch.object(npu_transport, "rpc", return_value=result):
                response = self.call("draft", **fixture.DRAFT)
                self.assertEqual(response["next_action"], "draft")
                self.assertEqual(response["context_id"], status["context_id"])
                self.assertFalse((self.out / "draft.py").exists())
        with self.assertRaises(ValueError):
            self.call("baseline")
        with self.assertRaises(ValueError):
            self.call("inspect_draft")
        self.assertFalse(self.starts)

    def test_busy_queue_can_resume_without_duplicate_launch_or_new_trial(self):
        self.restart("--wait-devices-s", "90")
        self.read_views()
        self.call("diagnose", **fixture.NOTES)
        self.call("draft", **fixture.DRAFT)

        def busy(device, action, **kwargs):
            if action == "poll":
                return dict(pending=True, progress=dict(stage="waiting_for_devices"))
            return self.rpc(device, action, **kwargs)

        with patch.object(npu_transport, "rpc", side_effect=busy), patch("time.monotonic", side_effect=[0, 110]):
            status = self.call("baseline")
        self.assertEqual(status["next_action"], "wait")
        self.assertEqual(status["progress"]["stage"], "waiting_for_devices")
        self.tools = session.DeviceTools(self.out)
        for name in ("baseline", "inspect_communication", "compare_profiles"):
            with self.assertRaises(ValueError):
                self.call(name)
        self.assertEqual(self.call("wait")["next_action"], "restore")
        self.assertEqual(len(self.starts), 1)

    def test_remote_receipt_cache_and_draft_integrity(self):
        self.restart()
        wrong = self.rpc(self.tools.device, "analyze")
        wrong["metrics"]["step_ms"] += 5
        with patch.object(npu_transport, "rpc", return_value=wrong), self.assertRaises(ValueError):
            self.call("inspect_communication")
        self.assertFalse((self.out / "prof-archive.json").exists())
        self.read_views()
        path = self.out / "prof-archive.json"
        data = path.read_bytes()
        save(path, {})
        with self.assertRaises(ValueError):
            self.call("diagnose", **fixture.NOTES)
        path.write_bytes(data)
        with self.assertRaises(ValueError):
            self.call("diagnose", **dict(fixture.NOTES, findings=" "))
        self.call("diagnose", **fixture.NOTES)
        with self.assertRaises(ValueError):
            self.call("draft", **dict(fixture.DRAFT, source="import os"))
        self.call("draft", **fixture.DRAFT)
        (self.out / "draft.py").write_text(fixture.THIRD)
        with self.assertRaises(ValueError):
            self.call("inspect_draft")
        self.assertFalse(self.starts)

    def test_archive_requires_matching_environment_winner_and_closed_receipt(self):
        self.archive()
        for key in ("scope", "recipe", "identity", "devices", "host", "container"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                profiling.archive(self.previous, dict(self.old_device, **{key: "other"}), self.parent)
        with self.assertRaises(ValueError):
            profiling.archive(self.previous, self.old_device, "e" * 64)
        path = self.previous / "campaign.json"
        state = load(path)
        for change in (dict(closed=False), dict(pending={"stage": "baseline"})):
            save(path, dict(state, **change))
            with self.assertRaises(ValueError):
                self.prepare("--profile-run", str(self.previous), name="invalid")
        save(path, state)
        event = deepcopy(state["events"][-1])
        event["metrics"]["step_ms"] += 1
        save(self.previous / (event["id"] + ".json"), event)
        with self.assertRaises(ValueError):
            self.prepare("--profile-run", str(self.previous), name="invalid")
        self.assertFalse(self.starts)

    def test_changed_diagnosis_or_report_cannot_launch_a_trial(self):
        self.prepare()
        self.call("baseline")
        status = self.call("profile")
        key = status["analysis_id"]
        self.read_views()
        self.call("diagnose", **fixture.NOTES)
        for prefix in ("diagnosis-", "prof-"):
            path = self.out / (prefix + key + ".json")
            original = path.read_bytes()
            save(path, {})
            with self.assertRaises(ValueError):
                self.trial(fixture.FIRST)
            path.write_bytes(original)
        self.assertEqual(len(self.starts), 2)

    def test_measured_target_skips_failures_and_queries_frozen_preflight(self):
        self.prepare("--max-rounds", "4", "--measured-trials", "1", "--profile-memory")
        self.assertEqual(self.call("inspect_experience")["total"], 0)
        self.call("baseline")
        self.call("profile")
        self.assertNotIn("profile_memory", list(self.starts.values())[0])
        self.assertTrue(list(self.starts.values())[1]["profile_memory"])
        self.read_views()
        self.call("diagnose", **fixture.NOTES)
        self.results["preflight"] = "failed"
        self.assertEqual(self.trial(fixture.FIRST)["measured_left"], 1)
        self.reflect()
        self.assertEqual(self.call("inspect_experience", query="矩阵热点")["matched"], 1)
        self.results["preflight"] = "discard"
        result = self.trial(fixture.SECOND)
        self.assertEqual((result["measured"], result["measured_left"], result["attempts_left"]), (1, 0, 2))
        key = result["history"][-1]["id"]
        self.assertFalse(self.call("inspect_trial_pressure", trial_id=key)["available"])
        with self.assertRaises(ValueError):
            self.call("inspect_trial_pressure", trial_id="unknown")
        self.assertEqual(self.reflect()["next_action"], "finish")
        self.finish("measured_trials")

    def test_measured_target_still_requires_final_verification(self):
        self.prepare("--measured-trials", "1", "--max-rounds", "2")
        self.call("baseline")
        self.call("profile")
        self.read_views()
        self.call("diagnose", **fixture.NOTES)
        self.assertEqual(self.trial(fixture.FIRST)["next_action"], "confirm")
        self.assertEqual(self.call("inspect")["measured_left"], 0)

    def test_invalid_wait_and_measurement_budgets(self):
        for count in ("0", "3"):
            with self.assertRaises(ValueError):
                self.prepare("--measured-trials", count, "--max-rounds", "2")
        for wait in ("-1", "31"):
            with self.assertRaises(ValueError):
                self.prepare("--budget-s", "30", "--wait-devices-s", wait)
        npu_transport.deploy.assert_not_called()
