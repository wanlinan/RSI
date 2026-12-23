"""The optimizer can investigate a capture repeatedly without starting experiments."""
import json
from unittest import TestCase
from unittest.mock import Mock

from graph_rsi.agents.lead_prof import catalog, query
from graph_rsi.experiment import profiling

if __package__:
    from . import test_prof_lead as fixture
else:
    import test_prof_lead as fixture


class LeadProfTest(TestCase):
    def test_read_current_capture_and_refine_without_training(self):
        # Exercise the real DeviceTools receipt checks with synthetic transport.
        case = fixture.ProfileLeadTest()
        self.addCleanup(case.doCleanups)
        case.setUp()
        case.prepare("--analyze-prof")
        case.call("baseline")
        before = case.call("profile")
        starts = dict(case.starts)
        call = case.tools.call
        for view in profiling.VIEWS:
            data = query(call, "prof_view", dict(view=view))
            self.assertEqual(data["analysis_id"], before["analysis_id"])
            if view == "rank_imbalance":
                self.assertEqual(data["reason"], "single_rank")
        self.assertEqual(query(call, "prof_view", dict(view="upstream"))["rows"], [{"step": 9}])
        script = json.dumps(dict(path="communication.by_op", where={"exposed_us": {"gt": 10}},
                                 group_by="op", agg="mean", field="exposed_us", sort="-value"))
        rows = query(call, "prof_query", dict(script=script))["rows"]
        self.assertEqual(rows, [dict(op="allgather", samples=1, value=15)])
        self.assertEqual(query(call, "prof_compare", {})["reason"], "no_reference")
        for view in ("graph", "profile"):
            query(call, "prof_" + view, dict(query="mm", offset=20))
            self.assertEqual([case.inspections[-1][k] for k in ("view", "query", "offset")], [view, "mm", 20])
        after = case.call("inspect")
        self.assertEqual(after["views_due"], [])
        self.assertEqual(after["next_action"], "diagnose")
        self.assertEqual(after["context_id"], before["context_id"])
        self.assertEqual(case.starts, starts)

    def test_catalog_and_bound_candidate(self):
        names = {item["name"] for item in catalog()}
        self.assertEqual(names, {"prof_view", "prof_graph", "prof_profile", "prof_windows",
                                 "prof_query", "prof_compare"})
        bound = {item["name"]: item["inputSchema"] for item in catalog(trial_id="current")}
        self.assertEqual(set(bound) - names, {"prof_candidate", "prof_pressure"})
        for schema in bound.values():
            self.assertFalse(schema["additionalProperties"])
            self.assertEqual(set(schema["properties"]), set(schema["required"]))
            self.assertNotIn("trial_id", schema["properties"])
        call = Mock(return_value={"available": False, "reason": "candidate_not_sampled"})
        for name, operation in (("prof_candidate", "compare_candidate_profiles"),
                                ("prof_pressure", "inspect_trial_pressure")):
            with self.assertRaises(ValueError):
                query(call, name, {})
            result = query(call, name, {}, trial_id="current")
            self.assertEqual(result, call.return_value)
            call.assert_called_with(operation, {"trial_id": "current"})
        query(call, "prof_windows", {"query": "all_gather_7"})
        call.assert_called_with("inspect_communication_windows", {"query": "all_gather_7"})
        query(call, "prof_view", {"view": "wait_causes"})
        call.assert_called_with("inspect_wait_causes", {})

    def test_reject_unadvertised_operations_and_malformed_queries_before_transport(self):
        call = Mock()
        for name, args in [
                ("trial", {}), ("prof_view", {"view": "draft"}), ("prof_view", {"view": "experience"}),
                ("prof_graph", dict(query="", offset=False)), ("prof_profile", dict(query="", offset=-1)),
                ("prof_graph", dict(query="", offset=0, view="source")), ("prof_windows", dict(query="a" * 129)),
                ("prof_candidate", dict(trial_id="other")), ("prof_pressure", None), ("prof_compare", {"cmd": "id"}),
                ("prof_query", dict(script="import os")), ("prof_query", dict(script='{"path":"../mission.json"}')),
                ("prof_query", dict(script='{"path":"communication.by_op","limit":21}'))]:
            with self.subTest(name=name, args=args), self.assertRaises(ValueError):
                query(call, name, args, trial_id="current")
        call.assert_not_called()
