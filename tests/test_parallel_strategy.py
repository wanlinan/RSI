"""A grouped pass is one proposal and one vote, with exact coverage on replay."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.agents.server import device_catalog
from graph_rsi.controller import Controller
from graph_rsi.experiment.contract import DEFAULT
from graph_rsi.tools.graph import parallel_strategy as ps


def fixture():
    rows, sites = [], []
    for i in (0, 3, 6):
        names = ["compute_" + str(i), "ag_" + str(i), "wait_" + str(i)]
        for j, name in enumerate(names):
            rows.append(dict(name=name, position=i+j, target="aten.mm.default" if j == 0 else name,
                             inputs=[], op="call_function", phase="forward"))
        sites.append(dict(name=names[1], kind="fsdp_all_gather", launch=i+1, wait=i+2,
                          earliest_start=i, latest_wait=i+2, advance_compute=1, delay_compute=0,
                          output_bytes=4096, phase="forward"))
    return dict(rows=rows, sites=sites)


class JointStrategyTest(TestCase):
    def setUp(self):
        self.index = fixture()
        self.menu, self.bindings = ps.catalog(self.index, False)
        self.plan = dict(strategy_group="family_1", member_names="-", query="ag_0",
                         developer="lead", focus="comm", purpose="improve", reason="multi-window")

    def test_schema_and_custom(self):
        fields = device_catalog("lead", dict(task="plan", parallel_strategies=self.menu))[-1]["inputSchema"]
        self.assertIn("strategy_group", fields["required"])
        self.assertIn("member_names", fields["required"])
        self.assertIn("family_1", fields["properties"]["strategy_group"]["enum"])
        choose = lambda **kw: ps.select(self.index, self.menu, self.bindings, dict(self.plan, **kw))
        self.assertEqual(choose()["positions"], [1, 4, 7])
        self.assertEqual(choose(strategy_group="custom", member_names="ag_0,ag_6")["positions"], [1, 7])
        for names in ("ag_0", "ag_0,ag_0", "ag_0,not_measured", "ag_3,ag_6"):
            with self.assertRaises(ValueError):
                choose(strategy_group="custom", member_names=names)
        with self.assertRaises(ValueError):
            choose(strategy_group="operator")

    def test_partial_extra_and_duplicate_coverage_fail(self):
        group = ps.select(self.index, self.menu, self.bindings, self.plan)
        for hits in ([1], [1, 4, 7, 9], [1, 1, 4], [True, 4, 7], None):
            self.assertTrue(ps.check_hits(group, dict(affected_launches=hits)))
        self.assertIsNone(ps.check_hits(group, dict(affected_launches=[7, 4, 1])))
        self.assertTrue(ps.check_hits(group, dict(planned_launches=[7, 4, 1])))

    def test_all_or_nothing_submission(self):
        author = dict(kind="schedule", direction="joint_gather", action="propose",
                      source="def rewrite(gm):\n    return gm\n", observation="profile",
                      mechanism="hide", falsifier="slower")
        for hits, verdict, count in (([1], "approve", 0), ([1, 4, 7], "reject", 0),
                                     ([1, 4, 7], "approve", 1)):
            calls, trials = [], []
            def ask(role, **view):
                calls.append(role)
                if role == "reviewer":
                    self.assertEqual(view["joint_strategy"]["positions"], [1, 4, 7])
                    return dict(verdict=verdict, reason="review")
                if view["task"] == "plan":
                    self.assertIn("parallel_strategies", view)
                    return self.plan
                return author

            def call(name, args):
                if name == "replay_schedule":
                    return dict(replay=dict(available=True, valid=True, affected_launches=hits))
                if name == "inspect":
                    return dict(next_action="trial")
                self.assertEqual(name, "trial")
                trials.append(args)

            state = dict(next_action="trial", analysis_parent="parent", history=[], context_id="context")
            subject = Controller(SimpleNamespace(), SimpleNamespace(call=call), dict(rejections=[]), DEFAULT)
            subject.ask, subject.call = ask, call
            subject.planning_evidence = lambda status: (dict(overlap_goal=True), self.index, None)
            subject.developer_evidence = lambda status, ev, plan, query, graph: ev.update(plan=plan) or []
            subject.graph = lambda **kw: dict(items=[{}])
            with patch("graph_rsi.controller.window_index.neighborhood",
                       return_value=dict(site=self.index["sites"][0])):
                subject.propose(state)
            self.assertEqual(calls, ["lead", "lead", "reviewer"])
            self.assertEqual(len(trials), count)
            if count:
                self.assertEqual(trials[0]["overlap_anchor"], "ag_0")
                self.assertNotIn("joint_strategy", trials[0])
                self.assertEqual(subject.strategy_runs[0]["positions"], [1, 4, 7])

    def test_native_scope_is_not_authority_for_autonomous_mode(self):
        for site in self.index["sites"]:
            site.update(kind="fsdp_reduce_scatter", advance_compute=0)
        option = dict(mode="grad_ready", budget_mib=256, depth=1, sites=2, launch=4, launches=[1, 4])
        self.index.update(capabilities=dict(options=[option]))
        menu, bindings = ps.catalog(self.index, False)
        plan = dict(self.plan, strategy_group="grad_ready_256_1")
        group = ps.select(self.index, menu, bindings, plan)
        ps.check_source(group, dict(kind="rewrite", source=group["request_form"]))
        with self.assertRaises(ValueError):
            ps.check_source(group, dict(kind="rewrite", source=group["request_form"].replace("256", "64")))
        self.assertIsNone(ps.check_hits(group, dict(planned_launches=[4, 1])))
        self.assertTrue(ps.check_hits(group, dict(planned_launches=[4])))
        self.assertFalse(ps.catalog(self.index, True)[1])
        key = plan["strategy_group"]
        self.index["gradient_audits"] = {key: dict(members=[[1], [4]])}
        self.assertIn("rank_zero_audit", ps.select(self.index, menu, bindings, plan))
        self.index["gradient_audits"][key]["members"].pop()
        with self.assertRaises(ValueError):
            ps.select(self.index, menu, bindings, plan)
        self.index["gradient_audits"][key] = dict(blocked="unresolved alias")
        self.assertNotIn(key, ps.catalog(self.index, False)[1])
