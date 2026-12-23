"""Bind Lead-selected FX scope and check actual launch coverage before device allocation."""
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.tools.graph import parallel_strategy as ps

if __package__:
    from .test_ep_strategy import graph as ep_graph
else:
    from test_ep_strategy import graph as ep_graph


def graph(count=3):
    rows, sites = [], []
    for layer in range(count):
        start = len(rows)
        x, launch, wait = (f"{name}_{layer}" for name in ("mm", "reduce_scatter_tensor", "wait"))
        for name, op, barrier, inputs in (
            (x, "aten.mm.default", None, []),
            (launch, "_c10d_functional.reduce_scatter_tensor.default", "collective", [x]),
            (wait, "_c10d_functional.wait_tensor.default", "wait", [launch]),
        ):
            rows.append(dict(name=name, position=len(rows), op="call_function", target=op,
                             phase="backward", inputs=inputs, barrier=barrier))
        sites.append(dict(name=launch, launch=start+1, wait=start+2, kind="fsdp_reduce_scatter",
                          phase="backward", earliest_start=start, latest_wait=start+2,
                          advance_compute=1, delay_compute=0, output_bytes=4096))
    return dict(rows=rows, sites=sites)


def request(mode):
    return ("from graph_rsi.comm_pass import optimize_communication\n"
            f"def rewrite(gm):\n    optimize_communication(gm, mode='{mode}', budget_mib=256, depth=1)\n")


class LeadScopeTest(TestCase):
    def setUp(self):
        self.index = graph()
        self.first, self.mid, self.last = [s["name"] for s in self.index["sites"]]

    def test_computation_or_single_communication_without_menu(self):
        with patch.object(ps, "catalog", side_effect=AssertionError("unexpected catalog")):
            for scope in (dict(anchor="mm_0"), dict(anchor="mm_0", strategy_group="operator", member_names=[])):
                self.assertIsNone(ps.bind(self.index, True, scope))
            for scope in (dict(anchor=self.mid), dict(anchor=self.mid, strategy_group="", member_names=[])):
                group = ps.bind(self.index, True, scope)
                self.assertEqual(group["positions"], [4])
                self.assertIsNone(ps.check_hits(group, dict(affected_launches=[4])))
                for hits in ([], [4, 7], [4, 4], [1], [True]):
                    self.assertTrue(ps.check_hits(group, dict(affected_launches=hits)))

    def test_cross_layer_subset_and_large_unlisted_scope(self):
        with patch.object(ps, "catalog", side_effect=AssertionError("unexpected catalog")):
            scope = dict(anchor=self.last, member_names=[self.last, self.first])
            self.index["sites"][0]["kind"] = "another_family"
            group = ps.bind(self.index, False, scope)
            self.assertEqual(group["positions"], [1, 7])
            self.assertEqual(group["targets"], [self.first, self.last])
            self.assertEqual([s["name"] for s in group["windows"]], group["targets"])
            index = graph(86)
            names = [s["name"] for s in index["sites"]]
            group = ps.bind(index, True, dict(anchor=names[60], strategy_group="custom", member_names=names))
            hits = [s["launch"] for s in index["sites"]]
            self.assertIsNone(ps.check_hits(group, dict(affected_launches=hits[::-1])))
            for actual in (hits[1:], hits + [999], [True] + hits[1:], [hits[1]] + hits[1:]):
                self.assertTrue(ps.check_hits(group, dict(affected_launches=actual)))
            self.assertTrue(ps.check_hits(group, dict(planned_launches=hits)))
            self.assertTrue(ps.check_hits(group, dict(affected_launches=hits, planned_launches=[1])))

    def test_invalid_scope_alias_and_missing_members(self):
        for scope in (
            {}, dict(anchor=""), dict(anchor="?"), dict(anchor="wait_1"), dict(anchor="reduce_scatter"),
            dict(anchor=self.first, positions=[1]), dict(anchor=self.mid, strategy_group="operator"),
            dict(anchor="mm_0", strategy_group="custom"), dict(anchor="mm_0", member_names=[self.mid]),
            dict(anchor=self.mid, member_names=[self.first, self.last]),
            dict(anchor=self.mid, member_names=[self.mid, self.mid]),
            dict(anchor=self.mid, member_names=[self.mid, "absent"]),
            dict(anchor=self.mid, member_names=[self.mid, "mm_1"]),
            dict(anchor=self.mid, member_names=[self.mid, 4]), dict(anchor=self.mid, member_names=self.mid),
            dict(anchor=self.mid, strategy_group="family_1", member_names=[self.mid]),
        ):
            with self.subTest(scope=scope), self.assertRaises(ValueError):
                ps.bind(self.index, False, scope)
        for changes in (dict(name="alias"), dict(launch=4), {}):
            index = graph()
            index["sites"].append(dict(index["sites"][0], **changes))
            with self.assertRaises(ValueError):
                ps.bind(index, False, dict(anchor=self.first))
        self.index["rows"][1]["name"] = self.mid
        for anchor in (self.first, self.mid):
            with self.assertRaises(ValueError):
                ps.bind(self.index, False, dict(anchor=anchor))
        for pos, replacement in ((0, 2), (1, True), (1, -1)):
            index = graph()
            row = index["rows"][pos]
            row["position"] = replacement
            with self.assertRaises(ValueError):
                ps.bind(index, False, dict(anchor=row["name"]))

    def test_named_group_and_audited_native_mode(self):
        group = ps.bind(self.index, True, dict(anchor=self.mid, strategy_group="family_1"))
        self.assertEqual(group["positions"], [1, 4, 7])
        key = "grad_ready_256_1"
        scope = dict(anchor=self.first, strategy_group=key)
        option = dict(mode="grad_ready", budget_mib=256, depth=1, sites=2, launch=1, launches=[1, 4])
        self.index["capabilities"] = dict(options=[option])
        audit = dict(members=[[1, self.first], [4, self.mid]])
        self.index["gradient_audits"] = {key: audit}
        group = ps.bind(self.index, False, scope)
        self.assertEqual(group["rank_zero_audit"], audit)
        ps.check_source(group, dict(kind="rewrite", source=request("grad_ready")))
        with self.assertRaises(ValueError):
            ps.check_source(group, dict(kind="rewrite", source=request("grad_ready").replace("=1)", "=2)")))
        self.assertIsNone(ps.check_hits(group, dict(planned_launches=[4, 1])))
        self.assertTrue(ps.check_hits(group, dict(affected_launches=[1, 4])))
        with self.assertRaises(ValueError):
            ps.bind(self.index, True, scope)
        for invalid in (dict(blocked="alias"), dict(members=[[1]]), dict(members=[[1], [4, self.last]])):
            self.index["gradient_audits"][key] = invalid
            with self.assertRaises(ValueError):
                ps.bind(self.index, False, scope)

    def test_literal_native_schedules_need_exact_hits_and_non_autonomous_mode(self):
        scope = dict(anchor=self.first)
        for mode in ("prefetch", "cross_layer", "async_wait", "bucket_ag", "bucket_rs", "grad_ready"):
            author = dict(kind="schedule", source=request(mode))
            with self.assertRaises(ValueError):
                ps.check_source(ps.bind(self.index, True, scope), author)
            group = ps.bind(self.index, False, scope)
            if mode in ("prefetch", "cross_layer", "async_wait"):
                ps.check_source(group, author)
                self.assertTrue(ps.check_hits(group, dict(affected_launches=[1, 4])))
            else:
                with self.assertRaises(ValueError):
                    ps.check_source(group, author)

    def test_ep_checks_also_apply_to_custom_and_single_launch(self):
        index = ep_graph()  # The older projection stores target on the FX row only.
        scope = dict(anchor="dispatch1", member_names=["combine0", "dispatch1"])
        named = dict(anchor="dispatch1", strategy_group="ep_chunk_overlap")
        self.assertEqual(ps.bind(index, True, named)["positions"], ps.bind(index, True, scope)["positions"])
        with self.assertRaises(ValueError):
            ps.bind(index, True, dict(anchor="embedding"))
        next(r for r in index["rows"] if r["name"] == "join")["inputs"].reverse()
        for stale in (scope, named, dict(anchor="dispatch1")):
            with self.assertRaises(ValueError):
                ps.bind(index, True, stale)
