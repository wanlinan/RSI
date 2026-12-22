"""Queries are restricted to the public summary. No remote or torch dependency."""
import copy
import json
import unittest

from graph_rsi.tools.profiler.query import compare, run


def _summary():
    return dict(
        private=dict(secret="private"),
        communication=dict(available=True, rank=0, step_count=2, op_step_count=10,
                           steps=[dict(step=9, comm_us=100, exposed_us=80, overlap_us=20),
                                  dict(step=10, comm_us=20, exposed_us=10, overlap_us=10)],
                           by_op=[dict(step=9, op="allgather", exposed_us=64, calls=3),
                                  dict(step=10, op="allgather", exposed_us=10, calls=3),
                                  dict(step=9, op="reducescatter", exposed_us=16, calls=1)]),
        step_breakdown=dict(available=True, rank=0, step_count=2,
                            steps=[dict(step=9, stage_us=500, exposed_us=80, free_us=None),
                                   dict(step=10, stage_us=100, exposed_us=10, free_us=10)]),
        fx_dependency=dict(available=True, by_type=dict(fsdp_all_gather=dict(launches=100))),
        rank_imbalance=dict(available=False, reason="single_rank"),
        kernel_hardware=dict(available=True, hot=[dict(op="A", counters={"cube_utilization(%)": 4}),
                                                  dict(op="B", counters={})]))


class QueryTest(unittest.TestCase):
    def test_filter_sort_project_limit_and_input_preservation(self):
        source = _summary()
        result = run(source, json.dumps(dict(path="communication.by_op", where={"step": 9, "calls": {"gt": 0}},
                                             sort="-exposed_us", select=["op", "calls"], limit=1)))
        self.assertEqual(result["rows"], [dict(op="allgather", calls=3)])
        self.assertEqual((result["visible"], result["matched"], result["source_total"]), (3, 2, 10))
        self.assertTrue(result["has_more"])
        self.assertEqual(source, _summary())

    def test_grouped_means_count_and_nested_fields(self):
        result = run(_summary(), '{"path":"communication.by_op","group_by":"op","agg":"mean",'
                                 '"field":"exposed_us","sort":"-value"}')
        self.assertEqual(result["rows"], [dict(op="allgather", samples=2, value=37),
                                         dict(op="reducescatter", samples=1, value=16)])
        count = run(_summary(), '{"path":"communication.by_op","agg":"count","where":{"step":9}}')
        self.assertEqual(count["rows"], [dict(value=2, samples=2)])
        hot = run(_summary(), '{"path":"kernel_hardware.hot","agg":"sum","field":"counters.cube_utilization(%)"}')
        self.assertEqual(hot["rows"], [dict(value=4, samples=1)])
        fx = run(_summary(), '{"path":"fx_dependency.by_type","sort":"-launches"}')
        self.assertEqual(fx["rows"], [dict(key="fsdp_all_gather", launches=100)])

    def test_missing_timeline_does_not_hide_hccl(self):
        source = _summary()
        self.assertEqual(run(source, '{"path":"rank_imbalance.steps"}')["reason"], "single_rank")
        self.assertFalse(run(source, '{"path":"timeline.gaps"}')["available"])
        source["communication"] = dict(available=False, reason="no_timed_steps",
                                       hccl=dict(available=True, by_op=[dict(op="allgather")]))
        self.assertFalse(run(source, '{"path":"communication.by_op"}')["available"])
        self.assertEqual(run(source, '{"path":"communication.hccl.by_op"}')["rows"], [dict(op="allgather")])

    def test_reject_code_paths_ambiguous_queries_and_unbounded_results(self):
        for script in (None, "x" * 2049, "[]" * 2, '{"path":"communication","path":"timeline"}',
                       "[" * 1024 + "]" * 1024, "import os", '{"path":"private"}',
                       '{"path":"communication.by_op","where":{"step":NaN}}'):
            with self.subTest(script=str(script)[:30]), self.assertRaises(ValueError):
                run(_summary(), script)
        for extra in (dict(path="communication.__class__"), dict(path="../secret"), dict(eval="x"),
                      dict(limit=True), dict(limit=21), dict(select="step"), dict(select=["step"] * 13),
                      dict(where={"step": {"lt": 2, "gt": 0}}), dict(sort={}), dict(sort="xyz"),
                      dict(field="calls"), dict(agg="eval"), dict(agg="sum", field="op"), dict(group_by="op"),
                      dict(agg="count", field="op"), dict(agg="count", group_by="missing")):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                run(_summary(), json.dumps(dict({"path": "communication.by_op"}, **extra)))
        source = _summary()
        for data in ([{}] * 257, [dict(text="x" * 8200)]):
            source["communication"]["by_op"] = data
            with self.assertRaises(ValueError):
                run(source, '{"path":"communication.by_op"}')

    def test_comparison_matches_ids_and_recomputes_pooled_rates(self):
        ref = _summary()
        cur = copy.deepcopy(ref)
        cur["communication"]["steps"].reverse()
        cur["communication"]["steps"][1].update(overlap_us=80, exposed_us=20)
        cur["step_breakdown"]["steps"][0].update(exposed_us=20)
        result = compare(cur, ref)
        self.assertTrue(result["available"])
        comm = result["communication"]
        self.assertEqual(comm["steps"], [9, 10])
        self.assertTrue(comm["complete"])
        self.assertEqual(comm["reference"]["overlap_pct"], 25)
        self.assertEqual(comm["delta"]["overlap_pp"], 50)
        self.assertEqual(comm["delta"]["exposed_us"], -30)
        trace = result["step_breakdown"]
        self.assertEqual(trace["delta"]["exposed_stage_pp"], -10)
        self.assertNotIn("free_us", trace["delta"])

    def test_no_implicit_zero_when_profile_is_unavailable(self):
        self.assertFalse(compare({}, _summary())["available"])
        cur = _summary()
        cur["communication"]["rank"] = 1
        cur["step_breakdown"]["steps"][0]["step"] = 11
        result = compare(cur, _summary())
        self.assertFalse(result["communication"]["available"])
        self.assertFalse(result["step_breakdown"]["complete"])
        self.assertEqual(result["step_breakdown"]["steps"], [10])
        cur["step_breakdown"]["steps"][1]["step"] = 12
        self.assertFalse(compare(cur, _summary())["available"])

    def test_op_comparison_uses_only_visible_step_op_pairs(self):
        cur = _summary()
        ops = cur["communication"]["by_op"]
        ops[0]["exposed_us"] = 20
        ops[1]["step"] = 11
        ops[2]["op"] = "allreduce"
        delta, = compare(cur, _summary())["communication"]["by_op"]
        self.assertEqual(delta, dict(op="allgather", steps=[9], delta=dict(exposed_us=-44, calls=0)))
