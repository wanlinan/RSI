"""Disjoint evidence, ambiguous pairs and matched profiler diagnostics."""
from copy import deepcopy
import json
from unittest import TestCase

from graph_rsi.tools.profiler import cause as prof_cause, upstream as prof_upstream


def capture():
    # Rank 7 has a longer gap before the same collective and waits less.
    members = [
        dict(rank=2, gap_us=100, compute_us=80, other_comm_us=4, stream_wait_only_us=10,
             unexplained_us=6, wait_ms=.051, transit_ms=.01, host_launch_interval_us=10),
        dict(rank=7, gap_us=150, compute_us=82, other_comm_us=5, stream_wait_only_us=57,
             unexplained_us=6, wait_ms=.001, transit_ms=.01, host_launch_interval_us=11),
    ]
    row = dict(step=11, group="33", op="allgather", previous="allgather", path_rank=2, sequence=71,
               element_count=21, dtype_code=3, size=2, slot=1, group_signature="sig", members=members)
    upstream = dict(available=True, rows=[row])
    recurrent = dict(group="33", sequences=[71, 73], slot=1, size_verified=True, op="allgather",
                     min_wait_ranks=[7, 7], min_spread_ms=.049)
    waits = dict(available=True, common_steps=[11, 12], recurring=[recurrent])
    path = dict(available=True, basis="local", ranks=[2, 7], upstream=upstream,
                steps=[dict(rank=2, step=i, wait_exposed_us=40) for i in (11, 12)],
                by_op=[dict(rank=2, step=11, wait_exposed_us=30, op="allgather", calls=2)])
    ranks = [dict(rank=2, stage_us=300, exposed_us=90, overlap_us=10),
             dict(rank=7, stage_us=290, exposed_us=40, overlap_us=10)]
    imbalance = dict(available=True, ranks=[2, 7], rank_count=2, common_steps=2,
                     steps=[dict(step=i, slowest_rank=2, by_rank=deepcopy(ranks)) for i in (11, 12)])
    return dict(rank_imbalance=imbalance, communication_path=path, collective_wait=waits)


class CauseTest(TestCase):
    def test_partition_has_no_duplicate_charge_and_reports_missing_waits(self):
        parts = prof_upstream._partition(1000, 11000, [(0, 3000), (4000, 7000)], [(2000, 6000)],
                                         [(5000, 9000)])
        self.assertEqual(parts, dict(compute_us=5, other_comm_us=1, uncovered_us=4,
                                     stream_wait_only_us=2, unexplained_us=2))
        parts = prof_upstream._partition(0, 1000, [], [], None)
        self.assertEqual(parts["uncovered_us"], 1)
        self.assertIsNone(parts["stream_wait_only_us"])
        self.assertIsNone(parts["unexplained_us"])

    def test_same_pair_deltas_recurrence_and_counterexample(self):
        report = capture()
        row, = prof_cause.explain(report)["rows"]
        self.assertEqual(row["hypothesis"], "stream_wait_only_gap")
        self.assertEqual((row["short_wait_rank"], row["long_wait_rank"]), (7, 2))
        self.assertEqual((row["compute_delta_us"], row["noncompute_delta_us"]), (2, 48))
        self.assertEqual(row["host_launch_interval_delta_us"], 1)
        self.assertTrue(row["repeat"]["same_short_rank"])
        report["collective_wait"]["recurring"][0]["min_wait_ranks"][-1] = 2
        row, = prof_cause.explain(report)["rows"]
        self.assertIn("short_wait_rank_changes", row["counterevidence"])
        self.assertEqual(row["hypothesis"], "inconclusive")
        event = report["communication_path"]["upstream"]["rows"][0]
        event["members"][1]["wait_ms"] = .051
        row, = prof_cause.explain(report)["rows"]
        self.assertIsNone(row["short_wait_rank"])
        self.assertEqual(row["hypothesis"], "ambiguous_wait_extrema")
        event["members"].pop()
        self.assertFalse(prof_cause.explain(report)["available"])

    def test_pooled_overlap_and_path_relocation(self):
        a, b = capture(), capture()
        b["communication_path"]["upstream"]["rows"][0]["group"] = "999"
        step = b["rank_imbalance"]["steps"][0]
        step["by_rank"][1].update(stage_us=350, overlap_us=30)
        step["slowest_rank"] = 7
        b["communication_path"]["steps"][0].update(rank=7, wait_exposed_us=30)
        b["communication_path"]["by_op"][0].update(rank=7, wait_exposed_us=20)
        pair = prof_cause.compare(a, b)
        self.assertTrue(pair["complete"] and pair["path_complete"])
        self.assertAlmostEqual(pair["before"]["overlap_pct"], 100 * 20 / 150, places=5)
        self.assertAlmostEqual(pair["delta"]["overlap_pp"], 100 * (60 / 320 - 20 / 150), places=5)
        self.assertEqual(pair["delta"]["slowest_stage_us"], 25)
        self.assertEqual(pair["by_step"][0]["runner_up_gaps_us"], [10, 50])
        self.assertEqual(pair["delta"]["slowest_wait_exposed_us"], -5)
        self.assertIn("wait_down_but_slowest_stage_not_down", pair["signals"])
        self.assertIn("overlap_up_but_exposure_not_down", pair["signals"])
        self.assertIn("slowest_rank_changed", pair["signals"])
        self.assertEqual(pair["by_rank"][1]["delta"]["stage_us"], 30)
        self.assertEqual(pair["by_op"][0]["delta"]["wait_exposed_us"], -10)
        self.assertTrue(pair["matched_windows"][0]["same_pair"])
        json.dumps(pair, allow_nan=False)

    def test_pooled_trend_does_not_hide_wait_reversal_or_new_rank_pair(self):
        a, b = capture(), capture()
        b["communication_path"]["steps"][0]["wait_exposed_us"] = 50
        b["communication_path"]["steps"][1]["wait_exposed_us"] = 10
        b["communication_path"]["upstream"]["rows"][0]["members"][0]["wait_ms"] = .0005
        pair = prof_cause.compare(a, b)
        self.assertEqual(pair["delta"]["slowest_wait_exposed_us"], -10)
        self.assertIn("slowest_wait_exposed_direction_varies_by_step", pair["signals"])
        self.assertNotIn("slowest_stage_direction_varies_by_step", pair["signals"])
        self.assertIn("no_common_short_long_rank_pair", pair["signals"])
        self.assertIsNone(pair["matched_windows"][0]["gap_contrast_change_us"])

    def test_slowest_peer_stream_deltas_require_complete_observations(self):
        a, b = capture(), capture()
        for path in (a, b):
            for row in path["communication_path"]["steps"]:
                row["async_streams"] = dict(work_us=80, with_compute_us=7, notify_wait_us=48)
        b["communication_path"]["steps"][0]["async_streams"]["with_compute_us"] = 23
        d = prof_cause.compare(a, b)["delta"]
        self.assertEqual(d["slowest_comm_with_compute_us"], 8)
        self.assertEqual(d["slowest_comm_notify_wait_us"], 0)
        b["communication_path"]["steps"][1].pop("async_streams")
        self.assertIsNone(prof_cause.compare(a, b)["delta"]["slowest_comm_with_compute_us"])

    def test_missing_different_or_truncated_data(self):
        a, b = capture(), capture()
        b["communication_path"]["basis"] = "other"
        b["rank_imbalance"]["steps"].pop()
        b["rank_imbalance"]["steps"][0]["by_rank"][1]["overlap_us"] = None
        pair = prof_cause.compare(a, b)
        self.assertEqual(pair["steps"], [11])
        self.assertFalse(pair["complete"] or pair["path_complete"])
        self.assertIsNone(pair["delta"]["overlap_pp"])
        self.assertIsNone(pair["delta"]["slowest_wait_exposed_us"])
        self.assertEqual(pair["by_op"], [])
        b["rank_imbalance"]["steps"][0]["step"] = 99
        self.assertEqual(prof_cause.compare(a, b)["reason"], "no_common_steps")
        b["rank_imbalance"]["steps"][0]["by_rank"].pop()
        self.assertFalse(prof_cause.compare(a, b)["available"])
        self.assertFalse(prof_cause.compare({}, a)["available"])

    def test_reordered_or_duplicate_member_signature_invalidates_slot(self):
        event = dict(ranks=[2, 7], op="allgather", element_count=2, dtype_code=1)
        first = {(11, "a", 6): event, (11, "a", 7): event}
        self.assertEqual(prof_upstream._signatures(first, first)[11, "a", 7][1], 1)
        self.assertEqual(prof_upstream._signatures(first, {(11, "a", 7): event}), {})
        duplicate = dict(first)
        duplicate.update({(11, "b", 1): event, (11, "b", 2): event})
        self.assertEqual(prof_upstream._signatures(duplicate, duplicate), {})
        a, b = capture(), capture()
        b["communication_path"]["upstream"]["rows"][0]["group_signature"] = "changed"
        self.assertEqual(prof_cause.compare(a, b)["matched_windows"], [])
