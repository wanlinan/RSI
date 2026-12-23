"""Read-only controller diagnostics, including archived reports predating this tool."""
import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.experiment import critical_path
from graph_rsi.experiment.records import save

if __package__:
    from . import test_candidate_review as review, test_prof_cause
else:
    import test_candidate_review as review, test_prof_cause


class CriticalArchiveTest(TestCase):
    setUp = review.CandidateReviewTest.setUp
    call = review.CandidateReviewTest.call
    trial = review.CandidateReviewTest.trial
    rpc = review.CandidateReviewTest.rpc
    pending = review.CandidateReviewTest.pending
    evidence = review.CandidateReviewTest.evidence
    no_sample = False
    captures = 0

    def test_read_keeps_old_diagnosis_and_rechecks_hash(self):
        self.pending()
        self.assertFalse(critical_path.brief(self.out, self.key)["available"])
        self.evidence()
        ledger = self.out / "campaign.json"
        before = ledger.read_bytes()
        short = critical_path.brief(self.out, self.key)
        full = critical_path.read(self.out, self.key)
        self.assertEqual(before, ledger.read_bytes())
        self.assertTrue(short["diagnostic_only"])
        self.assertEqual(short["mean_delta_ms"], full["mean_delta_ms"])
        self.assertEqual(short["mean_delta_ms"]["overlap"], .01)
        self.assertIsNone(short["mean_delta_ms"]["wait"])
        self.assertIn("step_hccl_split_unavailable", full["signals"])
        self.assertEqual(self.captures, 1)
        save(self.out / ("prof-candidate-" + self.key + ".json"), {})
        with self.assertRaisesRegex(ValueError, "Changed candidate"):
            critical_path.read(self.out, self.key)

    def test_missing_profile_not_a_zero(self):
        self.no_sample = True
        self.pending()
        self.evidence()
        result = critical_path.read(self.out, self.key)
        self.assertFalse(result["available"])
        self.assertEqual(result["reason"], "profile_failed")


def capture():
    data = test_prof_cause.capture()
    im = data["rank_imbalance"]
    im["hccl_by_rank"] = []
    for rank, elapsed in [(2, .2), (7, .1)]:
        im["hccl_by_rank"].append(dict(rank=rank, by_op=[
            dict(op="allgather", calls=2, wait_ms=.02, transit_ms=.04, elapse_ms=elapsed)]))
    for step in im["steps"]:
        for row in step["by_rank"]:
            row.update(compute_us=160., free_us=row["stage_us"] - row["exposed_us"] - 160.)
    return data


class CriticalContrastTest(TestCase):
    def test_rank_flip_and_cross_group_lead(self):
        a = capture()
        b = deepcopy(a)
        im = b["rank_imbalance"]
        im["steps"][0]["by_rank"][1].update(stage_us=350, compute_us=200, free_us=120, overlap_us=20, exposed_us=30)
        im["steps"][0]["slowest_rank"] = 7
        im["hccl_by_rank"][0]["by_op"][0]["wait_ms"] = .03
        link = dict(group="44", ranks=[7, 0], same_group=False, rank_wait_us=33)
        row = dict(step=11, group="33", short_wait_rank=7, long_wait_rank=2, leading_short=link)
        sample = dict(after=dict(wait_causes=[row, row, dict(row, step=12, leading_short=dict(link, group="33"))]))
        info = critical_path._compare(sample, [a, b], (None, None))
        self.assertEqual(info["mean_delta_ms"]["wait"], .0025)
        self.assertEqual(info["mean_delta_ms"]["transit"], 0)
        self.assertIn("wait_up_without_more_transit", info["signals"])
        self.assertIn("more_overlap_and_more_compute_time", info["signals"])
        self.assertEqual(info["slowest"][0], dict(step=11, parent=2, candidate=7, max_stage_delta_ms=.05))
        self.assertEqual(len(info["possible_cross_group_links"]), 1)
        self.assertEqual(info["possible_cross_group_links"][0]["peer"], 7)
        json.dumps(info, allow_nan=False)

    def test_common_steps_only_and_truncated_collectives(self):
        a, b = capture(), capture()
        b["rank_imbalance"]["hccl_by_rank"][0]["by_op"][0]["elapse_ms"] = .15
        self.assertIsNone(critical_path._compare({}, [a, b])["mean_delta_ms"]["wait"])
        b = capture()
        b["rank_imbalance"]["steps"].pop()
        info = critical_path._compare({}, [a, b])
        self.assertEqual(info["rank_steps"], 2)
        self.assertIsNone(info["mean_delta_ms"]["wait"])
        self.assertIn("partial_steps_no_hccl_totals", info["signals"])
        b["rank_imbalance"]["steps"][0]["by_rank"][0]["rank"] = 7
        self.assertFalse(critical_path._compare({}, [a, b])["available"])

    def test_raw_hccl_only_when_split_matches_aggregate(self):
        with TemporaryDirectory() as td:
            raw = Path(td).resolve()
            folder = raw / "sampling" / "profile" / "rank_2" / "ASCEND_PROFILER_OUTPUT"
            folder.mkdir(parents=True)
            exports = {}
            for step, wait in ((11, .005), (12, .015)):
                item = {"Communication Time Info": {"Elapse Time(ms)": .1, "Transit Time(ms)": .02,
                                                   "Wait Time(ms)": wait}}
                exports[f"step{step}"] = dict(collective={"event": item, "Total Op Info": item})
            save(folder / "communication.json", exports)
            rows = {(step, 2): dict(overlap=.01, exposed=.09) for step in (11, 12)}
            critical_path._split(raw, 2, (11, 12), rows, dict(wait=.01, transit=.04))
            self.assertNotIn("wait", rows[11, 2])
            critical_path._split(raw, 2, (11, 12), rows, dict(wait=.02, transit=.04))
            self.assertEqual(rows[11, 2]["wait"], .005)
            self.assertEqual(rows[12, 2]["wait"], .015)
