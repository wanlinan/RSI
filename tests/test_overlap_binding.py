"""Verify structured role input, actual replay hits, and matched target decisions."""
from copy import deepcopy
from unittest import TestCase

from graph_rsi.experiment import candidate_review
from graph_rsi.agents import server
from graph_rsi.tools.graph import overlap


def report(value, sites=None):
    row = dict(sites=sites or ["ag1", "ag2"], calls=4, total_ms=1.1, exposed_ms=value,
               phase="forward", op="allgather", ambiguous_size=True, family="mlp.shared_experts.down_proj")
    return dict(target_overlap=dict(available=True, degree=4, repeats=2, rank_steps=16, steps=[9, 10],
                                    phases=[{k: v for k, v in row.items() if k not in ("family", "sites")}],
                                    records=[row]))


class OverlapTests(TestCase):
    def setUp(self):
        self.plan = dict(overlap_anchor="ag2", overlap_purpose="probe")

    def compare(self, after, before=None):
        return overlap.compare(before or report(.784914), after, self.plan, [9, 10])

    def test_probe_or_improve_only_with_new_evidence(self):
        old, new = (server.catalog("lead", dict(v, mode="npu", task="plan"))[-1]["inputSchema"] for v in
                    ({}, dict(overlap_goal=dict(required_ms=7.64))))
        self.assertEqual(new["properties"]["developer"]["enum"], ["lead", "stop"])
        self.assertNotIn("purpose", old["properties"])
        self.assertIn("purpose", new["required"])
        self.assertEqual(new["properties"]["purpose"]["enum"], ["improve", "probe"])

    def test_unchanged_target_even_if_other_launch_was_moved(self):
        index = dict(sites=[dict(name="rs", launch=5), dict(name="ag", launch=21)])
        self.assertEqual(overlap.validate_hit(index, "rs", dict(affected_launches=[21]))["reason"],
                         "target_not_hit")
        self.assertIsNone(overlap.validate_hit(index, "ag", dict(affected_launches=[21])))
        self.assertIsNone(overlap.validate_hit(index, "rs", dict(planned_launches=[5, 9])))
        self.assertTrue(overlap.validate_hit(index, "ag", dict(examples=[dict(old=21)])))

    def test_saturation_prohibits_repeated_distance_tuning(self):
        comparison = self.compare(report(.001014, ["renamed1", "renamed2"]))
        self.assertTrue(comparison["local_saturation"])
        self.assertTrue(comparison["ambiguous_size"])
        self.assertEqual(comparison["exposed_ms"]["delta"], -.7839)
        doc = dict(available=True, decision="discard", target_comparison=comparison)
        self.assertNotIn("refine", candidate_review.options(doc))
        self.assertIn("promote", candidate_review.options(dict(doc, decision="keep")))

    def test_no_false_saturation_from_absent_or_ambiguous_targets(self):
        a = report(0)
        for k, v in [("rank_steps", 8), ("degree", 2), ("steps", [8, 9]), ("available", False),
                     ("repeats", 1), ("records", []), ("records", a["target_overlap"]["records"] * 2)]:
            b = deepcopy(a)
            b["target_overlap"][k] = v
            result = self.compare(b)
            self.assertFalse(result["available"], (k, v))
            self.assertNotIn("local_saturation", result)
        self.assertFalse(self.compare(report(.01, ["only_one"]))["available"])
        self.assertFalse(self.compare(report(None))["available"])
        self.assertFalse(self.compare(report(.2))["local_saturation"])
        self.assertIsNone(overlap.compare(a, a, {}, [9, 10]))

    def test_multiple_families_expose_regression_despite_saturated_anchor(self):
        a, b = report(.8), report(.001)
        for r, count, cost in [(a, 9, .1), (b, 1, .4)]:
            records = r["target_overlap"]["records"]
            records[0].update(op="reducescatter", phase="backward", ambiguous_size=False)
            records.append(dict(records[0], family="other", sites=["b"], exposed_ms=cost))
            records.append(dict(records[0], family="ambiguous", sites=["c"], exposed_ms=2 * cost,
                                ambiguous_size=True))
            r["fx_dependency"] = dict(by_type=dict(fsdp_reduce_scatter=dict(
                immediate_wait=count, launches=9, paired=9)))
        comparison = self.compare(b, a)
        self.assertTrue(comparison["local_saturation"])
        self.assertTrue(comparison["other_targets_active"])
        self.assertEqual(comparison["family_delta_ms"]["paired"], 2)
        self.assertEqual(comparison["family_delta_ms"]["higher"][0]["exposed_ms"], .3)
        doc = dict(available=True, decision="discard", target_comparison=comparison)
        self.assertIn("refine", candidate_review.options(doc))
        doc.update(timed=dict(candidate=dict(reason="memory_limit")))
        self.assertNotIn("refine", candidate_review.options(doc))

    def test_unknown_gap_or_changed_repeats_has_no_phase_estimate(self):
        for update in (dict(available=False), dict(repeats=1)):
            b = report(.25)
            b["target_overlap"].update(update)
            self.assertNotIn("phases", self.compare(b))

    def test_mismatch_has_only_verified_phase_context(self):
        b = report(.25)
        b["target_overlap"].update(available=False, reason="mixed_groups_or_launch_order")
        comp = self.compare(b)
        self.assertFalse(comp["available"])
        self.assertEqual(comp["phases"][0]["exposed_ms"]["after"], .25)
        self.assertNotIn("exposed_ms", comp)
