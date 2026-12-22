"""Acceptance checks with tiny synthetic measurements. No model runtime needed."""
import json
import unittest

from graph_rsi.experiment.judge import MIB, MemoryViolation, evaluate, memory_check


RULES = dict(world_size=2, steps=4, warmup=1, tp_size=2, atol=1e-5, rtol=1e-4,
             memory_slack=.03, memory_mib=1024)
BASE = dict(aclgraph_mode="off", prefetch=False)
PASS = dict(aclgraph_mode="off", prefetch=True)
STATIC = dict(aclgraph_mode="static", prefetch=True)


def records(spec):
    ranks = []
    static = spec["aclgraph_mode"] == "static"
    for rank, times in enumerate(((900, 15, 24, 19), (780, 26, 20, 17))):
        steps = []
        for step, ms in enumerate(times, 1):
            peak = (1024 - step + rank) * MIB
            steps.append(dict(step=step, ms=ms, peak_bytes=peak, reserved_bytes=peak + 40 * MIB,
                              captures=1 if static and step == 1 else 0,
                              replays=2 if static and step > 1 else 0,
                              loss=2.0, grad_norm=.2, sample=[0.0, rank + step],
                              tokens=600, input_hash=f"{step:064x}"))
        ranks.append(dict(rank=rank, world_size=2, spec=spec.copy(), compile_ms=300 + rank,
                          sample_names=["local.weight"], steps=steps))
    return ranks


def memory(a, b, c, d):
    return dict(allocated=[a * MIB, b * MIB], reserved=[c * MIB, d * MIB])


class MeasurementTests(unittest.TestCase):
    def test_each_pass_can_change_graph_but_not_training(self):
        ref = records(BASE)
        for spec in (BASE, PASS, STATIC):
            with self.subTest(spec=spec):
                result = evaluate(records(spec), spec, RULES, ref)
                json.dumps(result, allow_nan=False)
                self.assertEqual(result["step_ms"], 24)
                self.assertEqual(result["total_ms"], 969)
                self.assertEqual(result["compile_ms"], 301)
                self.assertAlmostEqual(result["tokens_per_s"], 1800 * 1000 / 69)
                self.assertEqual(result["allocated"], [1023 * MIB, 1024 * MIB])
                self.assertEqual(result["reserved"], [1063 * MIB, 1064 * MIB])

    def test_quality_compares_each_rank_and_step(self):
        for i in (0, 1, 3):
            for key, value in (("loss", 2.001), ("sample", [.01, 2]), ("grad_norm", 10.0),
                               ("tokens", 599), ("input_hash", "b" * 64), ("sample", [0.0])):
                rows = records(PASS)
                rows[1]["steps"][i][key] = value
                with self.subTest(i=i, key=key), self.assertRaisesRegex(ValueError, f"rank 1 step {i + 1}"):
                    evaluate(rows, PASS, RULES, records(BASE))
        rows = records(PASS)
        rows[0]["steps"][2].update(loss=2.0002, sample=[RULES["atol"], 3.])
        result = evaluate(rows, PASS, RULES, records(BASE))
        self.assertAlmostEqual(result["max_error"]["loss"], .0002)
        self.assertEqual(result["max_error"]["sample"], RULES["atol"])

    def test_missing_or_invalid_baseline_measurement(self):
        for key, value in (("step", True), ("step", 10), ("ms", 0), ("ms", float("inf")),
                           ("loss", float("nan")), ("grad_norm", "0"), ("sample", []),
                           ("sample", [float("inf")]), ("tokens", True), ("input_hash", "bad"),
                           ("peak_bytes", 0), ("reserved_bytes", 1), ("replays", False)):
            rows = records(BASE)
            rows[0]["steps"][0][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                evaluate(rows, BASE, RULES)
        ref = records(BASE)
        del ref[1]["steps"][2]["loss"]
        with self.assertRaisesRegex(ValueError, "loss"):
            evaluate(records(PASS), PASS, RULES, ref)

    def test_rank_topology_and_actual_spec(self):
        for key, wrong in (("rank", 0), ("world_size", 3), ("compile_ms", -1), ("mode", "static"),
                           ("sample_names", ["different"]), ("spec", BASE), ("steps", []),
                           ("spec", dict(PASS, prefetch=1))):
            rows = records(PASS)
            rows[1][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                evaluate(rows, PASS, RULES, records(BASE))
        for damaged in ([], records(BASE)[:1], [None, None]):
            with self.assertRaises(ValueError):
                evaluate(damaged, BASE, RULES)
        for changes in ({"steps": True}, {"warmup": -1}, {"warmup": 4}, {"tp_size": 3},
                        {"atol": -1}, {"rtol": float("nan")}, {"world_size": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                evaluate(records(BASE), BASE, {**RULES, **changes})

    def test_replay_checks_depend_on_actual_mode(self):
        for spec, key, count in ((STATIC, "captures", 1), (STATIC, "replays", 0),
                                 (PASS, "replays", 1), (PASS, "captures", 1)):
            rows = records(spec)
            rows[1]["steps"][-1][key] = count
            with self.subTest(key=key, spec=spec), self.assertRaises(ValueError):
                evaluate(rows, spec, RULES, records(BASE))


class MemoryTests(unittest.TestCase):
    def setUp(self):
        self.baselines = [memory(900, 41000, 2100, 51000), memory(1100, 39000, 1900, 49000)]

    def test_medians_and_inclusive_caps(self):
        measured = memory(1030, 41024, 2060, 51024)
        result = memory_check(measured, self.baselines, RULES)
        self.assertEqual(result, dict(allocated_growth=.03, reserved_growth=.03, max_extra_mib=1024))

    def test_one_byte_over_either_cap_fails_even_on_smallest_rank(self):
        for key in ("allocated", "reserved"):
            for rank in (0, 1):
                measured = memory(1030, 41024, 2060, 51024)
                measured[key][rank] += 1
                with self.subTest(key=key, rank=rank), self.assertRaisesRegex(
                        MemoryViolation, f"rank {rank} {key}"):
                    memory_check(measured, self.baselines, RULES)

    def test_malformed_baseline_and_configuration(self):
        for broken in ([], [{}], [memory(1, 2, 3, 1)], [memory(0, 2, 3, 4)],
                       [dict(allocated=[1], reserved=[2])]):
            with self.subTest(broken=broken), self.assertRaises(ValueError):
                memory_check(self.baselines[0], broken, RULES)
        for slack in (-1, float("inf"), True, "0"):
            with self.assertRaises(ValueError):
                memory_check(self.baselines[0], self.baselines, dict(RULES, memory_slack=slack))


if __name__ == "__main__":
    unittest.main()
