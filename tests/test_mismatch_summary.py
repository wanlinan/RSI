"""Bounded, read-only feedback from the same comparator used by the NPU gate."""
import json
from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.backends.npu import job

from graph_rsi.experiment import judge


NAMES = ["model.embed_tokens.weight", "model.layers.22.self_attn.q_a_norm.weight", "lm_head.weight"]


class MismatchSummaryTest(TestCase):
    def setUp(self):
        self.contract = dict(judge.DEFAULT, steps=3, warmup=1)
        self.ref = [dict(rank=rank, world_size=8, spec=judge.baseline(), compile_ms=1.,
                         sample_names=NAMES.copy(), steps=[
                             dict(step=i, ms=30., tokens=8, input_hash="a" * 64, captures=0, replays=0,
                                  peak_bytes=100, reserved_bytes=120, loss=2., grad_norm=1., sample=[0.] * 12)
                             for i in range(1, 4)]) for rank in range(8)]
        self.rows = deepcopy(self.ref)

    def summary(self):
        return judge.mismatch_summary(self.rows, self.ref, self.contract)

    def test_failed_timing_is_diagnostic_only_and_requires_matching_receipt(self):
        self.rows[0]["steps"][0]["sample"][11] = 2e-5
        mismatch = dict(rank=0, step=1, field="sample", absolute_error=2e-5, tolerance=1e-5)
        def diagnose(note):
            with patch.object(job.verify, "request_contract", return_value=self.contract), \
                    patch.object(job.experiment, "records", side_effect=[self.rows, self.ref]), \
                    patch.object(job.experiment, "check_pass"), patch.object(job, "_audit"):
                return job.mismatch_diagnostic(Path("job"), "config", "b" * 64, "", note)
        item = diagnose(mismatch)
        self.assertTrue(item["diagnostic_only"])
        self.assertFalse(item["numerically_valid"])
        self.assertEqual(item["observed_ms"], 30.)
        self.assertNotIn("step_ms", item)
        self.assertNotIn("gain", item)
        self.assertIsNone(diagnose(dict(mismatch, step=2)))
        self.rows[7]["steps"][-1]["input_hash"] = "f" * 64
        self.assertIsNone(diagnose(mismatch))

    def test_earliest_per_rank_and_field_with_warmup(self):
        for rank, row in enumerate(self.rows):
            row["steps"][0]["sample"][5] = 2e-5
            row["steps"][0]["sample"][8] = 99.
            row["steps"][1].update(loss=3., grad_norm=1.)
            row["steps"][2].update(loss=4., grad_norm=2. + rank, sample=[9.] * 12)
        snapshot = deepcopy((self.rows, self.ref))
        result = self.summary()
        self.assertEqual(snapshot, (self.rows, self.ref))
        self.assertEqual(set(result), {"sample", "loss", "grad_norm"})
        for key, first in (("sample", 1), ("loss", 2), ("grad_norm", 3)):
            self.assertEqual([(r["rank"], r["step"]) for r in result[key]], [(r, first) for r in range(8)])
        self.assertEqual(result["sample"][7], dict(rank=7, step=1, absolute_error=2e-5, tolerance=1e-5,
                                                   sample_index=5, parameter=NAMES[1]))
        self.assertEqual(result["loss"][0], dict(rank=0, step=2, absolute_error=1., tolerance=1e-5 + 2e-4))
        with self.assertRaises(judge.NumericalMismatch) as exc:
            judge.evaluate(self.rows, judge.baseline(), self.contract, self.ref)
        self.assertEqual(exc.exception.detail, dict(rank=0, step=1, field="sample", absolute_error=2e-5,
                                                     tolerance=1e-5))
        self.assertEqual(len(exc.exception.trace), 40)

    def test_short_shard_or_untrusted_name_is_anonymous(self):
        for rank, names in enumerate((NAMES, ["model.layers.2.\nsecret.weight"], ["../../tmp/private"],
                                      ["model." + "x" * 135 + ".weight"], [NAMES[0], NAMES[0]], [NAMES[-1]])):
            for batch in (self.rows, self.ref):
                batch[rank]["sample_names"] = names
                batch[rank]["steps"][0]["sample"] = [0.] * (8 if rank == 4 else 3)
            self.rows[rank]["steps"][0]["sample"][2] = 1.
        items = self.summary()["sample"]
        self.assertEqual(len(items), 6)
        self.assertEqual([r.get("parameter") for r in items], [None] * 5 + [NAMES[-1]])
        self.assertNotIn("secret", json.dumps(items))
        self.assertNotIn("private", json.dumps(items))

    def test_malformed_or_unmatched_evidence(self):
        self.assertEqual(self.summary(), {})
        self.rows[1]["steps"][0]["sample"][0] = 1.
        self.rows[1]["sample_names"] = list(reversed(NAMES))
        self.assertEqual(self.summary(), {})
        self.rows[1]["sample_names"] = NAMES
        self.assertEqual(self.summary()["sample"][0]["parameter"], NAMES[0])
        self.ref[1]["rank"] = 2
        self.assertEqual(self.summary(), {})
        self.assertEqual(judge.mismatch_summary([], None, {}), {})

    def test_first_tolerance_boundary_and_sparse_ranks(self):
        self.rows[6]["steps"][0]["sample"][0] = self.contract["atol"]
        self.rows[6]["steps"][1]["sample"][9] = 1.
        self.rows[2]["steps"][2]["loss"] += .5
        result = self.summary()
        self.assertEqual(result["grad_norm"], [])
        self.assertEqual([(r["rank"], r["step"], r["parameter"]) for r in result["sample"]], [(6, 2, NAMES[2])])
        self.assertEqual([r["rank"] for r in result["loss"]], [2])
