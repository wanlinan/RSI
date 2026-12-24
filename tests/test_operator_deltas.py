"""Small, receipt-bound eight-rank profiles. No accelerator or torch imports."""
import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from graph_rsi.experiment import operator_deltas as ops
from graph_rsi.experiment.records import save


class OperatorDeltasTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name).resolve()
        validator = patch.object(ops.lead_prof.transport, "_validate", return_value=str(self.out))
        validator.start()
        self.addCleanup(validator.stop)
        parent = dict(id="t01-00000001", stage="profile", decision="ok", sha256="")
        digest = "a" * 64
        sample = dict(available=True, sha256=digest, parent_sha256="", profile_memory=True)
        trial = dict(id="t02-00000002", stage="preflight", sha256=digest, parent="",
                     metrics=dict(candidate_profile=sample))
        self.key = trial["id"]
        save(self.out / "mission.json", dict(device=dict(executor="local", devices="8,9,10,11,12,13,14,15"),
                                              profile_candidates=True, profile_memory=True))
        save(self.out / "campaign.json", dict(events=[parent, trial]))
        for event in (parent, trial):
            save(self.out / (event["id"] + ".json"), event)
        self.files = {}
        for side, root in enumerate(("profile", "candidate-profiles/" + digest + "/profile-pass")):
            for rank in range(8):
                out = self.out / "job" / root / "sampling" / "profile" / f"rank_{rank}" / "ASCEND_PROFILER_OUTPUT"
                out.mkdir(parents=True)
                device = rank + 8
                (out / "step_trace_time.csv").write_text(
                    f"Device_id,Step,Stage\n{device},9,2000\n{device},10,2000\n", encoding="utf8")
                self.files[side, rank] = out / "kernel_details.csv"
                with self.files[side, rank].open("w", encoding="utf8", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(ops._FIELDS)
                    for step in (9, 10):
                        dtype = "DT_BF16;INT32;INT64" if side else "DT_BF16;INT64;INT64"
                        for duration in (100, (7 - rank if side else rank) * 100 + step):
                            writer.writerow([step, device, "AI_CORE", "GatherV3", '"1152,512;131072;1"', dtype, duration])

    def compare(self):
        return ops.compare(self.out, self.key)

    def replace(self, old, new):
        path = self.files[1, 7]
        text = path.read_text(encoding="utf8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new, 1), encoding="utf8")

    def test_separate_kernel_peak_and_mean_each_step(self):
        result = self.compare()
        self.assertTrue(result["diagnostic_only"])
        self.assertEqual(result["parent_profile"], "t01-00000001")
        row, = result["rows"]
        self.assertEqual((row["op"], row["shape"]), ("GatherV3", "1152,512;131072;1"))
        self.assertEqual(row["candidate_dtype"], "DT_BF16;INT32;INT64")
        first, second = row["steps"]
        self.assertEqual(first["calls_per_rank"], 2)
        self.assertEqual(first["parent"], dict(mean_ms=.459, max_ms=.809, max_rank=7))
        self.assertEqual(first["candidate"], dict(mean_ms=.459, max_ms=.809, max_rank=0))
        self.assertEqual(second["candidate"]["mean_ms"], .46)
        self.assertEqual(second["delta_mean_ms"], 0)

    def test_prioritize_dtype_change_and_bound_output(self):
        for (side, rank), path in self.files.items():
            with path.open("a", encoding="utf8", newline="") as f:
                for op in ("Add", "Sub", "Div", "Mul", "do not disclose", "BadDtype"):
                    for step in (9, 10):
                        dtype = "PRIVATE" if op == "BadDtype" else "FLOAT"
                        csv.writer(f).writerow([step, rank + 8, "AI_CORE", op, 1, dtype, 1000 + 8000 * side])
        result = self.compare()
        self.assertEqual(len(result["rows"]), 3)
        self.assertEqual(result["rows"][0]["op"], "GatherV3")
        self.assertEqual(result["rows"][1]["steps"][0]["delta_max_ms"], 8)
        self.assertNotIn("PRIVATE", json.dumps(result))
        self.assertNotIn("disclose", json.dumps(result))

    def test_separate_same_shape_scalar_mask_by_dtype_and_show_substitution(self):
        shape = "1,256,512;1,256,512;"
        for (side, rank), path in self.files.items():
            with path.open("a", encoding="utf8", newline="") as f:
                for step in (9, 10):
                    def emit(op, dtype, us):
                        csv.writer(f).writerow([step, rank + 8, "AI_CORE", op, shape, dtype, us])
                    emit("MaskedFill", "INT64;BOOL;INT64", 8800)
                    if side:
                        emit("SelectV2", "BOOL;FLOAT;FLOAT", 436)
                    else:
                        emit("MaskedFill", "FLOAT;BOOL;FLOAT", 393)
        result = self.compare()
        row, = [r for r in result["rows"] if r["op"] == "MaskedFill"]
        self.assertEqual(row["parent_dtype"], "INT64;BOOL;INT64")
        self.assertEqual(row["steps"][0]["parent"]["mean_ms"], 8.8)
        before, = result["changes"]["parent_only"]
        after, = result["changes"]["candidate_only"]
        self.assertEqual((before["shape"], before["dtype"]), (shape, "FLOAT;BOOL;FLOAT"))
        self.assertEqual(before["steps"][0]["mean_ms"], .393)
        self.assertEqual((after["op"], after["steps"][1]["mean_ms"]), ("SelectV2", .436))
        self.replace("SelectV2", "OtherOp")
        self.assertFalse(self.compare()["changes"]["candidate_only"])
        self.replace("INT64;BOOL;INT64", "BAD;BOOL;INT64")
        self.assertFalse(self.compare()["changes"]["parent_only"])

    def test_stable_count_changes_are_totals_not_one_to_one_pairs(self):
        for (side, rank), path in self.files.items():
            with path.open("a", encoding="utf8", newline="") as f:
                for step in (9, 10):
                    for _ in range(2 if side else 8):
                        csv.writer(f).writerow([step, rank + 8, "AI_CORE", "Range", "1;1;1",
                                                "INT64;INT64;INT64", 150 if side else 100])
        result = self.compare()
        self.assertEqual([r["op"] for r in result["rows"]], ["GatherV3"])
        summary = result["changes"]["count_changes"]
        self.assertEqual((summary["steps"], summary["signatures"], summary["delta_ms"]), ([9, 10], 1, -.5))
        row, = summary["largest"]
        self.assertEqual((row["op"], row["parent_calls"], row["candidate_calls"]), ("Range", 8, 2))
        self.assertEqual((row["parent_ms"], row["candidate_ms"]), (.8, .3))
        self.replace("Range", "OtherType")
        self.assertNotIn("count_changes", self.compare()["changes"])

    def test_count_changes_cannot_explain_a_type_change(self):
        for rank in range(8):
            with self.files[1, rank].open("a", encoding="utf8", newline="") as f:
                for step in (9, 10):
                    csv.writer(f).writerow([step, rank + 8, "AI_CORE", "GatherV3", "1152,512;131072;1",
                                            "DT_BF16;INT32;INT64", 100])
        self.assertFalse(self.compare()["available"])

    def test_unmatched_counts_or_mixed_dtype_are_not_paired(self):
        for old, new in (("GatherV3", "OtherType"), ("INT32", "INT64")):
            with self.subTest(old=old):
                self.replace(old, new)
                self.assertFalse(self.compare()["available"])
                self.replace(new, old)

    def test_invalid_measurements_or_missing_rank_are_optional(self):
        for bad in ("nan", "inf", "-2", "unexpected_csv_content"):
            self.replace(",100\n", "," + bad + "\n")
            result = self.compare()
            self.assertFalse(result["available"])
            self.assertNotIn(bad, json.dumps(result))
            self.replace("," + bad + "\n", ",100\n")
        self.files[1, 7].unlink()
        self.assertFalse(self.compare()["available"])

    def test_only_complete_bound_steps(self):
        trace = self.files[1, 7].parent / "step_trace_time.csv"
        trace.write_text("Device_id,Step,Stage\n15,10,2000\n", encoding="utf8")
        self.assertEqual([x["step"] for x in self.compare()["rows"][0]["steps"]], [10])
        self.replace("10,15,", "10,14,")
        self.assertFalse(self.compare()["available"])

    def test_incomplete_input_dtype_list_cannot_match(self):
        for path in self.files.values():
            text = path.read_text(encoding="utf8")
            path.write_text(text.replace("DT_BF16;", ""), encoding="utf8")
        self.assertFalse(self.compare()["available"])

    def test_wrong_or_changed_receipt(self):
        self.assertFalse(ops.compare(self.out, "t03-00000003")["available"])
        save(self.out / (self.key + ".json"), {})
        self.assertFalse(self.compare()["available"])
