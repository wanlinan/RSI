"""Read synthetic CSV exports from the same job layout as a local NPU campaign."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.agents import lead_raw
from graph_rsi.experiment.records import save


class LeadRawTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.out = root / "campaign"
        self.out.mkdir()
        device = dict(executor="local", recipe=str(root), host="test", container="test",
                      run="a" * 32, devices="0,1,2,3,4,5,6,7")
        self.spec = dict(device=device, profile_candidates=True)
        save(self.out / "mission.json", self.spec)
        self.job = root / ("lead-" + device["run"]) / "job"
        if os.name == "nt":  # The deployed worker and its recipe paths are Linux-only.
            validate = patch.object(lead_raw.transport, "_validate", return_value=str(self.job.parent))
            validate.start()
            self.addCleanup(validate.stop)
        self.events = []
        self.original = self.record("profile", "")
        self.folder = self.export(self.job / "profile")
        self.args = dict(sample="parent", rank=7, file="kernel_details.csv", script="{}")

    def record(self, stage, digest, **extra):
        key = f"t{len(self.events):02d}-adcdef12"
        event = dict(id=key, stage=stage, sha256=digest, decision="ok", **extra)
        save(self.out / (key + ".json"), event)
        self.events.append(event)
        save(self.out / "campaign.json", dict(events=self.events, pending=None))
        return key

    def export(self, root, name="MatMul"):
        folder = root / "sampling/profile/rank_7/run/ASCEND_PROFILER_OUTPUT"
        folder.mkdir(parents=True)
        (folder / "kernel_details.csv").write_text(
            f"Type,Duration(us),Start Time(us),Device_id\n{name},10,100,7\n{name},2,102,7\nAdd,3,103,7\n",
            encoding="utf-8-sig")
        return folder

    def run_query(self, **script):
        return lead_raw.query(self.out, "prof_csv_query", dict(self.args, script=json.dumps(script)))

    def test_rank_columns_top_rows_filter_and_aggregate(self):
        tools = lead_raw.catalog(self.out)
        self.assertEqual([t["name"] for t in tools], ["prof_csv_files", "prof_csv_query"])
        (self.folder / "empty.csv").write_text("")
        listing = lead_raw.query(self.out, "prof_csv_files", dict(sample="parent", rank=7))
        self.assertEqual(listing["analysis_id"], self.original)
        self.assertEqual(listing["invalid_headers"], ["empty.csv"])
        self.assertEqual(listing["files"], {"kernel_details.csv": ["Type", "Duration(us)", "Start Time(us)", "Device_id"]})
        data = self.run_query(sort="-Duration(us)", select=["Type", "Duration(us)"], limit=1)
        self.assertEqual(data["rows"], [{"Type": "MatMul", "Duration(us)": "10"}])
        self.assertTrue(data["has_more"])
        data = self.run_query(where={"Start Time(us)": {"ge": 102}}, group_by="Type",
                              agg="sum", field="Duration(us)", sort="-value")
        self.assertEqual(data["rows"], [dict(Type="Add", samples=1, value=3), dict(Type="MatMul", samples=1, value=2)])
        for agg, expected in (("min", 2), ("max", 10), ("mean", 6), ("sum", 12)):
            row, = self.run_query(where={"Type": "MatMul"}, agg=agg, field="Duration(us)")["rows"]
            self.assertEqual(row, dict(samples=2, value=expected))
        self.assertEqual(self.run_query(agg="count")["rows"], [dict(samples=3, value=3)])

    def test_candidate_cannot_be_selected_without_a_bound_receipt(self):
        digest = "b" * 64
        sample = dict(available=True, sha256=digest, parent_sha256="", profile_memory=False)
        trial = self.record("preflight", digest, parent="", metrics=dict(candidate_profile=sample))
        verification = self.record("verify", digest)
        self.export(self.job / "candidate-profiles" / digest / "profile-pass", "Candidate")
        self.record("profile-pass", digest)
        self.export(self.job / "profiles" / digest / "profile-pass", "Promoted")
        self.assertEqual(self.run_query()["rows"][0]["Type"], "Promoted")
        bound = dict(self.args, sample="candidate")
        with self.assertRaises(ValueError):
            lead_raw.query(self.out, "prof_csv_query", bound)
        for key in (trial, verification):
            rows = lead_raw.query(self.out, "prof_csv_query", bound, trial_id=key)
            self.assertEqual(rows["rows"][0]["Type"], "Candidate")
            self.assertEqual(rows["analysis_id"], "candidate-" + trial)
            parent = lead_raw.query(self.out, "prof_csv_query", self.args, trial_id=key)
            self.assertEqual(parent["analysis_id"], self.original)
        save(self.out / (trial + ".json"), {})
        with self.assertRaises(ValueError):
            lead_raw.query(self.out, "prof_csv_query", bound, trial_id=verification)

    def test_disable_remote_pending_and_unrecorded(self):
        for state in (dict(events=[], pending=None), dict(events=self.events, pending={"stage": "profile"})):
            save(self.out / "campaign.json", state)
            self.assertEqual(lead_raw.catalog(self.out), [])
        save(self.out / "campaign.json", dict(events=self.events, pending=None))
        self.spec["device"]["executor"] = "ssh"
        save(self.out / "mission.json", self.spec)
        self.assertEqual(lead_raw.catalog(self.out), [])
        with self.assertRaises(ValueError):
            self.run_query()

    def test_reject_paths_extra_arguments_bad_queries_and_oversize_output(self):
        for bad in (dict(file="../kernel_details.csv"), dict(file="communication.json"),
                    dict(file=str(self.folder / self.args["file"])), dict(rank=True), dict(rank=8),
                    dict(trial_id=self.original), dict(script="import os"), dict(script='{"limit":2,"limit":3}')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                lead_raw.query(self.out, "prof_csv_query", dict(self.args, **bad))
        for script in (dict(where={"Type": {"shell": "cmd"}}), dict(limit=21), dict(select=["unknown"]),
                       dict(path="other"), dict(agg="count", sort="-"), dict(agg="count", field="Type")):
            with self.subTest(script=script), self.assertRaises(ValueError):
                self.run_query(**script)
        (self.folder / self.args["file"]).write_text("Name\n" + "a" * 17000 + "\n")
        with self.assertRaisesRegex(ValueError, "16 KiB"):
            self.run_query()

    def test_reject_hard_links_and_multiple_captures(self):
        path = self.folder / self.args["file"]
        (self.out / "outside.csv").hardlink_to(path)
        with self.assertRaises(ValueError):
            self.run_query()
        (self.out / "outside.csv").unlink()
        (self.folder.parent.parent / "other/ASCEND_PROFILER_OUTPUT").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.run_query()

    def test_reject_linked_csv_and_export_root(self):
        path = self.folder / self.args["file"]
        path.rename(self.out / "outside.csv")
        try:
            path.symlink_to(self.out / "outside.csv")
        except OSError:
            self.skipTest("Symlinks unavailable")
        with self.assertRaises(ValueError):
            self.run_query()
        path.unlink()
        (self.out / "outside.csv").rename(path)
        self.folder.rename(self.out / "outside")
        self.folder.symlink_to(self.out / "outside", target_is_directory=True)
        with self.assertRaises(ValueError):
            self.run_query()
