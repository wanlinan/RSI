"""Local tests for the NPU planner's optional index and rejection budget."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import save
from graph_rsi.tools.graph import window_index
from graph_rsi.controller import Controller


class WindowIndexTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.profile = self.root / "prof-t02.json"
        self.profile.write_bytes(b"{}")
        digest = sha(self.profile.read_bytes())
        self.path = self.root / "index-t02.json"
        self.status = dict(analysis_id="t02", analysis_parent="abc",
                           diagnosis=dict(report_sha256=digest))
        rows = [dict(position=i, name=f"n{i}", target="op", inputs=["n0"]) for i in range(100)]
        sites = [dict(launch=i, name=f"n{i}", wait=i+1, earliest_start=i-2, latest_wait=i+1,
                      output_bytes=512, kind="gather", advance_compute=2, delay_compute=0,
                      private_prepare=False, extra_window_ops={"mm": 2}) for i in (5, 20)]
        self.obj = dict(report=digest, profile="t02", parent="abc", rows=rows, sites=sites)

    def fetch(self):
        save(self.path, self.obj)
        return window_index.fetch(self.root, self.status)

    def test_collective_windows_include_blocked_and_non_fsdp_pairs(self):
        first, second = self.obj["sites"]
        for s in (first, second):
            s.update(target="_c10d_functional.all_to_all_single.default", kind="?", wait=s["launch"]+1)
        second.update(advance_compute=0)
        result = window_index.collective_windows(self.fetch())
        self.assertEqual(result["rank"], 0)
        family, = result["families"]
        self.assertEqual(family["family"], "_c10d_functional.all_to_all_single")
        self.assertEqual((family["pairs"], family["immediate_wait"]), (2, 2))
        self.assertEqual((family["can_advance_across_compute"], family["can_delay_past_compute"]), (1, 0))
        self.assertEqual(family["advance_example"], first["name"])
        self.assertIsNone(family["delay_example"])

    def test_optional_and_parent_bound(self):
        self.assertIsNone(window_index.fetch(self.root, self.status))
        self.assertIsNone(window_index.fetch(self.root, dict(analysis_id="archive")))
        for field in ("parent", "profile", "report"):
            previous = self.obj[field]
            self.obj[field] = "stale"
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.fetch()
            self.obj[field] = previous
        self.profile.write_bytes(b"changed")
        with self.assertRaises(ValueError):
            self.fetch()

    def test_group_and_read_exact_window(self):
        index = self.fetch()
        self.assertEqual(len(index["summary"]), 1)
        self.assertEqual(index["summary"][0]["count"], 2)
        self.assertIsNone(window_index.neighborhood(index, "gather"))
        view = window_index.neighborhood(index, "n20")
        self.assertEqual(view["input_nodes"][0]["name"], "n0")
        self.assertEqual(view["site"]["launch"], 20)
        self.assertFalse(view["truncated"])
        self.obj["sites"][1]["name"] = "wrong"
        with self.assertRaises(ValueError):
            self.fetch()

    def test_context_exposes_producer_and_intervening_release_without_widening_schedule(self):
        self.obj["rows"][11].update(target="aten.mm.default", stride=[64, 1])
        self.obj["rows"][19].update(cast_options={"dtype": "torch.float32"}, extra_options=0)
        self.obj["rows"][14].update(barrier="collective")
        self.obj["rows"][17].update(barrier="storage_free")
        self.obj["rows"][18].update(target="aten.cat.default", inputs=["n11", "n16"])
        view = window_index.neighborhood(self.fetch(), "n20")
        context = {r["position"]:r for r in view["rows"]}
        self.assertLessEqual(len(context), 48)
        self.assertEqual(view["site"]["earliest_start"], 18)
        self.assertEqual(view["window_start"], 17)
        self.assertLessEqual(view["context_start"], 11)
        self.assertEqual(context[11]["target"], "aten.mm.default")
        self.assertEqual(context[11]["stride"], [64, 1])
        self.assertEqual(context[19]["cast_options"]["dtype"], "torch.float32")
        self.assertEqual(context[19]["extra_options"], 0)
        self.assertEqual(context[14]["barrier"], "collective")
        self.assertEqual(context[17]["barrier"], "storage_free")
        self.assertFalse(view["truncated"])

    def test_large_window_marks_gap(self):
        self.obj["sites"][1].update(earliest_start=0, latest_wait=88)
        view = window_index.neighborhood(self.fetch(), "n20")
        self.assertTrue(view["truncated"])
        self.assertLessEqual(len(view["rows"]), 48)

    def test_rejection_budget_does_not_end_at_three_with_measurement_goal(self):
        for goal, limit in ((False, 3), (True, 12)):
            log = {"rejections": []}
            defaults = dict(memory_slack=.03, memory_mib=1024, atol=1e-5, rtol=1e-4)
            loop = Controller(None, SimpleNamespace(call=None), log, defaults)
            loop.measured_goal = goal
            for _ in range(limit - 1):
                self.assertIsNone(loop.reject("refused"))
            self.assertEqual(loop.reject("refused"), "rejections_limit")
            self.assertEqual(len(log["rejections"]), limit)
