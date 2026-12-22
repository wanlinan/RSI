"""Read-only tests, including replay links and mixed profiler exports."""
import json
from pathlib import Path
import tempfile
import unittest

from graph_rsi.backends.npu.evidence import evidence


class NpuEvidenceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.base = self.root / "baseline"
        self.base.mkdir()

    def export(self):
        folder = self.root / "profile/sampling/profile/rank_0/window/ASCEND_PROFILER_OUTPUT"
        folder.mkdir(parents=True)
        (folder / "op_statistic.csv").write_text(
            "Device_id,OP Type,Total Time(us),Count,Core Type\n"
            "0,Add,5,1,AI_CORE\n0,GatherV3,12,3,AI_VECTOR_CORE\n", encoding="utf8")
        (folder / "kernel_details.csv").write_text(
            "Device_id,Type,Duration(us),Input Shapes,Input Data Types,Accelerator Core,Name\n"
            '0,GatherV3,4,"8,9;2",BF16;INT64,AI_VECTOR_CORE,/private/secret.py\n'
            '0,GatherV3,5,"8,9;2",BF16;INT64,AI_VECTOR_CORE,another\n'
            '0,GatherV3,3,"8,7;2",BF16;INT64,AI_VECTOR_CORE,another\n'
            "0,HcomAllGather,123,N/A,N/A,COMMUNICATION,hidden\n", encoding="utf8")
        return folder

    def test_profile_rank_shapes_and_devices(self):
        folder = self.export()
        row = evidence(self.root, "profile", "profile", query="gaTHer")
        self.assertEqual(row["ops"][0]["name"], "GatherV3")
        self.assertEqual(row["matches"], 2)
        self.assertEqual(row["kernels"][0]["count"], 2)
        self.assertEqual(row["kernels"][0]["us"], 9)
        self.assertNotIn("secret", json.dumps(row))
        path = folder / "kernel_details.csv"
        path.write_text(path.read_text().replace("0,", "1,"), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "invalid profile"):
            evidence(self.root, "profile", "profile")

    def test_summary_and_detailed_graph(self):
        record = dict(rank=0, audit=dict(graph=dict(
            calls=55, dependencies=24, operators=[dict(op="aten.mm.default", count=3)],
            samples=[dict(producer=dict(op="other", shape=[2, 3]), consumer=dict(op="aten.mm.default"))])))
        (self.base / "rank-0.json").write_text(json.dumps(record))
        page = evidence(self.root, "baseline", "graph", query="aten.mm")
        self.assertEqual(page["scope"], "top_summary_only")
        self.assertEqual(page["matches"], 2)
        nodes = [dict(name=f"index_{i}", target="aten.index_select.default", shape=[2, 4],
                      inputs=["x"], users=["y"], param_name="secret", args=["/home/private"])
                 for i in range(45)]
        (self.base / "rank-0-graph.json").write_text(json.dumps(nodes))
        page = evidence(self.root, "baseline", "graph", query="select")
        self.assertEqual(page["matches"], 45)
        self.assertNotIn("secret", json.dumps(page))
        self.assertNotIn("private", json.dumps(page))
        cursor = page["next_offset"]
        second = evidence(self.root, "baseline", "graph", cursor, "select")
        self.assertEqual(second["items"][0]["name"], f"index_{cursor}")
        self.assertLess(len(json.dumps(second)), 12000)

    def test_replay_link_and_redaction(self):
        digest = "d" * 64
        stage = "preflight/" + digest
        (self.root / "preflight").mkdir()
        try:
            (self.root / stage).symlink_to(self.base, target_is_directory=True)
        except OSError:
            (self.root / stage).mkdir()
        (self.root / stage / "train.log").write_text(
            'File "/home/alice/unsafe.py"\ntoken=private\nRuntimeError: NPU out of memory. tensor([555])\n')
        page = evidence(self.root, stage, "failure")
        self.assertIn("out_of_memory", page["items"][0]["issues"])
        self.assertIn("RuntimeError", page["items"][0]["codes"])
        for word in ("alice", "private", "555", "unsafe.py"):
            self.assertNotIn(word, json.dumps(page))

    def test_cast_guards_are_visible_but_paths_and_unknown_options_are_hidden(self):
        cast = dict(name="copy", target="aten._to_copy.default", kwargs={
            "dtype": {"dtype": "torch.float32"}, "device": {"device": "npu:0"},
            "layout": {"layout": "torch.strided"}, "non_blocking": False,
            "private": {"value": "/home/private/input"}})
        (self.base / "rank-0-graph.json").write_text(json.dumps([cast]))
        item, = evidence(self.root, "baseline", "graph", query="copy")["items"]
        self.assertEqual(item["cast_options"], dict(dtype="torch.float32", device="npu:0",
                                                    layout="torch.strided", non_blocking=False))
        self.assertEqual(item["extra_options"], 1)
        self.assertNotIn("private", json.dumps(item))

    def test_dynamic_guard_diagnostics_do_not_disclose_the_expression(self):
        (self.base / "train.log").write_text(
            "torch.fx.experimental.symbolic_shapes.GuardOnDataDependentSymNode: "
            "Could not guard on data-dependent expression Eq(u2 + u3, 1)\n")
        page = evidence(self.root, "baseline", "failure")
        self.assertIn("symbolic_shape_guard", page["items"][0]["issues"])
        self.assertNotIn("u2", json.dumps(page))

    def test_bucket_errors_distinguish_group_from_plan_without_echoing_membership(self):
        (self.base / "train.log").write_text(
            "ValueError: Expected reports for group fsdp_private ranks (0, 2, 4, 6)\n"
            "ValueError: Bucket plans disagree for group fsdp_private\n")
        page = evidence(self.root, "baseline", "failure")
        self.assertEqual({k for r in page["items"] for k in r["issues"]},
                         {"bucket_group_membership", "bucket_plan_mismatch"})
        self.assertNotIn("private", json.dumps(page))

    def test_validation(self):
        for stage in ("../baseline", "preflight/..", "/tmp", "B9", "profile01"):
            with self.assertRaises(ValueError):
                evidence(self.root, stage, "failure")
        with self.assertRaises(ValueError):
            evidence(self.root, "baseline", "graph", -1)
        with self.assertRaises(ValueError):
            evidence(self.root, "baseline", "raw")
