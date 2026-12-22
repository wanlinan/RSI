"""FX lifetimes, projected schedule changes, and optional real allocator exports."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler import liveness as prof_liveness


def _node(name, target, *inputs, **kw):
    return dict(name=name, target=target, inputs=list(inputs), mutable=False, **kw)


def _graph():
    return [
        _node("x", "x", op="placeholder", dtype="torch.bfloat16", shape=[4, 2]),
        _node("mm", "aten.mm.default", "x", dtype="torch.float32", shape=[256]),
        _node("y", "aten.add.Tensor", "mm", dtype="torch.float32", shape=[1]),
        _node("ag", "_c10d_functional.all_gather_into_tensor", "x",
              comm_type="fsdp_all_gather", fsdp_degree=4, param_name="secret/path"),
        _node("w", "_c10d_functional.wait_tensor.default", "ag"),
        _node("v", "aten.view.default", "w", aliases=True, dtype="torch.float32", shape=[16]),
        _node("read", "aten.mm.default", "v", "y", dtype="torch.float32", shape=[1]),
        _node("free", "hp._free_tensor_storage", "w", comm_type="fsdp_reshard_free"),
        _node("out", "output", "read", op="output")]


class LivenessTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name)

    def static(self, rows):
        (self.path / "rank-0-graph.json").write_text(json.dumps(rows))
        report = prof_liveness.build(self.path)
        self.assertFalse(report["measured"]["available"])
        self.assertNotIn("secret", json.dumps(report))
        return report["fx"]

    def test_alias_and_forecast(self):
        rows = _graph()
        data = self.static(rows)
        self.assertEqual((data["peak_known_bytes"], data["peak_position"]), (1028, 2))
        self.assertEqual(data["tracked_outputs"], 4)
        w, = data["windows"]
        self.assertEqual((w["aliases"], w["free"], w["last"], w["output_bytes"]), (1, 7, 7, 64))
        self.assertEqual(w["forecast_peak_delta_bytes"], 64)
        change = prof_liveness.compare(rows, [rows[0], rows[3], *rows[1:3], *rows[4:]])
        self.assertEqual((change["peak_delta_bytes"], change["extended_gathers"]), (64, 1))
        self.assertEqual(change["excess_bytes_at_same_node"], 64)
        self.assertEqual(change["extra_byte_nodes"], 128)
        rows[6], rows[7] = rows[7], rows[6]
        self.assertEqual(self.static(rows)["potential_read_after_free"], 1)

    def test_missing_invalid_and_dynamic(self):
        self.assertFalse(prof_liveness.build(self.path)["available"])
        rows = _graph()
        rows[0]["shape"][0] = "s0"
        data = self.static(rows)
        self.assertEqual(data["unknown_sizes"], 1)
        self.assertIsNone(data["windows"][0]["forecast_peak_delta_bytes"])
        rows[2]["inputs"] = ["missing"]
        with self.assertRaises(ValueError):
            self.static(rows)

    def test_allocator_events_separate_components_and_ranks(self):
        for i in range(2):
            export = self.path / f"rank_{i}" / "ASCEND_PROFILER_OUTPUT"
            export.mkdir(parents=True)
            (export / "kernel_details.csv").touch()
            (export / "memory_record.csv").write_text(
                "Component,Timestamp(us),Total Allocated(MB),Total Reserved(MB),Device Type\n"
                "PTA,20,10,12,NPU:0\nPTA+GE,20,5000,9000,NPU:0\nPTA,21,101,200,CPU\n"
                f"PTA,22.25,11,{14+i},NPU:0\n")
            (export / "operator_memory.csv").write_text(
                "Name,Size(KB),Allocation Time(us),Release Time(us),Device Type\n"
                "aten::mul,123,20,25,NPU:0\nsecret/file,100,22,,NPU:0\n")
        result = prof_liveness.build(self.path)
        self.assertTrue(result["available"])
        self.assertFalse(result["fx"]["available"])
        self.assertNotIn("secret", json.dumps(result))
        first, second = result["measured"]["by_rank"]
        self.assertEqual((first["allocated_peak_mb"], first["reserved_peak_mb"]), (11, 14))
        self.assertEqual(second["largest_reserve_jump"]["increase_mb"], 3)
        self.assertEqual(second["largest_reserve_jump"]["offset_us"], 2.25)
        blocks = result["measured"]["largest_blocks"]
        self.assertEqual(blocks[0]["duration_us"], 5)
        self.assertIsNone(blocks[-1]["duration_us"])

    def test_missing_corrupt_or_mixed_curve_is_not_a_zero_peak(self):
        path = self.path / "memory_record.csv"
        for corrupt in ("PTA,18,1,1,NPU:0", "PTA,22,1,1,NPU:1", "PTA,22,NaN,2,NPU:0"):
            path.write_text("Component,Timestamp(us),Total Allocated(MB),Total Reserved(MB),Device Type\n"
                            "PTA,20,10,12,NPU:0\n" + corrupt + "\n")
            measured = prof_liveness.build(self.path)["measured"]
            self.assertFalse(measured["available"])
            self.assertEqual(measured["reason"], "invalid_memory_export")
            self.assertEqual(measured["by_rank"], [])
