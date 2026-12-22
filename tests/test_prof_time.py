"""Synthetic Ascend exports with overlapping streams and epoch timestamps."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from graph_rsi.tools.profiler.time import build


TRACE = ("Device_id,Step,Computing,Communication(Not Overlapped),Overlapped,Communication,"
         "Free,Stage,Bubble,Preparing\n")
HEADER = ("Step Id,Device_id,Accelerator Core,Name,Type,Start Time(us),Duration(us),"
          "Input Shapes,Input Data Types,cube_utilization(%),aic_mac_ratio\n")
EPOCH = "179776877245855"


class ProfTimeTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.stage = Path(tmp.name) / "profile-pass"
        self.base = self.stage / "sampling/profile"
        self.export = self.base / "rank_0/capture/ASCEND_PROFILER_OUTPUT"
        self.export.mkdir(parents=True)
        self.trace = self.export / "step_trace_time.csv"
        self.trace.write_text(TRACE + "0,9,7,3,4,7,10,20,0,1\n0,10,3,2,0,2,0,5,0,0\n")
        self.kernel = self.export / "kernel_details.csv"
        # Compute [0,6), [2,4), [9,10), comm [2,6), [3,7), [5,9).
        self.kernel.write_text(HEADER +
            f'9,0,AI_CORE,/secret/x,MatMul,{EPOCH}0.102\t,6,"4,8",DT_BF16,80,0.5\n'
            f'9,0,AI_CORE,/secret/y,MatMul,{EPOCH}2.102,2,"4,8",DT_BF16,20,N/A\n'
            f'9,0,AI_CORE,/secret/y,Add,{EPOCH}9.102,1,"4,8",DT_BF16,N/A,N/A\n'
            f'9,0,COMMUNICATION,,hcom_allGather_,{EPOCH}2.102,4,,,,\n'
            f'9,0,COMMUNICATION,,hcom_allGather_,{EPOCH}3.102,4,,,,\n'
            f'9,0,COMMUNICATION,,hcom_reduceScatter_,{EPOCH}5.102,4,,,,\n'
            f'10,0,AI_CORE,,/secret,{EPOCH}0.102,3,secret,secret,,\n'
            f'10,0,COMMUNICATION,,HcomAllGather,{EPOCH}3.105,2,,,,\n'
            f'11,0,COMMUNICATION,,HcomAllGather,{EPOCH}0.102,100,,,,\n')
        record = {"Communication Time Info": {"Elapse Time(ms)": 0.004, "Wait Time(ms)": 0.001}}
        (self.export / "communication.json").write_text(json.dumps({
            "step9": {"collective": {"hcom_allGather__503_0_1@group": record,
                                      "hcom_allGather__504_0_1@group": record, "Total Op Info": record}},
            "step11": {"collective": {"hcom_allGather__503": record}}}))

    def test_duration_union_step_and_op(self):
        result = build(self.stage)
        self.assertEqual(result, build(self.export))
        self.assertEqual(result, build(self.base))
        self.assertNotIn("secret", json.dumps(result, allow_nan=False))
        trace = result["step_breakdown"]
        self.assertEqual(trace["total"]["exposed_stage_pct"], 20)
        comm = result["communication"]
        self.assertEqual(comm["total"], dict(calls=4, compute_us=10, comm_us=9, overlap_us=4,
                                             exposed_us=5, overlap_pct=44.4444))
        self.assertEqual(comm["skipped_rows"], 1)
        self.assertEqual(comm["steps"][0]["comm_us"], 7)
        ops = {(r["step"], r["op"]): r for r in comm["by_op"]}
        self.assertEqual(ops[9, "allgather"]["calls"], 2)
        self.assertEqual(ops[9, "allgather"]["exposed_us"], 1)
        self.assertEqual(ops[9, "reducescatter"]["exposed_us"], 3)
        self.assertEqual(ops[10, "allgather"]["exposed_us"], 2)
        self.assertEqual(comm["hccl"]["by_op"], [dict(op="allgather", calls=2, elapse_ms=0.008,
                                                       wait_ms=0.002, sync_ms=None, transit_ms=None, idle_ms=None)])
        self.assertEqual(result["timeline"]["gaps"], [
            dict(step=10, start_offset_us=3, gap_us=0.003, before="?", after="allgather")])
        self.assertEqual(result["timeline"]["longest_exposed_by_step_op"][0], dict(
            step=9, op="reducescatter", start_offset_us=6, exposed_us=3,
            prev_compute="MatMul", next_compute="Add"))
        hardware = result["kernel_hardware"]
        self.assertEqual(hardware["hot"][0]["counters"], {"cube_utilization(%)": 65, "aic_mac_ratio": 0.5})
        self.assertEqual(hardware["hot"][0]["shape"], "4,8")
        self.assertIn("aiv_vec_ratio", hardware["missing_hot_counters"])
        self.assertEqual(result["rank_imbalance"]["reason"], "single_rank")

    def test_rank_alignment(self):
        rank = self.base / "rank_3/ASCEND_PROFILER_OUTPUT"
        rank.mkdir(parents=True)
        path = rank / self.trace.name
        path.write_text(TRACE + "3,9,7,4,4,7,10,25,0,0\n3,11,3,2,0,2,0,5,0,0\n")
        comparison = build(self.stage)["rank_imbalance"]
        self.assertTrue(comparison["available"])
        self.assertEqual(comparison["common_steps"], 1)
        self.assertEqual(comparison["steps"][0]["slowest_rank"], 3)
        self.assertEqual(comparison["steps"][0]["by_rank"][1]["exposed_us"], 4)
        self.assertEqual([row["rank"] for row in comparison["hccl_by_rank"]], [0])
        self.assertEqual(comparison["hccl_by_rank"][0]["by_op"][0]["calls"], 2)
        self.assertEqual(comparison["steps"][0]["spread_pct_of_min"], 25)
        path.write_text(TRACE + "3,11,3,2,0,2,0,5,0,0\n")
        self.assertEqual(build(self.stage)["rank_imbalance"]["reason"], "no_common_steps")

    def test_missing_optional_sources(self):
        self.trace.unlink()
        (self.export / "communication.json").unlink()
        report = build(self.stage)
        self.assertFalse(report["step_breakdown"]["available"])
        self.assertFalse(report["communication"]["hccl"]["available"])
        self.assertEqual(report["communication"]["step_count"], 3)
        self.kernel.write_text("Type,Duration(us),Accelerator Core\nMatMul,100,AI_CORE\n")
        for key in ("communication", "timeline", "kernel_hardware"):
            self.assertFalse(build(self.stage)[key]["available"])

    def test_malformed_or_mixed_capture(self):
        data = self.kernel.read_text()
        for value in ("-1", "inf", "NaN", "1e200"):
            self.kernel.write_text(data.replace(EPOCH + "0.102", value))
            with self.assertRaises(ValueError):
                build(self.stage)
        self.kernel.write_text(data.replace("9,0,", "9,1,"))
        with self.assertRaises(ValueError):
            build(self.stage)
        self.kernel.write_text(data)
        sibling = self.base / "rank_0/other/ASCEND_PROFILER_OUTPUT"
        sibling.mkdir(parents=True)
        (sibling / self.kernel.name).write_text(data)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            build(self.stage)
