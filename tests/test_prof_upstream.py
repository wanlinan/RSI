"""Device clocks differ by a large offset. Only same-rank durations are comparable."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler import upstream as prof_upstream


class UpstreamTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.exports = {}
        self.windows = [dict(rank=1, step=9, op="broadcast", collective=dict(group="41", sequence=31))]
        for rank in (0, 1):
            root = self.exports[rank] = Path(tmp.name) / f"rank_{rank}"
            root.mkdir()
            names = ("hcom_allGather__41_30_1", "hcom_broadcast__41_31_1")
            events = {name + "@41": {"Communication Time Info": {"Wait Time(ms)": 11 * rank}}
                      for name in names}
            (root / "communication.json").write_text(json.dumps({"step9": {"collective": events}}))
            origin = 100000000000000 * rank
            with closing(sqlite3.connect(root / f"ascend_pytorch_profiler_{rank}.db")) as db:
                db.executescript(f"""
                CREATE TABLE RANK_DEVICE_MAP(rankId);
                INSERT INTO RANK_DEVICE_MAP VALUES({rank});
                CREATE TABLE STEP_TIME(id,startNs,endNs);
                INSERT INTO STEP_TIME VALUES(9,{origin},{origin + 200000});
                CREATE TABLE COMMUNICATION_OP(opName,startNs,endNs,rankSize,count,dataType,connectionId);
                INSERT INTO COMMUNICATION_OP VALUES(1,{origin+1},{origin+1000},2,3,1,444),
                   (2,{origin+50000-rank*10000},{origin+80000},2,4,1,666);
                CREATE TABLE STRING_IDS(id,value);
                INSERT INTO STRING_IDS VALUES(1,'{names[0]}'),(2,'{names[1]}'),(3,'MatMul'),
                    (4,'5120,8192'),(5,'Optimizer.step#Muon.step');
                CREATE TABLE TASK(globalTaskId,startNs,endNs,connectionId);
                INSERT INTO TASK VALUES(1,{origin},{origin+31000},999),(2,{origin+15000},{origin+90000},888);
                CREATE TABLE COMPUTE_TASK_INFO(globalTaskId,opType,inputShapes);
                INSERT INTO COMPUTE_TASK_INFO VALUES(1,3,4),(2,3,4);
                CREATE TABLE CONNECTION_IDS(id,connectionId);
                INSERT INTO CONNECTION_IDS VALUES(101,666),(102,999),(103,888);
                CREATE TABLE PYTORCH_API(globalTid,startNs,endNs,name,connectionId,type);
                INSERT INTO PYTORCH_API VALUES(22,2,101,5,0,50001),(22,4,18,0,101,50001),
                    (22,5,13,0,102,50001),(33,8,12,0,103,50001);
                """)

    def test_clipping_union_and_single_thread_scopes(self):
        row, = prof_upstream.build(self.exports, self.windows)["rows"]
        self.assertEqual(row["compute_spread_us"], 10)
        self.assertEqual(row["gap_spread_us"], 10)
        for i, member in enumerate(row["members"]):
            self.assertEqual(member["compute_us"], 49 - 10 * i)
            self.assertEqual(member["top_shape"], "5120,8192")
            self.assertEqual(member["optimizer_scope"], "Optimizer.step#Muon.step")
            self.assertEqual(member["top_calls"], 2)
            self.assertEqual(member["top_calls_in_scope"], 1)

    def test_other_comm_stream_wait_and_linked_host_launch_are_separate(self):
        for rank, root in self.exports.items():
            origin = 100000000000000 * rank
            with closing(sqlite3.connect(root / f"ascend_pytorch_profiler_{rank}.db")) as db:
                db.executescript(f"""
                INSERT INTO STRING_IDS VALUES(6,'EVENT WAIT'),(7,'other_comm');
                ALTER TABLE TASK ADD COLUMN streamId;
                ALTER TABLE TASK ADD COLUMN taskType;
                UPDATE TASK SET streamId=45;
                DELETE FROM TASK WHERE globalTaskId=2;
                INSERT INTO TASK VALUES(3,{origin+31000},{origin+38000},NULL,45,6);
                INSERT INTO COMMUNICATION_OP VALUES(7,{origin+29000},{origin+32000},2,3,1,777);
                INSERT INTO CONNECTION_IDS VALUES(104,444);
                INSERT INTO PYTORCH_API VALUES(22,1,3,0,104,50001);
                UPDATE PYTORCH_API SET startNs=CAST(1700000000000000000+startNs AS TEXT),
                                       endNs=CAST(1700000000000000000+endNs AS TEXT);
                """)
        row, = prof_upstream.build(self.exports, self.windows)["rows"]
        self.assertEqual(row["slot"], 1)
        self.assertEqual(len(row["group_signature"]), 64)
        for rank, member in enumerate(row["members"]):
            self.assertAlmostEqual(member["host_launch_interval_us"], .003)
            self.assertEqual(member["compute_stream"], 45)
            self.assertEqual(member["compute_us"], 30)
            self.assertEqual(member["other_comm_us"], 1)
            self.assertEqual(member["stream_wait_only_us"], 6)
            self.assertEqual(member["unexplained_us"], 12 - 10 * rank)
            self.assertIsNone(member["transit_ms"])

    def test_trace_across_groups_attributes_only_noncompute_spans_with_all_members(self):
        name = "hcom_allReduce__92_13_1"
        for rank, root in self.exports.items():
            origin = 100000000000000 * rank
            source = root / "communication.json"
            info = json.loads(source.read_bytes())
            info["step9"]["collective"][name + "@92"] = {
                "Communication Time Info": {"Wait Time(ms)": .002 * (1-rank)}}
            source.write_text(json.dumps(info))
            with closing(sqlite3.connect(root / f"ascend_pytorch_profiler_{rank}.db")) as db:
                db.executescript(f"""
                INSERT INTO STRING_IDS VALUES(7,'{name}');
                DELETE FROM TASK WHERE globalTaskId=2;
                INSERT INTO COMMUNICATION_OP VALUES(7,{origin+29000},{origin+35000},2,3,1,777);
                """)
        row, = prof_upstream.build(self.exports, self.windows)["rows"]
        via = row["members"][0]["leading_collective"]
        self.assertEqual((via["group"], via["sequence"], via["outside_compute_us"]), ("92", 13, 4))
        self.assertEqual((via["short_wait_rank"], via["long_wait_rank"]), (1, 0))
        self.assertFalse(via["clipped"] or via["same_group"])
        del info["step9"]["collective"][name+"@92"]
        source.write_text(json.dumps(info))
        row, = prof_upstream.build(self.exports, self.windows)["rows"]
        self.assertIsNone(row["members"][0]["leading_collective"])
        self.assertEqual(row["members"][0]["other_comm_us"], 4)

    def test_prior_group_cost_uses_clipped_union_with_no_double_counting(self):
        calls = {"a": (1, 20, 2, None), "b": (8, 35, 2, None), "c": (22, 38, 2, None)}
        base = dict(op="allreduce", ranks=[0, 1], wait_ms=[0, 0], spread_ms=0,
                    min_wait_rank=None, max_wait_rank=None)
        index = {name: ((9, "group1" if i < 2 else "group2", i), base) for i, name in enumerate(calls)}
        calls["a"] = (1, 20, 2, 111)
        calls["b"] = (8, 35, 2, 222)
        lead, family = prof_upstream._leading_collective(
            calls, index, 5, 30, [(10, 12)], 0, "g", (0, 40), {222: "Optimizer.step#Muon.step"})
        self.assertEqual(lead["optimizer_scope"], "Optimizer.step#Muon.step")
        self.assertIsNone(family["optimizer_scope"])
        self.assertEqual(lead["sequence"], 1)
        self.assertTrue(lead["clipped"])
        self.assertEqual(family["outside_compute_us"], .023)
        self.assertEqual(family["calls"], 2)

    def test_ambiguous_or_absent_host_connection_never_guesses(self):
        with closing(sqlite3.connect(self.exports[0] / "ascend_pytorch_profiler_0.db")) as db:
            db.executescript("INSERT INTO PYTORCH_API VALUES(22,4,18,0,101,50001);")
        with closing(sqlite3.connect(self.exports[1] / "ascend_pytorch_profiler_1.db")) as db:
            db.executescript("DROP TABLE CONNECTION_IDS;")
        row, = prof_upstream.build(self.exports, self.windows)["rows"]
        for item in row["members"]:
            self.assertIsNone(item["optimizer_scope"])
            self.assertEqual(item["top_calls_in_scope"], 0)

    def test_bucket_export_retains_physical_sizes_without_device_or_objects(self):
        from types import SimpleNamespace
        from graph_rsi.tools.graph.codepass import _metadata
        spec = dict(input_shape=(4, 5), output_shape=(16, 5), dtype="torch.bfloat16", device=object())
        node = SimpleNamespace(meta={"fsdp_bucket_spec": spec})
        self.assertEqual(_metadata(node)["fsdp_bucket_spec"],
                         dict(input_shape=[4, 5], output_shape=[16, 5], dtype="torch.bfloat16"))
        spec["input_shape"] = (True, 4)
        self.assertIsNone(_metadata(node)["fsdp_bucket_spec"])

    def test_missing_previous_event_or_window_is_unavailable(self):
        self.assertFalse(prof_upstream.build(self.exports, [])["available"])
        path = self.exports[0] / "communication.json"
        data = json.loads(path.read_text())
        del data["step9"]["collective"]["hcom_allGather__41_30_1@41"]
        path.write_text(json.dumps(data))
        self.assertFalse(prof_upstream.build(self.exports, self.windows)["available"])
