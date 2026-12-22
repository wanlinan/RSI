"""A rank-local timeline with overlapping events and an independently selected straggler."""
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.tools.profiler import critical as prof_critical, query as prof_query


class PathTest(TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        for rank in (0, 1):
            root = self.base / f"rank_{rank}"
            root.mkdir()
            (root / "step_trace_time.csv").write_text("Step,Stage\n9,100\n")
        db = sqlite3.connect(self.base / "rank_1" / "ascend_pytorch_profiler_1.db")
        try:
            db.executescript("""
            CREATE TABLE RANK_DEVICE_MAP(rankId);
            INSERT INTO RANK_DEVICE_MAP VALUES (1);
            CREATE TABLE STEP_TIME(id,startNs,endNs);
            INSERT INTO STEP_TIME VALUES(9,100000,200000);
            CREATE TABLE ENUM_OVERLAP_ANALYSIS_TYPE(name,id);
            INSERT INTO ENUM_OVERLAP_ANALYSIS_TYPE VALUES('COMM_NOT_OVERLAP_COMP',2);
            CREATE TABLE OVERLAP_ANALYSIS(startNs,endNs,type);
            INSERT INTO OVERLAP_ANALYSIS VALUES (120000,160000,2),(155000,170000,2);
            CREATE TABLE STRING_IDS(id,value);
            INSERT INTO STRING_IDS VALUES(1,'EVENT WAIT'),(2,'Select'),(3,'Slice'),(4,'hcom_allGather__99_7_1'),
              (5,'hcom_broadcast__99_8_1');
            CREATE TABLE TASK(startNs,endNs,streamId,globalTaskId,taskType);
            INSERT INTO TASK VALUES(100000,120000,47,1,6),(120000,155000,47,2,1),(173000,190000,47,3,6),
              (115000,175000,44,4,1),(10,99000,44,5,6);
            CREATE TABLE COMPUTE_TASK_INFO(globalTaskId,opType);
            INSERT INTO COMPUTE_TASK_INFO VALUES(1,2),(3,3),(5,2);
            CREATE TABLE COMMUNICATION_OP(startNs,endNs,opName,count,rankSize);
            INSERT INTO COMMUNICATION_OP VALUES(127000,162000,4,500,2),(140000,170000,5,700,2);
            """)
        finally:
            db.close()
        self.stats = dict(available=True, steps=[
            dict(step=9, slowest_rank=1, by_rank=[
                dict(rank=0, stage_us=95, exposed_us=45, overlap_us=7),
                dict(rank=1, stage_us=100, exposed_us=50, overlap_us=3)])])

    def test_slowest_rank_is_selected_and_concurrent_intervals_are_not_added(self):
        matched = dict(ranks=[0, 1], min_wait_rank=0, spread_ms=.015)
        with patch.object(prof_critical, "_groups", return_value={(9, "hcom_allGather__99_7_1"): matched}):
            result = prof_critical.build(self.base, self.stats)
        step, = result["steps"]
        self.assertEqual(step["dominant_stream"], 47)
        self.assertEqual((step["rank"], step["runner_up_gap_us"], step["mean_overlap_us"]), (1, 5, 5))
        self.assertEqual((step["db_exposed_us"], step["wait_exposed_us"]), (50, 28))
        self.assertEqual(sum(item["wait_exposed_us"] for item in result["by_op"]), 43)
        a, b = result["windows"]
        self.assertEqual((a["op"], a["prev_compute"], a["next_compute"]), ("allgather", "Select", "Slice"))
        self.assertEqual(a["collective"], matched)
        self.assertIsNone(b["collective"])
        report = dict(communication_path=result)
        query = '{"path":"communication_path.windows","sort":"-wait_exposed_us","select":["collective.spread_ms"]}'
        self.assertEqual(prof_query.run(report, query)["rows"][0]["collective.spread_ms"], .015)
        self.assertEqual(prof_query.run(report, query)["source_total"], 2)
        other = dict(communication_path=dict(result, ranks=[1, 2]))
        self.assertFalse(prof_query.compare(report, other)["communication_path"]["available"])
        pair = prof_query.compare(report, report)["communication_path"]
        self.assertTrue(pair["complete"])
        self.assertEqual(pair["delta"]["wait_exposed_us"], 0)
        self.assertEqual(pair["ranks"], [[1], [1]])

    def test_peer_streams_exclude_notify_wait_and_merge_overlapping_work(self):
        path = self.base / "rank_1" / "ascend_pytorch_profiler_1.db"
        db = sqlite3.connect(path)
        try:
            db.executescript("""
            CREATE TABLE COMMUNICATION_TASK_INFO(globalTaskId);
            INSERT INTO STRING_IDS VALUES (7,'MEMCPY_ASYNC'),(8,'NOTIFY WAIT'),(9,'KERNEL_AIVEC');
            INSERT INTO TASK VALUES (90000,115000,12,6,7),(110000,140000,13,7,7),
              (100000,170000,13,8,8),(175000,181000,12,9,9),(150000,185000,47,10,7);
            INSERT INTO COMMUNICATION_TASK_INFO VALUES (6),(7),(8),(9),(10);
            """)
        finally:
            db.close()
        result = prof_critical.build(self.base, self.stats)
        streams = result["steps"][0]["async_streams"]
        self.assertEqual(streams["stream_count"], 2)
        self.assertEqual((streams["work_us"], streams["with_compute_us"]), (46, 26))
        self.assertEqual((streams["notify_wait_us"], streams["kernel_us"]), (70, 6))
        self.assertEqual(sum(x["work_us"] for x in streams["streams"]), 51)

    def test_missing_db_cannot_be_inferred_from_rank_zero(self):
        self.stats["steps"][0]["slowest_rank"] = 0
        self.stats["steps"][0]["by_rank"][0]["stage_us"] = 105
        result = prof_critical.build(self.base, self.stats)
        self.assertFalse(result["available"])
        self.assertEqual(result["missing_path_steps"], [9])
        self.assertNotIn("wait_exposed_us", result["steps"][0])
        self.assertFalse(prof_critical.build(self.base, dict(available=False))["available"])
        self.stats["steps"][0]["by_rank"].pop()
        self.assertEqual(prof_critical.build(self.base, self.stats)["reason"], "incomplete_rank_traces")
