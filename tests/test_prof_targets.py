"""A complete tiny Ascend export, including repeated graph runs and optimizer work."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler import targets as prof_targets


def _graph():
    rows = []
    for op in ("all_gather_into_tensor", "reduce_scatter_tensor"):
        gather = op.startswith("all")
        for i, role in enumerate(("mlp.experts.down_proj", "mlp.shared_experts.down_proj.weight")):
            row = dict(name=f"{op}_{i}", target="_c10d_functional." + op,
                       phase="forward" if gather else "backward",
                       comm_type="fsdp_all_gather" if gather else "fsdp_reduce_scatter",
                       param_name="model.layers.3." + role, comm_group="unit", fsdp_degree=2)
            if gather:
                row["fsdp_bucket_spec"] = dict(input_shape=[4], output_shape=[8], dtype="torch.bfloat16")
            rows.append(row)
    return rows


def _export(root, rank):
    root.mkdir()
    calls = {}
    with closing(sqlite3.connect(root / f"ascend_pytorch_profiler_{rank}.db")) as db:
        db.executescript("""
            CREATE TABLE RANK_DEVICE_MAP(rankId INTEGER);
            CREATE TABLE STEP_TIME(id INTEGER, startNs INTEGER, endNs INTEGER);
            CREATE TABLE STRING_IDS(id INTEGER, value TEXT);
            CREATE TABLE COMMUNICATION_OP(opName INTEGER, startNs INTEGER, endNs INTEGER,
                                          connectionId INTEGER, count INTEGER, dataType INTEGER, rankSize INTEGER);
            CREATE TABLE CONNECTION_IDS(id INTEGER, connectionId INTEGER);
            CREATE TABLE PYTORCH_API(globalTid INTEGER, startNs INTEGER, endNs INTEGER,
                                     connectionId INTEGER, name INTEGER, type INTEGER);
            CREATE TABLE OVERLAP_ANALYSIS(type INTEGER, startNs INTEGER, endNs INTEGER);
            CREATE TABLE ENUM_OVERLAP_ANALYSIS_TYPE(id INTEGER, name TEXT);
            INSERT INTO ENUM_OVERLAP_ANALYSIS_TYPE VALUES(2,'COMM_NOT_OVERLAP_COMP');
            INSERT INTO STRING_IDS VALUES(99,'Optimizer.step#Muon.step');
            INSERT INTO PYTORCH_API VALUES(1,800,998,0,99,0);
            INSERT INTO STEP_TIME VALUES(9,0,10000000);
            INSERT INTO OVERLAP_ANALYSIS VALUES(2,0,4000000);
        """)
        db.execute("INSERT INTO RANK_DEVICE_MAP VALUES(?)", (rank,))
        for i, op in enumerate(["allGather", "allGather", "reduceScatter", "reduceScatter"] * 2 + ["allGather"]):
            start = 1000000 * i
            name = f"hcom_{op}__100_{i}_1"
            db.execute("INSERT INTO STRING_IDS VALUES (?,?)", (i, name))
            db.execute("INSERT INTO COMMUNICATION_OP VALUES(?,?,?,?,4,11,2)", (i,start,start+1000000,i))
            db.execute("INSERT INTO CONNECTION_IDS VALUES(?,?)", (i,i))
            db.execute("INSERT INTO PYTORCH_API VALUES(1,?,?,?,0,50001)", (100*i,100*i+1,i))
            calls[name + "@102"] = {"Communication Time Info": {"Wait Time(ms)": rank / 2,
                                                                 "Transit Time(ms)": 0.25}}
        db.commit()
    (root / "communication.json").write_text(json.dumps({"step9": {"collective": calls}}))
    (root / "step_trace_time.csv").write_text("Step,Stage,Communication(Not Overlapped)\n9,10000,4000\n")


class TargetTest(TestCase):
    def setUp(self):
        self.base = Path(self.enterContext(TemporaryDirectory()))
        self.graph = self.base / "rank-0-graph.json"
        self.graph.write_text(json.dumps(_graph()))
        for rank in (0, 1):
            _export(self.base / f"rank_{rank}", rank)
        self.trace = dict(available=True, rank_count=2, steps=[dict(step=9, slowest_rank=0)])

    def edit(self, sql):
        with closing(sqlite3.connect(self.base / "rank_1/ascend_pytorch_profiler_1.db")) as db:
            db.execute(sql)
            db.commit()

    def measure(self):
        return prof_targets.build(self.base, self.trace)

    def test_full_match_repeated_graph_with_optimizer_excluded(self):
        result = self.measure()
        self.assertTrue(result["available"], result)
        self.assertEqual((result["rank_steps"], result["repeats"], len(result["records"])), (2, 2, 4))
        for row in result["records"]:
            self.assertEqual(row["calls"], 2)
            self.assertTrue(row["ambiguous_size"])
            self.assertEqual(row["exposed_ms"], 1)
            self.assertEqual(row["wait_ms"], 0.5)
            self.assertEqual(row["transit_ms"], 0.5)
            self.assertAlmostEqual(row["total_ms"], 2)
            self.assertEqual(row["site_exposed_ms"], [1])
        self.assertEqual(result["confidence"], "sequence")
        self.assertEqual(result["phases"][0]["exposed_ms"], 2)
        self.assertNotIn("model.layers", json.dumps(result, allow_nan=False))

    def test_changes_in_member_or_host_order_invalidate_whole_match(self):
        self.edit("UPDATE PYTORCH_API SET startNs=150, endNs=151 WHERE connectionId=0 AND type=50001")
        self.assertEqual(self.measure()["reason"], "mixed_groups_or_launch_order")
        self.assertEqual(len(self.measure()["phases"]), 2)
        self.assertFalse(self.measure()["records"])
        self.edit("UPDATE PYTORCH_API SET startNs=0, endNs=1 WHERE connectionId=0 AND type=50001")
        self.edit("UPDATE COMMUNICATION_OP SET count=42 WHERE opName=1")
        self.assertFalse(self.measure()["available"])
        self.assertEqual(self.measure()["records"], [])

    def test_rank_local_union_and_slowest_rank(self):
        self.edit("UPDATE COMMUNICATION_OP SET startNs=500000 WHERE opName=1")
        self.edit("UPDATE OVERLAP_ANALYSIS SET endNs=2000000")
        self.assertEqual(self.measure()["reason"], "overlap_trace_mismatch")
        (self.base / "rank_1/step_trace_time.csv").write_text("Step,Stage,Communication(Not Overlapped)\n9,10000,2000\n")
        rs = next(r for r in self.measure()["phases"] if r["op"] == "reducescatter")
        self.assertEqual(rs["slowest_exposed_ms"], 2)
        self.assertEqual(rs["exposed_ms"], 1)
        self.assertEqual(self.measure()["phases"][0]["total_ms"], 4)

    def test_changed_graph_or_incomplete_rank_cannot_silently_match(self):
        rows = _graph()
        rows[1], rows[2] = rows[2], rows[1]
        self.graph.write_text(json.dumps(rows))
        self.assertEqual(self.measure()["reason"], "graph_device_sequence_mismatch")
        self.assertEqual(len(self.measure()["groups"]), 2)
        self.assertEqual(len(self.measure()["records"]), 0)
        rows[1]["fsdp_bucket_id"] = 0
        self.graph.write_text(json.dumps(rows))
        self.assertEqual(self.measure()["reason"], "mixed_or_bucketed_groups")
        self.graph.write_text(json.dumps(_graph()))
        self.trace["rank_count"] = 3
        self.assertEqual(self.measure()["reason"], "incomplete_rank_steps")

    def test_unknown_parameter_names_are_never_exported(self):
        graph = _graph()
        for obj in graph:
            obj["param_name"] = "unknown_path/path_" + obj["param_name"]
        self.graph.write_text(json.dumps(graph))
        result = self.measure()
        self.assertTrue(result["available"])
        self.assertNotIn("unknown_path", json.dumps(result))

    def test_missing_host_link_unsupported_dtype_or_overlap_evidence(self):
        self.edit("UPDATE COMMUNICATION_OP SET dataType=3 WHERE opName=1")
        self.assertFalse(self.measure()["available"])
        self.edit("UPDATE COMMUNICATION_OP SET dataType=11")
        self.edit("DELETE FROM PYTORCH_API WHERE connectionId=1")
        self.assertEqual(self.measure()["reason"], "unbound_communication")
        self.edit("DELETE FROM OVERLAP_ANALYSIS")
        self.assertEqual(self.measure()["reason"], "missing_overlap")
