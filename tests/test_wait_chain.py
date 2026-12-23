"""Wait-chain traversal uses event identity and chronological order on one rank at a time."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler.wait_chain import trace


def _name(group, seq=0):
    return f"hcom_allGather__{group}_{seq}_1@{group}"


class WaitChainTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.exports = {}

    def export(self, rank, rows):
        """Rows specify group, begin/end on this rank, wait, optional size and payload."""
        root = self.exports[rank] = self.base / f"rank_{rank}"
        root.mkdir(exist_ok=True)
        origin = 10**18 + rank * 10**15
        path = root / f"ascend_pytorch_profiler_{rank}.db"
        path.unlink(missing_ok=True)
        events = {}
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE RANK_DEVICE_MAP(rankId);
                CREATE TABLE STEP_TIME(id,startNs,endNs);
                CREATE TABLE STRING_IDS(id,value);
                CREATE TABLE COMMUNICATION_OP(opName,startNs,endNs,rankSize,count,dataType);
            """)
            db.execute("INSERT INTO RANK_DEVICE_MAP VALUES(?)", (rank,))
            db.execute("INSERT INTO STEP_TIME VALUES(9,?,?)", (origin, origin + 10**9))
            for i, (group, start, end, wait, *extra) in enumerate(rows):
                size, count, dtype, seq = [*extra, *[2, 32, 1, 0][len(extra):]]
                name = _name(group, seq)
                events[name] = {"Communication Time Info": {"Wait Time(ms)": wait, "Transit Time(ms)": .35}}
                db.execute("INSERT INTO STRING_IDS VALUES(?,?)", (i, name.split("@")[0]))
                db.execute("INSERT INTO COMMUNICATION_OP VALUES(?,?,?,?,?,?)",
                           (i, origin + start * 10**6, origin + end * 10**6, size, count, dtype))
            db.commit()
        (root / "communication.json").write_text(json.dumps({"step9": {"collective": events}}))
        return path

    def run_trace(self, step=9, rank=0, query="", depth=6):
        return trace(self.exports, [9], step=step, rank=rank, query=query, depth=depth)

    def example(self):
        self.export(0, [(41, 75, 89, 8), (50, 70, 85, 5)])
        self.export(1, [(41, 80, 90, 1), (52, 65, 87, 10), (62, 48, 77, 4)])
        self.export(2, [(62, 61, 72, 1), (73, 15, 40, 9)])
        self.export(3, [(73, 30, 45, 1), (52, 72, 88, 1), (50, 75, 85, 2)])

    def test_follow_unique_latest_completed_event_not_overlapping_communication(self):
        self.example()
        result = self.run_trace()
        self.assertTrue(result["available"])
        self.assertEqual(result["reason"], "no_verified_prior_group")
        a, b, c = result["hops"]
        self.assertEqual([(r["rank"], r["group"], r["peer_candidates"]) for r in result["hops"]],
                         [(0, "41", [1]), (1, "62", [2]), (2, "73", [3])])
        self.assertEqual(a["wait_gap_ms"], 7)
        self.assertEqual(a["transit_ms"], [.35, .35])
        self.assertEqual(a["timeline_rank"], 1)
        self.assertEqual(a["gap_us"], 3000)
        self.assertEqual(a["completed_before"], b["event"])
        self.assertEqual(a["overlap_example"], _name(52))
        self.assertEqual(b["gap_us"], 21000)
        self.assertNotIn("completed_before", c)
        self.assertNotIn("1000000000000000000", json.dumps(result, allow_nan=False))

    def test_exact_query_depth_and_rank_selection(self):
        self.example()
        self.assertEqual(self.run_trace(query=_name(50))["hops"][0]["group"], "50")
        r = self.run_trace(query=_name(41).split("@")[0], depth=1)
        self.assertEqual((len(r["hops"]), r["reason"]), (1, "depth_limit"))
        r = self.run_trace(rank=1, query=_name(41))
        self.assertEqual(r["reason"], "no_shorter_peer")
        self.assertEqual(r["hops"][0]["peer_candidates"], [])
        self.assertFalse(self.run_trace(query=_name(41, 1))["available"])
        self.assertFalse(self.run_trace(query=_name(73))["available"])
        self.assertFalse(self.run_trace(step=10)["available"])

    def test_invalid_bounds_and_empty_evidence(self):
        self.assertFalse(self.run_trace()["available"])
        for args in (dict(depth=0), dict(depth=7), dict(rank=True), dict(rank=8),
                     dict(step=-1), dict(query=["x"]), dict(query="x"*129)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.run_trace(**args)
        self.export(0, [])
        self.export(1, [])
        self.assertFalse(self.run_trace()["available"])

    def test_identity_requires_group_sequence_full_members_and_payload(self):
        self.export(0, [(41, 75, 89, 8)])
        for peer in ((42, 80, 90, 1), (41, 80, 90, 1, 3), (41, 80, 90, 1, 2, 31),
                     (41, 80, 90, 1, 2, 32, 2), (41, 80, 90, 1, 2, 32, 1, 2),
                     (41, 80, 90, None)):
            with self.subTest(peer=peer):
                self.export(1, [peer])
                self.assertFalse(self.run_trace()["available"])
        db = self.export(1, [(41, 80, 90, 1)])
        db.unlink()
        self.assertFalse(self.run_trace()["available"])
        (self.exports[1] / "communication.json").unlink()
        self.assertFalse(self.run_trace()["available"])

    def test_ambiguous_peers_starts_or_previous_completions_do_not_pick_a_winner(self):
        self.export(0, [(40, 61, 74, 7, 3), (41, 75, 89, 8)])
        self.export(1, [(40, 62, 73, 0, 3), (41, 80, 90, 1), (42, 52, 73, 6)])
        self.export(2, [(40, 67, 75, 0, 3), (42, 55, 68, 1)])
        self.assertEqual(self.run_trace()["reason"], "ambiguous_start")
        r = self.run_trace(query=_name(40))
        self.assertEqual(r["reason"], "ambiguous_short_wait")
        self.assertEqual(r["hops"][0]["peer_candidates"], [1, 2])
        r = self.run_trace(query=_name(41))
        self.assertEqual(r["reason"], "ambiguous_prior_group")
        self.assertEqual(len(r["hops"]), 1)
        self.assertEqual(len(r["hops"][0]["tied_completions"]), 2)

    def test_no_shared_clock_or_cycle_assumptions(self):
        self.export(0, [(41, 20, 40, 8), (42, 60, 75, 1)])
        db = self.export(1, [(41, 70, 90, 1), (42, 50, 68, 6)])
        r = self.run_trace()
        self.assertEqual((r["reason"], len(r["hops"])), ("cycle", 2))
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("UPDATE STEP_TIME SET id=10")
            conn.commit()
        r = self.run_trace()
        self.assertEqual(r["reason"], "missing_rank_local_timeline")
        self.assertEqual(len(r["hops"]), 1)

    def test_ambiguous_db_name_cannot_identify_the_communicator(self):
        for rank in (0, 1):
            self.export(rank, [(41, 10, 20, 8-rank)])
            path = self.exports[rank] / "communication.json"
            data = json.loads(path.read_bytes())
            events = data["step9"]["collective"]
            events[_name(41).replace("@41", "@42")] = events[_name(41)]
            path.write_text(json.dumps(data))
        self.assertFalse(self.run_trace(query=_name(41))["available"])

    def test_unmatched_closer_completion_is_not_skipped(self):
        self.example()
        self.export(1, [(41, 80, 90, 1), (52, 65, 87, 10), (62, 48, 77, 4), (77, 76, 79, 2)])
        r = self.run_trace()
        self.assertEqual(r["reason"], "unverified_prior_group")
        self.assertEqual(r["unverified_slots"], 1)
        self.assertEqual(len(r["hops"]), 1)

    def test_no_cross_step_or_incomplete_timeline_lookup(self):
        self.export(0, [(41, 20, 40, 8)])
        db = self.export(1, [(41, 70, 90, 1), (42, 50, 68, 6)])
        self.export(2, [(42, 50, 65, 0)])
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("UPDATE COMMUNICATION_OP SET startNs=1 WHERE opName=1")
            conn.commit()
        r = self.run_trace()
        self.assertEqual(len(r["hops"]), 1)
        self.assertNotIn("completed_before", r["hops"][0])
        with closing(sqlite3.connect(db)) as conn:
            conn.execute("INSERT INTO STEP_TIME SELECT * FROM STEP_TIME")
            conn.commit()
        self.assertEqual(self.run_trace()["reason"], "missing_rank_local_timeline")

    def test_six_hops_are_bounded(self):
        for r in range(8):
            self.export(r, [(100 + i, 800-i*100, 820-i*100, 0 if r == i+1 else 8, 8) for i in range(7)])
        result = self.run_trace(query=_name(100))
        self.assertEqual(len(result["hops"]), 6)
        self.assertEqual(result["reason"], "depth_limit")
        self.assertLess(len(json.dumps(result)), 8000)
