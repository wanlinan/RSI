"""Cross-rank event identity, incomplete captures, skew and wait/transport separation."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from unittest import TestCase

from graph_rsi.tools.profiler.collective import build


def _event(wait, transit=1.5):
    return {"Communication Time Info": {"Wait Time(ms)": wait, "Transit Time(ms)": transit,
                                        "Start Timestamp(us)": 10**15 + (wait or 0) * 9000}}


def _name(seq=0, group="100", op="allGather"):
    return f"hcom_{op}__100_{seq}_1@{group}"


class CollectiveTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)

    def export(self, rank, steps):
        p = self.base / f"rank_{rank}"
        p.mkdir(exist_ok=True)
        (p / "step_trace_time.csv").write_text("Step,Stage\n9,100000\n10,200000\n")
        contents = {f"step{k}": {"collective": v} for k, v in steps.items()}
        (p / "communication.json").write_text(json.dumps(contents))
        return p

    def metadata(self, rank, size):
        db = self.base / f"rank_{rank}/ascend_pytorch_profiler_{rank}.db"
        with closing(sqlite3.connect(db)) as conn:
            conn.executescript("""
                CREATE TABLE RANK_DEVICE_MAP (rankId INTEGER);
                CREATE TABLE STRING_IDS (id INTEGER, value TEXT);
                CREATE TABLE COMMUNICATION_OP (opName INTEGER, rankSize INTEGER, count INTEGER, dataType INTEGER);
            """)
            conn.execute("INSERT INTO RANK_DEVICE_MAP VALUES (?)", (rank,))
            conn.execute("INSERT INTO STRING_IDS VALUES (1, ?)", (_name().split("@")[0],))
            conn.execute("INSERT INTO COMMUNICATION_OP VALUES (1, ?, 8, 2)", (size,))
            conn.commit()

    def test_exact_subgroups_step_slot_and_duration_not_clock(self):
        for rank in range(4):
            group = str(100 + rank % 2)
            self.export(rank, {9: {_name(0, group): _event(rank * 2), "Total Op Info": _event(999)},
                               10: {_name(1, group): _event(rank)},
                               11: {_name(2, group): _event(888)}})
        result = build(self.base)
        self.assertEqual(result["matched_events"], 4)
        self.assertEqual(result["verified_events"], 0)
        self.assertEqual(result["unmatched_rank_events"], 0)
        first = result["hotspots"][0]
        self.assertEqual(first["ranks"], [0, 2])
        self.assertEqual(first["spread_ms"], 4)
        self.assertEqual(first["min_wait_rank"], 0)
        self.assertEqual(result["by_op"][0]["mean_wait_ms"], 3)
        self.assertEqual(result["by_op"][0]["mean_transit_ms"], 1.5)
        self.assertIsNone(result["by_op"][0]["mean_sync_ms"])
        self.assertEqual(result["recurring"][0]["spread_ms"], [4, 2])
        self.assertFalse(result["recurring"][0]["size_verified"])
        self.assertNotIn("Timestamp", json.dumps(result, allow_nan=False))

    def test_recurring_requires_verification_on_each_step(self):
        # Sequence numbers may restart between steps. The unverified case
        # still matches the observed members, not the communicator's size.
        for rank in (0, 1):
            self.export(rank, {9: {_name(): _event(1)}, 10: {_name(): _event(2)}})
            self.metadata(rank, 2)
        self.assertTrue(build(self.base)["recurring"][0]["size_verified"])
        (self.base / "rank_1/ascend_pytorch_profiler_1.db").unlink()
        self.assertFalse(build(self.base)["recurring"][0]["size_verified"])

    def test_conflicting_size_or_missing_rank_is_not_a_valid_group(self):
        for rank in range(2):
            self.export(rank, {9: {_name(): _event(1)}})
            self.metadata(rank, 4)
        self.assertFalse(build(self.base)["available"])
        for rank in (2, 3):
            self.export(rank, {9: {_name(): _event(1)}})
            self.metadata(rank, 4)
        result = build(self.base)
        self.assertEqual(result["verified_events"], 1)
        self.assertEqual(result["hotspots"][0]["element_count"], 8)
        self.assertEqual(result["hotspots"][0]["dtype_code"], 2)
        self.assertIsNone(result["hotspots"][0]["min_wait_rank"])
        self.export(2, {9: {}})
        self.assertEqual(build(self.base)["matched_events"], 0)

    def test_reject_missing_values_and_dont_zip_by_position(self):
        self.export(0, {9: {_name(): _event(7), _name(1): _event(6), _name(2): _event(8)},
                        10: {_name(3): _event(2)}})
        self.export(1, {9: {_name(1): _event(4, None), _name(2): _event(None)},
                        10: {_name(3): _event(0)}})
        result = build(self.base)
        self.assertEqual(result["matched_events"], 2)
        self.assertEqual(result["unmatched_rank_events"], 3)
        self.assertIsNone(result["by_op"][0]["mean_transit_ms"])
        self.assertFalse(result["recurring"])
        self.assertNotIn("slot", result["hotspots"][0])

    def test_unknown_name_other_group_and_different_op(self):
        self.export(0, {9: {_name(): _event(0), _name(1): _event(2), "secret/path": _event(1)}})
        self.export(1, {9: {_name(0, "101"): _event(2), _name(1, op="allReduce"): _event(3)}})
        result = build(self.base)
        self.assertFalse(result["available"])
        self.assertEqual(result["unmatched_rank_events"], 5)
        self.assertNotIn("secret", str(result))

    def test_unavailable_and_ambiguous(self):
        self.export(0, {9: {_name(): _event(1)}})
        self.assertFalse(build(self.base)["available"])
        path = self.export(1, {9: {_name(): _event(2), _name(op="broadcast"): _event(1)}})
        self.assertFalse(build(self.base)["available"])
        (path / "communication.json").unlink()
        self.assertEqual(build(self.base)["reason"], "missing_communication_json")

    def test_reports_are_bounded(self):
        for rank in (0, 1):
            self.export(rank, {9: {_name(i): _event(i * rank) for i in range(40)},
                               10: {_name(i + 40): _event(i * rank) for i in range(40)}})
        result = build(self.base)
        self.assertEqual(result["matched_events"], 80)
        self.assertEqual(result["recurring_count"], 40)
        self.assertEqual(len(result["hotspots"]), 8)
        self.assertEqual(len(result["recurring"]), 6)
        self.assertEqual(result["recurring"][0]["slot"], 39)
