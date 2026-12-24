"""Regenerate round records from campaign data without a device or model."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from graph_rsi.experiment.records import load, save, sha
from graph_rsi.experiment.rounds import export
from graph_rsi.tools.graph.review import pack


PASS = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
KERNEL = ("import torch\r\ntargets = ('relu_default',)\r\ndef kernel(x):\r\n"
          "    return torch.ops.aten.clamp_min.default(x, 0)\r\n")


class RoundIndexTest(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.out = Path(folder.name)
        self.state = dict(events=[dict(id="base", stage="baseline", decision="ok", metrics=dict(step_ms=100)),
                                  dict(id="prof", stage="profile", decision="ok")], pending=None)
        self.events = self.state["events"]

    def proposal(self, key, layers, parent="", restore=False):
        raw = pack(layers)
        (self.out / (key + ".py")).write_bytes(raw)
        return dict(id=key, stage="preflight", sha256=sha(raw), parent=parent, restore=restore,
                    direction="kernel", hypothesis=dict(observation="hot", mechanism="fuse", falsifier="stall"))

    def read(self):
        export(self.out, self.state)
        return load(self.out / "rounds.json")

    def test_pending_keep_and_verification_count_once(self):
        trial = self.proposal("t01", [PASS])
        self.state["pending"] = dict(trial, token="private")
        row, = self.read()["rounds"]
        self.assertEqual((row["round"], row["decision"], row["parent_step_ms"]), (1, "pending", 100))
        self.assertIsNone(row["parent_source"])
        self.assertIsNone(row["preflight"]["receipt"])
        self.assertIsNone(row["step_ms"])
        self.assertNotIn("private", str(row))
        self.events.append(dict(trial, decision="keep", metrics=dict(step_ms=99, gain=.01)))
        self.state["pending"] = None
        self.assertEqual(self.read()["rounds"][0]["decision"], "awaiting_verify")
        check = dict(id="t02", stage="verify", parent="", sha256=trial["sha256"])
        self.state["pending"] = check
        row, = self.read()["rounds"]
        self.assertEqual(row["decision"], "verifying")
        self.assertIsNone(row["verify"]["receipt"])
        self.state["pending"] = None
        windows = [dict(accepted=True, gain=v) for v in (.011, .013)]
        self.events.append(dict(check, decision="accepted", metrics=dict(gain=.011, windows=windows)))
        row, = self.read()["rounds"]
        self.assertEqual((row["decision"], row["step_ms"], row["saved_ms"]), ("accepted", 99, 1))
        self.assertEqual((row["gain"], row["verify"]["gain"]), (.01, .011))
        self.assertEqual(row["verify"]["windows"], windows)
        self.assertEqual((row["preflight"]["receipt"], row["verify"]["receipt"]), ("t01.json", "t02.json"))

    def test_restore_incremental_layer_review_and_rejected_windows(self):
        base = self.proposal("t01", [PASS], restore=True)
        self.events.append(dict(base, decision="keep", metrics=dict(step_ms=95)))
        trial = self.proposal("t02", [PASS, KERNEL], base["sha256"])
        self.events.append(dict(trial, decision="keep", metrics=dict(step_ms=94, gain=1/95)))
        windows = [dict(reasons=["steady_gain"]), dict(reasons=[])]
        self.events.append(dict(id="t03", stage="verify", sha256=trial["sha256"], parent=base["sha256"],
                                decision="rejected", metrics=dict(windows=windows)))
        self.state.update(code_reviews={trial["sha256"]: dict(comments="review")})
        screen = self.out / "screens" / "three-layer"
        screen.mkdir(parents=True)
        save(screen / ("e" * 32 + ".json"), dict(candidate=trial["sha256"], started=10,
                                                layer_source="screens/three-layer/example.py",
                                                result=dict(decision="promising")))
        index = self.read()
        self.assertEqual(index["screens"][0]["result"]["decision"], "promising")
        self.assertEqual(index["screens"][0]["candidate"], trial["sha256"])
        row, = index["rounds"]
        self.assertEqual((row["round"], row["decision"], row["reason"]), (1, "rejected", "steady_gain"))
        self.assertEqual((row["parent_source"], row["source"], row["parent_step_ms"]), ("t01.py", "t02.py", 95))
        self.assertEqual(row["review"]["comments"], "review")
        self.assertEqual(row["review_status"], "not_recorded")
        self.assertIsNone(row["lead_assessment"])
        self.assertEqual(row["hypothesis"], {"report": "hot\n\nfuse\n\nstall"})
        self.assertEqual(row["layer_sha256"], sha(KERNEL.encode()))
        path = self.out / row["layer_source"]
        self.assertEqual(path.read_bytes(), KERNEL.encode())
        path.write_bytes(b"altered copy")
        self.assertEqual(self.read(), index)
        self.assertEqual(path.read_bytes(), KERNEL.encode())
        self.state["code_reviews"][trial["sha256"]]["layer_sha256"] = base["sha256"]
        self.events[-1]["parent"] = ""
        rebuilt, = self.read()["rounds"]
        self.assertIsNone(rebuilt["review"])
        self.assertIsNone(rebuilt["verify"])
        self.assertEqual(rebuilt["decision"], "awaiting_verify")

    def test_failed_and_discarded_trials_are_not_skipped(self):
        self.events.append(dict(self.proposal("t01", [PASS]), decision="failed",
                                metrics=dict(reason="numerical_mismatch", mismatch=dict(rank=5))))
        self.events.append(dict(self.proposal("t02", [KERNEL]), decision="discard",
                                metrics=dict(reason="memory_limit", memory=dict(max_extra_mib=1200))))
        first, second = self.read()["rounds"]
        self.assertEqual([first["decision"], second["decision"]], ["failed", "discard"])
        self.assertEqual(first["preflight"]["mismatch"]["rank"], 5)
        self.assertEqual(second["preflight"]["memory"]["max_extra_mib"], 1200)
        self.assertIsNone(first["gain"])
        self.assertIsNone(second["step_ms"])
        self.assertIsNone(second["verify"])

    def test_closed_without_verification_and_tampered_source(self):
        self.state.update(closed=True, stop_reason="deadline")
        self.events.append(dict(self.proposal("t01", [PASS]), decision="keep", metrics=dict(step_ms=97)))
        previous = self.read()
        self.assertEqual(previous["rounds"][0]["decision"], "unverified")
        (self.out / "t01.py").write_bytes(KERNEL.encode())
        with self.assertRaises(ValueError):
            self.read()
        self.assertEqual(load(self.out / "rounds.json"), previous)
