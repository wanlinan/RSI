"""Research artifacts are optional, parent-specific and never applied automatically."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from graph_rsi.agents import portfolio
from graph_rsi.experiment.records import save, sha


class PortfolioTests(unittest.TestCase):
    def test_keep_comparisons_separate_and_exclude_failed_timings(self):
        a = dict(id="t1", stage="preflight", sha256="a", parent="base", decision="keep",
                 step_ms=9.2, contemporary_parent=dict(available=True, a1_ms=11, a2_ms=9))
        b = dict(id="t2", stage="verify", sha256="a", parent="base", decision="rejected",
                 windows=[dict(control_ms=11, candidate_ms=10), dict(control_ms=10, candidate_ms=12)])
        data = [a, b, dict(a, id="t3", parent="other"), dict(a, id="t4", sha256="c", decision="failed"),
                dict(a, restore=True), dict(a, id="t5", sha256="d", contemporary_parent={"available": False})]
        obj = dict(analysis_parent="base", history=data)
        rows = portfolio.effects(obj)
        self.assertEqual([r["id"] for r in rows], ["t1", "t4", "t5"])
        self.assertEqual(rows[0]["abba_saved_ms"], [1, -2])
        self.assertEqual(rows[0]["bracket_saved_ms"], .8)
        self.assertEqual(rows[0]["control_gap_ms"], 2)
        self.assertEqual(rows[0]["outcome"], "rejected")
        self.assertNotIn("bracket_saved_ms", rows[1])
        self.assertNotIn("bracket_saved_ms", rows[2])
        self.assertEqual(portfolio.effects(dict(analysis_parent="new", history=data)), [])

    def test_patch_rebuilt_from_pinned_base_and_accepted_layers(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out, hp = root / "out", root / "hyper-parallel"
            out.mkdir()
            hp.mkdir()
            def git(*cmd):
                return subprocess.check_output(["git", "-C", str(hp), *cmd])
            git("init", "-q")
            paths = ["hyper_parallel/components/a.py", "hyper_parallel/components/b.py"]
            (hp / paths[0]).parent.mkdir(parents=True)
            for path in paths:
                (hp/path).write_bytes(b"x = 0\n")
            git("-c", "core.autocrlf=false", "add", ".")
            git("-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "test")
            rev = git("rev-parse", "HEAD").decode().strip()
            prior = "hp_edits = " + repr(((paths[0], "x = 0", "x = 1"),))
            raw = ("hp_edits = " + repr(((paths[0], "x = 1", "x = 2"), (paths[1], "x = 0", "x = 3")))).encode()
            key = "t62-12345678"
            data = dict(analysis_parent="a"*64, history=[dict(id=key, stage="preflight", parent="a"*64, sha256="b")])
            layer = out / f"round-041-{key}.py"
            layer.write_bytes(raw)
            save(out/"rounds.json", dict(rounds=[dict(id=key, parent_sha256="a"*64, sha256="b", round=41,
                                                      layer_source=layer.name, layer_sha256=sha(raw))]))
            (hp / paths[0]).write_bytes(b"x = unfinished\n")
            def ref():
                return portfolio.references(root, out, data, rev, [prior])["same_parent"][0]
            row = ref()
            patch = Path(row["diff"])
            self.assertEqual(row["files"], paths)
            self.assertNotIn("unfinished", patch.read_text())
            self.assertEqual((hp / paths[0]).read_bytes(), b"x = unfinished\n")
            (hp / paths[0]).write_bytes(b"x = 1\n")
            git("-c", "core.autocrlf=false", "apply", "--check", str(patch))
            layer.write_bytes(b"corrupt")
            self.assertNotIn("diff", ref())
            layer.unlink()
            self.assertNotIn("source", ref())
            (out/"rounds.json").unlink()
            self.assertEqual(ref()["id"], key)

    def test_campaign_memory_keeps_verified_outcomes_beyond_recent_twelve(self):
        from graph_rsi.memory import bank
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            events, notes = [], []
            for i in range(15):
                event = dict(id=f"p{i}", sha256=f"{i:064x}", parent="b"*64, stage="preflight",
                             metrics={"step_ms": 500}, decision="discard" if i else "keep")
                events.append(event)
                if not i:
                    event = dict(event, id="v0", stage="verify", decision="accepted")
                    events.append(event)
                notes.append(dict(trial_id=event["id"], trigger="测试", mechanism="不同实现",
                                  claim=f"整网实测 {i}", limits="当前训练版本"))
            scope = "a"*64
            bank.commit(root, scope, events, notes)
            self.assertEqual(len(bank.history(root, scope)), 12)
            refs = bank.campaign_notes(root, scope, events)
            self.assertEqual(len(refs), 15)
            self.assertEqual(refs[-1]["candidate_id"], "p0")
            self.assertEqual(refs[-1]["qualification"], "validated")
            self.assertEqual(bank.campaign_notes(root, "c"*64, events), [])
            events[1]["metrics"] = {"step_ms": 456}
            self.assertEqual(len(bank.campaign_notes(root, scope, events)), 14)
