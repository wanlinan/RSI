"""Research artifacts are optional, parent-specific and never applied automatically."""
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

from graph_rsi.agents import portfolio
from graph_rsi.experiment.records import save, sha


class PortfolioTests(unittest.TestCase):
    def test_single_anchor_exposes_prior_mechanism_before_any_repeat(self):
        event = dict(id="t55", stage="preflight", sha256="a", parent="p", direction="rewrite_div_363")
        status = dict(analysis_parent="p", history=[event])
        entry = dict(parent_sha256="p", sha256="a", review="private",
                     hypothesis=dict(mechanism="Reuse Sinkhorn FP32 quotients. " + "x" * 200))
        row, = portfolio.effects(status, {"t55": entry})
        self.assertIn("Sinkhorn", row["proposed_change"])
        self.assertEqual(row["proposed_change"], "Reuse Sinkhorn FP32 quotients. " + "x" * 200)
        self.assertNotIn("private", str(row))
        for missing in ({}, {"t55": dict(entry, sha256="stale")}, {"t55": dict(entry, hypothesis=None)}):
            self.assertNotIn("proposed_change", portfolio.effects(status, missing)[0])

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

    def test_both_windows_use_the_same_recorded_gate_and_keep_reasons(self):
        a = dict(id="t1", stage="preflight", sha256="a", parent="base", decision="keep")
        b = dict(id="t2", stage="verify", sha256="a", parent="base", decision="rejected",
                 gate=.006, windows=[
                     dict(control_ms=1000, candidate_ms=995, variation=.001, reasons=["steady_gain"]),
                     dict(control_ms=1010, candidate_ms=1006, variation=.006, reasons=["steady_gain", "B3_memory"])])
        row, = portfolio.effects(dict(analysis_parent="base", history=[a, b]))
        self.assertEqual(row["reason"], "steady_gain, B3_memory")
        self.assertEqual(row["abba_shared_gate"], .006)
        self.assertEqual(row["abba_required_ms"], [6, 6.06])
        self.assertEqual(row["abba_saved_ms"], [5, 4])
        self.assertEqual(row["outcome"], "rejected")

    def test_distinguish_same_anchor_from_public_matching_proposals_only(self):
        a = dict(id="t1", stage="preflight", sha256="a", parent="base", direction="repeat")
        b = dict(a, id="t2", sha256="b")
        entries = {e["id"]: dict(parent_sha256="base", sha256=e["sha256"], review="private",
                                 hypothesis=dict(mechanism=note))
                   for e, note in ((a, "share"), (b, "share and reuse quotients"))}
        status = dict(analysis_parent="base", history=[a, b])
        rows = portfolio.effects(status, entries)
        self.assertEqual([r["proposed_change"] for r in rows], ["share", "share and reuse quotients"])
        self.assertNotIn("private", str(rows))
        entries["t1"]["parent_sha256"] = "other"
        entries["t2"]["sha256"] = "other"
        for row in portfolio.effects(status, entries):
            self.assertNotIn("proposed_change", row)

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

    def test_scoped_report_reference_survives_verification_and_old_notes(self):
        from graph_rsi.memory import bank
        from graph_rsi.tools import research
        from graph_rsi.experiment.records import save, sha
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out, old, mem = root / "current", root / "prior", root / "memory"
            out.mkdir()
            old.mkdir()
            scope = "a" * 64
            report = "文件 /hp/a.py:152\n\n" + "原始报告\n" * 1500
            trial = dict(id="t02", stage="preflight", sha256="b"*64, parent="", decision="keep",
                         metrics=dict(step_ms=99), hypothesis=dict(report=report))
            verify = dict(trial, id="t03", stage="verify", decision="accepted", hypothesis={}, metrics=dict(gain=.01))
            events = [trial, verify]
            save(old / "mission.json", dict(device=dict(scope=scope)))
            save(old / "campaign.json", dict(closed=True, events=events))
            note = dict(trial_id="t03", claim="复验通过", trigger="整网", limits="当前配方")
            legacy = dict(trial, id="t01", hypothesis={}, decision="discard")
            bank.commit(mem, scope, [legacy], [dict(note, trial_id="t01", mechanism="原有方法", claim="初筛落选")])
            saved, = bank.commit(mem, scope, events, [note])
            self.assertEqual(saved["report_ref"], dict(candidate_id="t02", sha256=sha(report.encode())))
            self.assertNotIn("mechanism", saved)
            self.assertNotIn("原始报告", str(saved))
            lessons = bank.history(mem, scope)
            self.assertEqual(lessons[-1]["mechanism"], "原有方法")
            self.assertEqual(bank.search(mem, scope)["items"][0]["report_ref"], saved["report_ref"])
            self.assertEqual(research.outcomes(out, scope, "", lessons)[0]["report"], report)
            self.assertEqual(research.outcomes(out, scope, "d"*64, lessons), [])
            self.assertEqual(research.outcomes(out, "f"*64, "", lessons), [])
            trial["hypothesis"]["report"] = "changed"
            save(old / "campaign.json", dict(closed=True, events=events))
            self.assertNotIn("report", research.outcomes(out, scope, "", lessons)[0])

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
