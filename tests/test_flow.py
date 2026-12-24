"""Exercise the actual CLI, worktrees, role handoffs and ABBA gate without Codex or NPUs."""

import contextlib
import io
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from graph_rsi.__main__ import main
from graph_rsi.agents import save, validate, ACTIONS
from graph_rsi.experiment import clone, git, head, promote, scope_error, snapshot
from graph_rsi.flow import required_fixes


def feature(name):
    return dict(title=name, source="compiler.py", opportunity="reduce copies",
                change="simplify FX", validation="test both branches")


class FlowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.hp, self.out = Path(temp.name) / "hp", Path(temp.name) / "run"
        self.file = Path("hyper_parallel/compile/compiler.py")
        (self.hp / self.file).parent.mkdir(parents=True)
        (self.hp / self.file).write_text("# original\n")
        self.config = self.hp / "config.yaml"
        self.config.write_text("training: {}\n")
        git(self.hp, "init", "-q")
        git(self.hp, "add", ".")
        git(self.hp, "-c", "user.name=Test", "-c", "user.email=test@localhost",
            "-c", "commit.gpgSign=false", "commit", "-qm", "initial")
        self.original = head(self.hp)
        self.plan = [feature(f"F{i}") for i in range(1, 6)]
        self.actions, self.runs = [], []
        self.real_run = subprocess.run

    def launch(self, *args):
        with (patch("subprocess.run", side_effect=self.dispatch),
              contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())):
            return main(["--hp", str(self.hp), "--out", str(self.out),
                         "--config", str(self.config), *args])

    def dispatch(self, cmd, **kwargs):
        if cmd[0] == "git":
            return self.real_run(cmd, **kwargs)
        cwd = Path(kwargs["cwd"])
        if cmd[0] == "codex":
            dest = Path(cmd[cmd.index("--output-last-message") + 1])
            stage = dest.stem
            self.assertEqual(cmd[cmd.index("--sandbox") + 1],
                             "workspace-write" if stage == "develop" else "read-only")
            context = json.loads(kwargs["input"].decode().splitlines()[-1])
            self.actions.append((stage, context))
            save(dest, self.respond(stage, cwd, context))
        elif len(cmd) > 1 and Path(cmd[1]).name == "measure.py":
            run = Path(cmd[-1])
            self.runs.append(run.name)
            ms = 100 if run.name.startswith("A") or cwd.parent.name == "feature-2-v0" else 95
            rows = [dict(step=i, ms=ms, loss=1, input="same", peak_bytes=10,
                         reserved_bytes=12, fx=run.name[0], grad_norm=0.1, sample=[1]) for i in range(1, 31)]
            for rank in range(8):
                save(run / f"rank-{rank}.json", rows)
        else:
            return self.real_run(cmd, **kwargs)
        return subprocess.CompletedProcess(cmd, 0)

    def respond(self, stage, cwd, data):
        if stage == "plan":
            return dict(features=self.plan)
        name = data.get("feature", {}).get("title")
        if stage == "develop":
            with (cwd / self.file).open("a") as stream:
                stream.write(f"# {name} try {len(data['history']) + 1}\n")
            return dict(ready=True, change="updated", checks="unit", limitations="none")
        if stage == "review":
            if name == "F1" and not data["required_fixes"]:
                return dict(inspection="checked", findings=[dict(location="compiler.py", issue=s, evidence=s, fix=s)
                                      for s in ("needed", "dismissed")])
            return dict(inspection="checked", findings=[])
        if stage == "adjudicate":
            return dict(decisions=[dict(id=f["id"], required=f["issue"] == "needed" and not data["required_fixes"], reason="verified")
                                   for f in data["findings"]])
        if stage == "diagnose":
            return dict(attempted="two", limits="no faster", evidence="ABBA", next="change scope")
        if stage == "redesign":
            self.assertEqual(data["latest"]["limits"]["limits"], "no faster")
            self.assertNotIn("F2", (cwd / self.file).read_text())
            return dict(reason="new approach", feature=feature("replacement"))
        self.fail(stage)

    def test_loop(self):
        self.assertEqual(self.launch("--attempts", "2"), 0)
        self.assertEqual([s for s, _ in self.actions[:11]], [
            "plan", "develop", "review", "adjudicate", "develop", "review", "adjudicate",
            "develop", "develop", "diagnose", "redesign"])
        self.assertEqual([f["issue"] for f in self.actions[4][1]["required_fixes"]], ["needed"])
        self.assertNotIn("dismissed", str(self.actions[4][1]))
        self.assertEqual([f["id"] for f in self.actions[6][1]["findings"]], ["R1-1"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 8)
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(len(summary["accepted"]), 5)
        self.assertEqual(summary["best"], head(self.out / "best"))
        combined = (self.out / "accepted.patch").read_text()
        for name in ["F1 try 2", "replacement", "F3", "F4", "F5"]:
            self.assertIn(name, combined)
        self.assertNotIn("F2", combined)
        git(self.hp, "apply", "--check", str(self.out / "accepted.patch"))
        self.assertEqual(self.original, head(self.hp))
        self.assertEqual(git(self.hp, "status", "--porcelain"), b"")

    def test_exhausted_budget_keeps_next_design_and_continues(self):
        self.assertEqual(self.launch("--attempts", "2", "--redesigns", "0"), 1)
        report = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(report["pending"][0]["next"]["feature"]["title"], "replacement")
        self.assertEqual(len(report["accepted"]), 4)

    def test_plan_only(self):
        self.assertEqual(self.launch("--plan-only"), 0)
        self.assertEqual([s for s, _ in self.actions], ["plan"])
        self.assertFalse(self.runs)

    def test_gain_on_last_performance_try_can_still_be_fixed(self):
        original = self.respond

        def delayed(stage, cwd, data):
            answer = original(stage, cwd, data)
            if stage == "develop" and data["feature"]["title"] == "F1" and not data["history"]:
                answer.update(ready=False, limitations="local checks failed")
            if stage == "develop" and data["feature"]["title"] == "F2":
                raise RuntimeError("stop after the first feature")
            return answer

        self.respond = delayed
        self.assertEqual(self.launch("--attempts", "2"), 2)
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        self.assertIn("F1 try 3", (self.out / "accepted.patch").read_text())

    def test_duplicate_plan_never_reaches_developer(self):
        self.plan[-1] = feature("5. F1")
        self.assertEqual(self.launch(), 2)
        self.assertEqual(len(self.actions), 1)

    def test_incomplete_or_fabricated_verdict_fails_closed(self):
        for ids in (["R1"], ["R1", "R1"], ["R1", "R3"]):
            with self.assertRaises(ValueError):
                required_fixes([dict(id="R1"), dict(id="R2")],
                               [dict(id=i, required=False) for i in ids])
        with self.assertRaises(ValueError):
            validate(dict(decisions=[dict(id="R1", reason="ok", required="false")]),
                     ACTIONS["adjudicate"][1], "lead")

    def test_unmeasured_edits_and_recipe_changes_cannot_be_promoted(self):
        self.out.mkdir()
        best = clone(self.hp, self.out)
        src = self.out / "src"
        git(best, "worktree", "add", "--detach", "-q", str(src))
        (src / self.file).write_text("# measured\n")
        patch_bytes = snapshot(src, self.original)
        self.assertFalse(scope_error(src))
        (src / self.file).write_text("# changed after measurement\n")
        with self.assertRaises(RuntimeError):
            promote(best, src, self.original, patch_bytes, "invalid")
        (src / "config.yaml").write_text("changed\n")
        snapshot(src, self.original)
        self.assertIn("config.yaml", scope_error(src))
        self.assertEqual(head(best), self.original)

    def test_failed_control_stops_before_review(self):
        dispatch = self.dispatch

        def broken_control(cmd, **kwargs):
            if len(cmd) > 1 and Path(cmd[1]).name == "measure.py":
                self.assertEqual(Path(cmd[-1]).name, "A1")
                return subprocess.CompletedProcess(cmd, 1)
            return dispatch(cmd, **kwargs)

        self.dispatch = broken_control
        self.assertEqual(self.launch(), 2)
        self.assertEqual([s for s, _ in self.actions], ["plan", "develop"])
        self.assertFalse((self.out / "accepted.patch").exists())
