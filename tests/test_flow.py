"""Exercise the actual CLI, worktrees, role handoffs and ABBA gate without Codex or NPUs."""

import contextlib
import io
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from graph_rsi.__main__ import main
from graph_rsi.agents import save, validate, ACTIONS
from graph_rsi.experiment import clone, git, head, promote, scope_error, snapshot
from graph_rsi.flow import required_fixes


class FlowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.hp, self.out = Path(temp.name) / "hp", Path(temp.name) / "run"
        home = Path(temp.name) / "codex"
        home.mkdir()
        env = patch("os.environ", dict(os.environ, CODEX_HOME=str(home)))
        env.start()
        self.addCleanup(env.stop)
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
        self.actions, self.runs, self.profiles = [], [], []
        self.misses = 0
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
            self.assertTrue(self.profiles, "the first model call must follow baseline profiling")
            self.assertLess(len(self.actions), 50, "unexpected unbounded loop in test fixture")
            self.assertEqual(cmd[cmd.index("--sandbox") + 1],
                             "workspace-write" if stage == "develop" else "read-only")
            context = json.loads(kwargs["input"].decode().splitlines()[-1])
            self.actions.append((stage, context))
            thread = cmd[-2] if "resume" in cmd else str(uuid4())
            event = dict(type="thread.started", thread_id=thread)
            kwargs["stdout"].write((json.dumps(event) + "\n").encode())
            save(dest, self.respond(stage, cwd, context))
        elif len(cmd) > 1 and Path(cmd[1]).name == "measure.py" and cmd[-1] == "--profile":
            out = Path(cmd[-2])
            self.assertEqual(cwd, self.out / "best")
            self.profiles.append(head(cwd))
            (out / "rank-0.fx.py").write_text("# baseline graph\n")
            for rank in range(8):
                root = out / "profile" / f"rank_{rank}" / "sample" / "ASCEND_PROFILER_OUTPUT"
                root.mkdir(parents=True)
                (root / "kernel_details.csv").write_text(
                    "Step Id,Type,Start Time(us),Duration(us)\n9,MatMul,1000,10\n10,hcom_allGather_,2000,5\n")
        elif len(cmd) > 1 and Path(cmd[1]).name == "measure.py":
            run = Path(cmd[-1])
            self.runs.append(run.name)
            no_gain = (len(self.runs) <= 4 * self.misses
                       or "F2 try" in (cwd / self.file).read_text(encoding="utf-8"))
            ms = 100 if run.name.startswith("A") or no_gain else 95
            rows = [dict(step=i, ms=ms, loss=1, input="same", peak_bytes=10,
                         reserved_bytes=12, fx=run.name[0], grad_norm=0.1, sample=[1]) for i in range(1, 31)]
            for rank in range(8):
                save(run / f"rank-{rank}.json", rows)
        else:
            self.fail(f"Unexpected external command {cmd[0]}")
        return subprocess.CompletedProcess(cmd, 0)

    def respond(self, stage, cwd, data):
        name = data.get("feature", {}).get("title")
        if stage == "plan":
            self.assertIn("MatMul", str(data["profile"]))
            return dict(analysis="MatMul in baseline", opportunity="shorten critical path",
                        change="reuse activations", validation="measure ABBA")
        if stage == "develop":
            self.assertEqual(data["plan"]["change"], "reuse activations")
            with (cwd / self.file).open("a", encoding="utf-8") as stream:
                stream.write(f"# {name} try {len(data['history']) + 1}\n")
            return dict(ready=True, change="updated", checks="unit", limitations="none")
        if stage == "review":
            if name == "F1" and not data["required_fixes"]:
                return dict(inspection="checked", findings=[dict(location="compiler.py", issue=s, evidence=s, fix=s)
                                      for s in ("needed", "dismissed")])
            return dict(inspection="checked", findings=[])
        if stage == "adjudicate":
            self.assertTrue(data["findings"])
            return dict(decisions=[dict(id=f["id"], required=f["issue"] == "needed" and not data["required_fixes"], reason="verified")
                                   for f in data["findings"]])
        if stage == "diagnose":
            return dict(attempted="two", limits="no faster", evidence="ABBA", next="change scope")
        self.fail(stage)

    def test_only_confirmed_fixes_return_and_old_findings_must_be_closed(self):
        self.assertEqual(self.launch("--task", "F1"), 0)
        self.assertEqual([s for s, _ in self.actions], ["plan"] + ["develop", "review", "adjudicate"] * 2)
        self.assertEqual([f["issue"] for f in self.actions[4][1]["required_fixes"]], ["needed"])
        self.assertNotIn("dismissed", str(self.actions[4][1]))
        self.assertEqual([f["id"] for f in self.actions[6][1]["findings"]], ["R1-1"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        self.assertIn("F1 try 2", (self.out / "accepted.patch").read_text())

    def test_in_order_tasks_without_findings_skip_lead_even_after_failure(self):
        self.assertEqual(self.launch("--attempts", "2", "--task", "F3", "--task", "F2", "--task", "F4"), 1)
        self.assertEqual([s for s, _ in self.actions], [
            "plan", "develop", "review", "plan", "develop", "plan", "develop", "diagnose",
            "plan", "develop", "review"])
        self.assertEqual([c["feature"]["title"] for s, c in self.actions if s == "develop"],
                         ["F3", "F2", "F2", "F4"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 4)
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual([item["slot"] for item in summary["accepted"]], [1, 3])
        first = summary["accepted"][0]["commit"]
        self.assertEqual(self.profiles, [self.original, first, first])
        pending, = summary["pending"]
        self.assertEqual(pending["slot"], 2)
        self.assertEqual(pending["feature"]["title"], "F2")
        limits = self.out / "private" / "developer" / "feature-2" / "try-2" / "diagnose.json"
        self.assertEqual(Path(pending["limits"]), limits)
        self.assertEqual(json.loads(limits.read_text(encoding="utf-8"))["limits"], "no faster")
        self.assertEqual(self.role_thread(2, 2, "diagnose"), self.role_thread(2, 1, "develop"))
        self.assertEqual(summary["best"], head(self.out / "best"))
        combined = (self.out / "accepted.patch").read_text()
        for name in ["F3", "F4"]:
            self.assertIn(name, combined)
        self.assertNotIn("F2", combined)
        git(self.hp, "apply", "--check", str(self.out / "accepted.patch"))
        self.assertEqual(self.original, head(self.hp))
        self.assertEqual(git(self.hp, "status", "--porcelain"), b"")

    def test_lead_only_adjudicates_findings(self):
        self.assertEqual([stage for stage, (role, _) in ACTIONS.items() if role == "lead"], ["adjudicate"])

    def role_thread(self, slot, attempt, stage):
        role = ACTIONS[stage][0]
        root = self.out / "private" / role / f"feature-{slot}" / f"try-{attempt}"
        for suffix in ("input.json", "json", "prompt.txt", "log", "schema.json"):
            self.assertTrue((root / f"{stage}.{suffix}").is_file(), (root, stage, suffix))
        event = json.loads((root / f"{stage}.events.jsonl").read_text())
        return event["thread_id"]

    def ledger(self, root=None):
        path = (root or self.out / "public") / "history.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_same_title_in_next_slot_starts_three_fresh_conversations(self):
        self.assertEqual(self.launch("--task", "F1", "--task", "F1"), 0)
        used = set()
        for slot in (1, 2):
            self.assertEqual(self.role_thread(slot, 1, "plan"), self.role_thread(slot, 1, "develop"))
            for stage in ("develop", "review", "adjudicate"):
                thread = self.role_thread(slot, 1, stage)
                self.assertEqual(thread, self.role_thread(slot, 2, stage))
                self.assertNotIn(thread, used)
                used.add(thread)
        self.assertEqual(len(used), 6)
        public = self.out / "public"
        history = self.ledger()
        self.assertEqual([entry["status"] for entry in history], ["revision_required", "accepted"] * 2)
        for secret in (*used, "dismissed"):
            self.assertNotIn(secret, str(history))
        for pattern in ("*.events.jsonl", "*.input.json", "*.prompt.txt", "session.json", "review.json"):
            self.assertFalse(list(public.rglob(pattern)))

    def test_developer_plans_from_profile_and_retries_until_measured_gain_by_default(self):
        self.misses = 4
        self.assertEqual(self.launch(), 0)
        self.assertEqual(self.profiles, [self.original])
        self.assertEqual([s for s, _ in self.actions], ["plan", "develop"] * 5 + ["review"])
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 5)
        feature = self.out / "public" / "feature-1"
        self.assertTrue((feature / "baseline" / "summary.json").is_file())
        developer = self.role_thread(1, 1, "plan")
        for n in range(1, 6):
            for stage in ("plan", "develop"):
                self.assertEqual(self.role_thread(1, n, stage), developer)
            trial = feature / f"try-{n}"
            self.assertTrue((trial / "change.patch").stat().st_size)
            for label in ("A1", "B1", "B2", "A2"):
                self.assertTrue((trial / label / "rank-7.json").is_file())
            result = json.loads((trial / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(result["passed"], n == 5)
            if n < 5:
                self.assertTrue(self.actions[n * 2][1]["history"])
        self.assertNotEqual(self.role_thread(1, 5, "review"), developer)
        self.assertEqual([entry["status"] for entry in self.ledger()], ["failed"] * 4 + ["accepted"])

    def test_shared_experiment_log_across_runs_preserves_private_threads(self):
        root = self.out.parent / "experiments"
        threads = set()
        for name in ("first", "second"):
            self.out = self.out.parent / name
            self.assertEqual(self.launch("--task", "F3", "--history-dir", str(root)), 0)
            self.assertEqual(Path(self.actions[-3][1]["experiment_log"]), root / "history.jsonl")
            thread = self.role_thread(1, 1, "plan")
            self.assertNotIn(thread, threads)
            threads.add(thread)
            trial = root / "runs" / name / "feature-1" / "try-1"
            record = json.loads((trial / "experiment.json").read_text(encoding="utf-8"))
            self.assertEqual(self.ledger(root)[-1], record)
            self.assertEqual(Path(record["directory"]), trial)
            self.assertTrue(record["result"]["passed"])
        self.assertEqual(len(self.ledger(root)), 2)
        self.assertFalse(list(root.rglob("*.input.json")))

    def test_task_file_preserves_details_and_evidence_during_planning(self):
        tasks = self.hp.parent / "plan.json"
        evidence = self.hp.parent / "profile.md"
        feature = dict(title="F3", change="reuse", validation="check gradients")
        save(tasks, dict(features=[feature]))
        evidence.write_text("hotspot", encoding="utf-8")
        self.assertEqual(self.launch("--tasks", str(tasks), "--evidence", str(evidence)), 0)
        self.assertEqual([stage for stage, _ in self.actions], ["plan", "develop", "review"])
        self.assertEqual(self.actions[0][1]["feature"], feature)
        self.assertEqual(self.actions[0][1]["evidence"], "hotspot")
        self.assertEqual(json.loads((self.out / "tasks.json").read_text()), dict(features=[feature]))

    def test_invalid_task_file_or_mixed_inputs_stop_before_cloning(self):
        path = self.hp.parent / "tasks.json"
        for data in ({}, dict(features=[]), dict(features=[{"title": "F1"}, {"title": " "}])):
            save(path, data)
            with self.assertRaises(SystemExit):
                self.launch("--tasks", str(path))
        save(path, dict(features=[dict(title="F1")]))
        with self.assertRaises(SystemExit):
            self.launch("--tasks", str(path), "--task", "F2")
        self.assertFalse(self.out.exists())
        self.assertFalse(self.actions)

    def test_explicit_blank_task_does_not_call_agents(self):
        for args in (["--task", "  "], ["--task", "F1", "--task", "  "]):
            with self.subTest(args=args), self.assertRaises(SystemExit) as error:
                self.launch(*args)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.actions)

    def test_review_budget_exhausted_keeps_unresolved_findings(self):
        self.assertEqual(self.launch("--task", "F1", "--attempts", "1"), 1)
        self.assertEqual([s for s, _ in self.actions], ["plan", "develop", "review", "adjudicate", "diagnose"])
        summary = json.loads((self.out / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["pending"][0]["required_fixes"], ["R1-1"])
        self.assertNotIn("dismissed", str(summary))
        self.assertEqual(summary["best"], self.original)
        self.assertFalse((self.out / "accepted.patch").exists())

    def test_gain_on_last_performance_try_can_still_be_fixed(self):
        original = self.respond

        def delayed(stage, cwd, data):
            answer = original(stage, cwd, data)
            if stage == "develop" and data["feature"]["title"] == "F1" and not data["history"]:
                answer.update(ready=False, limitations="local checks failed")
            return answer

        self.respond = delayed
        self.assertEqual(self.launch("--task", "F1", "--attempts", "2"), 0)
        self.assertEqual(self.runs, ["A1", "B1", "B2", "A2"] * 2)
        self.assertIn("F1 try 3", (self.out / "accepted.patch").read_text())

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
            if len(cmd) > 1 and Path(cmd[1]).name == "measure.py" and "--profile" not in cmd:
                self.assertEqual(Path(cmd[-1]).name, "A1")
                return subprocess.CompletedProcess(cmd, 1)
            return dispatch(cmd, **kwargs)

        self.dispatch = broken_control
        self.assertEqual(self.launch("--task", "F1"), 2)
        self.assertEqual([s for s, _ in self.actions], ["plan", "develop"])
        self.assertEqual([entry["status"] for entry in self.ledger()], ["aborted"])
        self.assertFalse((self.out / "accepted.patch").exists())

    def test_missing_profiler_data_stops_before_planning(self):
        dispatch = self.dispatch

        def incomplete_profile(cmd, **kwargs):
            if "--profile" in cmd:
                return subprocess.CompletedProcess(cmd, 0)
            return dispatch(cmd, **kwargs)

        self.dispatch = incomplete_profile
        self.assertEqual(self.launch("--task", "F1"), 2)
        self.assertEqual(self.actions, [])
        self.assertEqual(self.runs, [])
