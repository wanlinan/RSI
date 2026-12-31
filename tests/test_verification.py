"""End-to-end smoke tests for the isolated runner and read-only evidence checks."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import verification as v


class Verification(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        for directory in ("inbox", "workspace/project", "acceptance/scripts", "acceptance/configs"):
            (self.root / directory).mkdir(parents=True)
        self.request = dict(round=1, attempt=2, requirements=[dict(id="R")], regression_requirements=["S"])
        v.write(self.root / "inbox/request.json", self.request)
        self.plan = self.root / "acceptance/plan.json"
        self.out = v.output_dir(self.root, self.request)
        self.first = dict(id="first", script="a.py", assertions=[dict(requirement="R", line="updated")])
        self.second = dict(id="second", script="b.py", exclusive=True, depends_on=["first"],
                           assertions=[dict(requirement="S", metric="loss", op="le", value=0.1)])
        self.a = self.root / "acceptance/scripts/a.py"
        self.b = self.root / "acceptance/scripts/b.py"
        self.a.write_text("print('updated')\n", encoding="utf-8")
        self.b.write_text("print('RSI_METRICS {\"loss\":0.05}')\n", encoding="utf-8")
        self.prepare()

    def prepare(self):
        v.write(self.plan, dict(version=1, checks=[self.second, self.first]))

    def collect(self):
        return v.collect(self.root, self.request, {"R", "S"})

    def run_plan(self, **kwargs):
        with redirect_stdout(io.StringIO()):
            return v.run(self.root, **kwargs)

    def test_cli_and_read_only_replay(self):
        result = subprocess.run([sys.executable, "-B", v.__file__, "--jobs", "2"], cwd=self.root,
                                capture_output=True, text=True, timeout=20)
        self.assertEqual(result.returncode, 0, result.stderr)
        with patch.object(v, "execute", side_effect=AssertionError("must not execute checks")):
            self.assertEqual(self.run_plan(resume=True), 0)
            self.assertEqual([c["id"] for c in self.collect()], ["R", "S"])
        runs = (self.root / "experiments/metrics.jsonl").read_text().splitlines()
        original, cached = map(json.loads, runs)
        self.assertEqual(original["checks"]["first"]["status"], "passed")
        self.assertGreaterEqual(original["checks"]["first"]["started_at"], original["started_at"])
        self.assertGreaterEqual(original["checks"]["second"]["started_at"], original["checks"]["first"]["started_at"])
        self.assertEqual(cached["checks"]["first"], dict(status="cached", seconds=0))
        self.assertNotIn("command", runs[0])
        self.assertNotIn("RSI_METRICS", runs[0])
        (self.out / "first.log").write_text("replaced")
        with self.assertRaises(ValueError):
            self.collect()
        self.assertEqual(self.run_plan(resume=True), 0)
        (self.root / "workspace/project/new.py").write_text("changed")
        with self.assertRaisesRegex(ValueError, "stale"):
            self.collect()

    def test_dependency_closure_partial_and_revision_isolation(self):
        self.assertEqual(self.run_plan(only=["first"]), 0)
        with self.assertRaisesRegex(ValueError, "Partial"):
            self.collect()
        self.assertEqual(self.run_plan(only=["second"], resume=True), 0)
        self.assertEqual(len(self.collect()), 2)
        v.write(self.root / "inbox/request.json", dict(self.request, attempt=3))
        with self.assertRaisesRegex(ValueError, "stale"):
            self.collect()

    def test_wrong_numeric_result_despite_success_exit(self):
        self.b.write_text("print('RSI_METRICS {\"loss\":0.2}')\n")
        self.assertEqual(self.run_plan(), 1)
        path = self.out / "results.json"
        data = v.read(path)
        row = data["checks"]["second"]
        self.assertEqual(row["exit_code"], 0)
        row["passed"] = row["assertions"][0]["passed"] = True
        v.write(path, data)
        with self.assertRaisesRegex(ValueError, "Unverified"):
            self.collect()

    def test_invalid_plans(self):
        for field, value in [("depends_on", ["second"]), ("depends_on", ["unknown"]), ("args", "no"),
                             ("script", "../a.py"), ("id", "Second"), ("id", "../escape"), ("timeout", 0),
                             ("assertions", []), ("assertions", [dict(requirement="U", line="ok")])]:
            with self.subTest(field=field):
                bad = {**self.first, field: value}
                v.write(self.plan, dict(version=1, checks=[bad, self.second]))
                with self.assertRaises(ValueError):
                    self.run_plan()

    def test_timeout_and_failure_skip_dependents(self):
        self.first["timeout"] = 1
        self.prepare()
        for script, timeout in [("raise SystemExit(2)", False), ("import time\ntime.sleep(6)", True)]:
            self.a.write_text(script)
            self.assertEqual(self.run_plan(), 1)
            rows = v.read(self.out / "results.json")["checks"]
            self.assertIs(rows["first"]["timeout"], timeout)
            self.assertIn("skipped", rows["second"])
            self.assertFalse((self.out / "second.log").exists())
            record = json.loads((self.root / "experiments/metrics.jsonl").read_text().splitlines()[-1])
            self.assertEqual(record["status"], "failed")
            self.assertEqual(record["checks"]["first"]["status"], "timeout" if timeout else "failed")
            self.assertEqual(record["checks"]["second"], dict(status="skipped", seconds=0))

    def test_parallel_independent_checks_and_exclusive_barrier(self):
        import threading
        gate = threading.Barrier(2, timeout=4)
        completed = []
        check = dict(self.first, id="peer")
        v.write(self.plan, dict(version=1, checks=[self.first, check, self.second]))
        execute = v.execute

        def observe(root, out, spec):
            if spec.get("exclusive"):
                self.assertEqual(set(completed), {"peer", "first"})
            else:
                gate.wait()
            result = execute(root, out, spec)
            completed.append(spec["id"])
            return result

        with patch.object(v, "execute", side_effect=observe):
            self.assertEqual(self.run_plan(jobs=3), 0)
        self.assertIn("peer.log", self.collect()[0]["detail"])

    def test_reject_changes_during_run(self):
        self.a.write_text("from pathlib import Path\nPath('dirty').write_text('oops')\nprint('updated')")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.run_plan()
