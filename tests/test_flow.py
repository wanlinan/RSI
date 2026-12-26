import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rsi


SCRIPT = """\
import json
import os
from pathlib import Path

value = int(Path("value").read_text())
Path("acceptance-only.txt").write_text("scratch")
rows = [dict(id="C1", passed=value >= 2, evidence=f"value={value}")]
Path(os.environ["RSI_RESULTS"]).write_text(json.dumps(rows), encoding="utf8")
"""


def intake(script=SCRIPT):
    return dict(report="plan", criteria=["value >= 2"], script=script)


def development():
    return dict(report="changed")


def review(ctx, findings, fixed=True, maintain=False):
    return dict(report="review", findings=findings,
                assessment=[dict(passed=True, evidence="test")],
                verification=[dict(id=k, fixed=fixed, evidence="source") for k in ctx["required"]],
                reconsideration=[dict(id=k, maintain=maintain, reason="evidence") for k in ctx["disputed"]])


def ruling(ctx, accept):
    return dict(report="decision", decisions=[
        dict(id=k, accept=accept, reason="scope") for k in ctx["proposals"]])


class Workflow(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.repo = root / "source"
        self.out = root / "out"
        self.repo.mkdir()
        self.out.mkdir()
        rsi.git(self.repo, "init", "-q")
        (self.repo / "value").write_text("0")
        rsi.git(self.repo, "add", ".")
        rsi.git(self.repo, "-c", "user.name=test", "-c", "user.email=test@example.org",
                "commit", "-qm", "base")
        self.task = dict(requirement="value >= 2")

    def test_feedback_and_delivery(self):
        calls = []

        def fake(role, repo, folder, context, timeout):
            calls.append(role)
            if role == "intake":
                return intake()
            if role == "adjudicate":
                return ruling(context, True)
            if role == "develop":
                self.assertFalse((repo / "acceptance-only.txt").exists())
                n = len(context["history"]) + 1
                if n == 2:
                    self.assertFalse(context["history"][-1]["acceptance"]["passed"])
                if n == 3:
                    self.assertIn("R2-P1-1", context["required"])
                (repo / "value").write_text(str(n))
                (repo / "new.bin").write_bytes(b"\0abc")
                return development()
            if role == "review":
                self.assertTrue(context["acceptance"]["passed"])
                self.assertFalse((repo / "acceptance-only.txt").exists())
                return review(context, [] if (repo / "value").read_text() == "3" else ["fix"])
            self.fail(f"Unexpected role {role}")

        with patch("rsi.agent", fake):
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 3, 30), 0)
        self.assertEqual(calls, ["intake", "develop", "develop", "review", "adjudicate", "develop", "review"])
        self.assertEqual((self.repo / "value").read_text(), "0")
        self.assertFalse((self.out / "final/acceptance-only.txt").exists())
        rsi.git(self.repo, "apply", str(self.out / "accepted.patch"))
        self.assertEqual((self.repo / "value").read_text(), "3")
        self.assertEqual((self.repo / "new.bin").read_bytes(), b"\0abc")
        self.assertFalse((self.repo / "acceptance-only.txt").exists())

    def test_exhausted(self):
        with patch("rsi.agent", side_effect=[intake(), development()]) as agent:
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 1, 30), 1)
            self.assertEqual(agent.call_count, 2)
        self.assertFalse((self.out / "accepted.patch").exists())

    def test_invalid_task(self):
        for checks in [[], ["echo"], [[]]]:
            path = self.out / "input"
            rsi.save(path, dict(requirement="x", checks=checks))
            with self.assertRaises(ValueError):
                rsi.load_task(path)

    def test_invalid_assessment(self):
        response = review({"required": {}, "disputed": {}}, [])
        response["assessment"][0]["passed"] = "false"
        rsi.save(self.out / "review.json", response)
        with patch("subprocess.run"), self.assertRaises(ValueError):
            rsi.agent("review", self.repo, self.out, {}, 30)

    def test_mixed_then_recheck(self):
        calls = []

        def fake(role, repo, folder, ctx, timeout):
            calls.append(role)
            if role == "intake":
                return intake()
            self.assertEqual(ctx["plan"]["criteria"], ["value >= 2"])
            if role == "develop":
                n = calls.count(role)
                if n > 1:
                    self.assertEqual(list(ctx["required"]), ["R1-P1-1"])
                (repo / "value").write_text(str(n + 1))
                return development()
            if role == "adjudicate":
                result = ruling(ctx, True)
                result["decisions"][1]["accept"] = False
                return result
            n = calls.count(role)
            if n == 2:
                self.assertEqual(list(ctx["disputed"]), ["R1-P1-2"])
                self.assertEqual(list(ctx["queued"]), ["R1-P1-1"])
                self.assertEqual(calls.count("develop"), 1)
            return review(ctx, ["first", "second"] if n == 1 else [], fixed=n == 4)

        with patch("rsi.agent", fake):
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 3, 30), 0)
        self.assertEqual((self.out / "final/value").read_text(), "4")

    def test_dispute_never_delivers(self):

        def fake(role, repo, folder, ctx, timeout):
            if role == "review":
                return review(ctx, [] if ctx["disputed"] else ["bug"], maintain=True)
            if role == "adjudicate":
                return ruling(ctx, False)
            if role == "develop":
                (repo / "value").write_text("2")
                return development()
            return intake()

        with patch("rsi.agent", fake):
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 2, 30, passes=2), 1)
        self.assertFalse((self.out / "final").exists())
        self.assertIn("disputed", (self.out / "result.json").read_text())

    def test_unmet_criterion_blocks_delivery(self):
        bad = review({"required": {}, "disputed": {}}, [])
        bad["assessment"][0]["passed"] = False
        (self.repo / "value").write_text("2")
        rsi.git(self.repo, "-c", "user.name=test", "-c", "user.email=test@example.org",
                "commit", "-qam", "satisfy script")
        with patch("rsi.agent", side_effect=[intake(), development(), bad]):
            with self.assertRaisesRegex(ValueError, "Unmet criteria"):
                rsi.run(self.repo, self.task, self.out, 1, 30)
        self.assertFalse((self.out / "final").exists())

    def test_id_coverage(self):
        for rows in [[], [{"id": "other"}], [{"id": "a"}] * 2]:
            with self.assertRaises(ValueError):
                rsi.indexed(rows, {"a": {}})

    def test_cli_contract(self):
        task = rsi.load_task(Path(rsi.__file__).with_name("task.example.json"))
        self.assertEqual(set(task), {"requirement"})
        outputs = {
            "intake": intake(),
            "develop": development(),
            "review": review({"required": {}, "disputed": {}}, ["bug"]),
            "adjudicate": dict(report="fix", decisions=[dict(id="X", accept=True, reason="bug")]),
        }

        def cli(cmd, **kwargs):
            output = Path(cmd[cmd.index("-o") + 1])
            role = output.stem
            self.assertIn(rsi.ROLES[role], kwargs["input"].decode())
            schema = json.loads(Path(cmd[cmd.index("--output-schema") + 1]).read_text())
            self.assertEqual(set(schema["required"]), set(outputs[role]))
            rsi.save(output, outputs[role])

        with patch("subprocess.run", cli):
            for role, expected in outputs.items():
                self.assertEqual(rsi.agent(role, self.repo, self.out, {"task": task}, 30), expected)

    def test_invalid_acceptance_blocks_review(self):
        row = dict(id="C1", passed=True, evidence="value=2")
        cases = {
            "no-file": None,
            "missing-id": [],
            "duplicate": [row, row],
            "unknown": [dict(row, id="C2")],
            "no-evidence": [dict(row, evidence="  ")],
            "bad-boolean": [dict(row, passed="true")],
            "nonzero": [row],
        }
        for name, rows in cases.items():
            with self.subTest(case=name):
                out = self.out / name
                out.mkdir()
                script = "import os, pathlib\n"
                if rows is not None:
                    script += f'pathlib.Path(os.environ["RSI_RESULTS"]).write_text({json.dumps(rows)!r})\n'
                if name == "nonzero":
                    script += "raise SystemExit(7)\n"
                with patch("rsi.agent", side_effect=[intake(script), development()]) as agent:
                    self.assertEqual(rsi.run(self.repo, self.task, out, 1, 30), 1)
                    self.assertEqual(agent.call_count, 2)
                self.assertFalse((out / "accepted.patch").exists())
                result = json.loads((out / "result.json").read_text(encoding="utf8"))
                self.assertFalse(result["history"][0]["acceptance"]["passed"])
