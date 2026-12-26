import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rsi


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
        self.task = dict(requirement="value >= 2", checks=[[sys.executable, "-c",
            "open('generated','w').close(); assert int(open('value').read()) >= 2"]])

    def test_feedback_and_delivery(self):
        calls = []

        def fake(role, repo, folder, context, timeout):
            calls.append(role)
            if role == "intake":
                return dict(report="plan", criteria=["value >= 2"])
            if role == "adjudicate":
                return ruling(context, True)
            if role == "develop":
                n = len(context["history"]) + 1
                if n == 2:
                    self.assertIn("AssertionError", context["history"][-1]["failed_check"]["tail"])
                if n == 3:
                    self.assertIn("R2-P1-1", context["required"])
                (repo / "value").write_text(str(n))
                (repo / "new.bin").write_bytes(b"\0abc")
            if role == "review":
                self.assertFalse((repo / "generated").exists())
                return review(context, [] if (repo / "value").read_text() == "3" else ["fix"])
            return dict(report="ok")

        with patch("rsi.agent", fake):
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 3, 30), 0)
        self.assertEqual(calls, ["intake", "develop", "develop", "review", "adjudicate", "develop", "review"])
        self.assertEqual((self.repo / "value").read_text(), "0")
        rsi.git(self.repo, "apply", str(self.out / "accepted.patch"))
        self.assertEqual((self.repo / "value").read_text(), "3")
        self.assertEqual((self.repo / "new.bin").read_bytes(), b"\0abc")

    def test_exhausted(self):
        with patch("rsi.agent", return_value={"report": "ok", "criteria": ["check"]}) as agent:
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
        self.task["checks"] = [[sys.executable, "-c", "pass"]]

        def fake(role, repo, folder, ctx, timeout):
            calls.append(role)
            if role == "intake":
                return dict(report="plan", criteria=["value >= 2"])
            self.assertEqual(ctx["plan"]["criteria"], ["value >= 2"])
            if role == "develop":
                n = calls.count(role)
                if n > 1:
                    self.assertEqual(list(ctx["required"]), ["R1-P1-1"])
                (repo / "value").write_text(str(n))
                return dict(report="changed")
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
        self.assertEqual((self.out / "final/value").read_text(), "3")

    def test_dispute_never_delivers(self):
        self.task["checks"] = [[sys.executable, "-c", "pass"]]

        def fake(role, repo, folder, ctx, timeout):
            if role == "review":
                return review(ctx, [] if ctx["disputed"] else ["bug"], maintain=True)
            if role == "adjudicate":
                return ruling(ctx, False)
            return dict(report="ok", criteria=["check"])

        with patch("rsi.agent", fake):
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 2, 30, passes=2), 1)
        self.assertFalse((self.out / "final").exists())
        self.assertIn("disputed", (self.out / "result.json").read_text())

    def test_unmet_criterion_blocks_delivery(self):
        self.task["checks"] = [[sys.executable, "-c", "pass"]]
        bad = review({"required": {}, "disputed": {}}, [])
        bad["assessment"][0]["passed"] = False
        with patch("rsi.agent", side_effect=[dict(criteria=["check"]), {}, bad]):
            with self.assertRaisesRegex(ValueError, "Unmet criteria"):
                rsi.run(self.repo, self.task, self.out, 1, 30)
        self.assertFalse((self.out / "final").exists())

    def test_id_coverage(self):
        for rows in [[], [{"id": "other"}], [{"id": "a"}] * 2]:
            with self.assertRaises(ValueError):
                rsi.indexed(rows, {"a": {}})

    def test_timeout(self):
        failure = rsi.check(self.repo, [[sys.executable, "-c", "import time; time.sleep(5)"]],
                            self.out, 0.1)
        self.assertEqual(failure["exit"], "timeout")
