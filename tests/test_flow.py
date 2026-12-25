import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import rsi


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
            if role == "develop":
                n = len(context["history"]) + 1
                if n == 2:
                    self.assertIn("AssertionError", context["history"][-1]["failed_check"]["tail"])
                if n == 3:
                    self.assertFalse(context["history"][-1]["review"]["approve"])
                (repo / "value").write_text(str(n))
                (repo / "new.bin").write_bytes(b"\0abc")
            if role == "review":
                self.assertFalse((repo / "generated").exists())
                return dict(report="review", approve=(repo / "value").read_text() == "3")
            return dict(report="ok")

        with patch("rsi.agent", fake):
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 3, 30), 0)
        self.assertEqual(calls, ["intake", "develop", "develop", "review", "develop", "review"])
        self.assertEqual((self.repo / "value").read_text(), "0")
        rsi.git(self.repo, "apply", str(self.out / "accepted.patch"))
        self.assertEqual((self.repo / "value").read_text(), "3")
        self.assertEqual((self.repo / "new.bin").read_bytes(), b"\0abc")

    def test_exhausted(self):
        with patch("rsi.agent", return_value={"report": "ok"}) as agent:
            self.assertEqual(rsi.run(self.repo, self.task, self.out, 1, 30), 1)
            self.assertEqual(agent.call_count, 2)
        self.assertFalse((self.out / "accepted.patch").exists())

    def test_invalid_task(self):
        for checks in [[], ["echo"], [[]]]:
            path = self.out / "input"
            rsi.save(path, dict(requirement="x", checks=checks))
            with self.assertRaises(ValueError):
                rsi.load_task(path)

    def test_invalid_approval(self):
        rsi.save(self.out / "review.json", dict(report="ok", approve="false"))
        with patch("subprocess.run"), self.assertRaises(ValueError):
            rsi.agent("review", self.repo, self.out, {}, 30)

    def test_timeout(self):
        failure = rsi.check(self.repo, [[sys.executable, "-c", "import time; time.sleep(5)"]],
                            self.out, 0.1)
        self.assertEqual(failure["exit"], "timeout")
