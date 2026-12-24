"""Exercise role-specific Codex sessions without invoking the CLI."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from graph_rsi.agents import ask, save


class SessionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.calls = []
        self.session_maps = {}
        self.override = None
        cli = patch("graph_rsi.agents.subprocess.run", side_effect=self.codex)
        cli.start()
        self.addCleanup(cli.stop)

    def codex(self, cmd, **kwargs):
        self.assertEqual(cmd[:2], ["codex", "exec"])
        self.assertIn("--json", cmd)
        self.assertNotIn("--ephemeral", cmd)
        self.assertNotIn("--last", cmd)
        answer = Path(cmd[cmd.index("--output-last-message") + 1])
        stage = answer.stem
        self.assertEqual(cmd[cmd.index("--sandbox") + 1],
                         "workspace-write" if stage == "develop" else "read-only")
        context = json.loads(kwargs["input"].decode().splitlines()[-1])
        self.assertNotIn("sessions", context)
        responses = {
            "develop": dict(ready=True, change="reuse", checks="unit", limitations="none"),
            "review": dict(inspection="verified", findings=[]),
            "adjudicate": dict(decisions=[]),
            "diagnose": dict(attempted="reuse", limits="memory", evidence="ABBA", next="reduce"),
        }
        save(answer, responses[stage])
        resumed = "resume" in cmd
        self.assertEqual("--no-subagents" in cmd, not resumed)
        thread = cmd[-2] if resumed else str(uuid4())
        self.calls.append((stage, resumed, thread))
        events = [dict(type="turn.completed", usage={})]
        if self.override != "":
            events.insert(0, dict(type="thread.started", thread_id=self.override or thread))
        payload = "".join(json.dumps(event) + "\n" for event in events).encode()
        stream = kwargs.get("stdout")
        if hasattr(stream, "write"):
            stream.write(payload)
            payload = None
        return subprocess.CompletedProcess(cmd, 0, stdout=payload)

    def turn(self, slot, stage, attempt):
        feature = self.root / f"feature-{slot}-v0"
        src = feature / "src"
        src.mkdir(parents=True, exist_ok=True)
        output = feature if stage == "diagnose" else feature / f"try-{attempt}"
        output.mkdir(exist_ok=True)
        ask(stage, src, output, sessions=self.session_maps.setdefault(slot, {}),
            feature={"title": "same title"})

    def sessions(self, slot):
        path = self.root / f"feature-{slot}-v0" / "sessions.json"
        return json.loads(path.read_text(encoding="utf-8"))

    def test_retries_and_diagnosis_resume_only_the_matching_role_and_feature(self):
        seen = set()
        for slot in (1, 2):
            self.calls.clear()
            stages = ("develop", "review", "adjudicate")
            for attempt in (1, 2):
                for stage in stages:
                    self.turn(slot, stage, attempt)
            self.turn(slot, "diagnose", 2)
            developer, reviewer, lead = (call[2] for call in self.calls[:3])
            sessions = dict(developer=developer, reviewer=reviewer, lead=lead)
            self.assertEqual(self.sessions(slot), sessions)
            self.assertEqual(len(set(sessions.values())), 3)
            self.assertTrue(seen.isdisjoint(sessions.values()))
            seen.update(sessions.values())
            self.assertEqual(self.calls, [
                (stage, resume, thread)
                for resume in (False, True)
                for stage, thread in zip(stages, sessions.values())
            ] + [("diagnose", True, developer)])

    def test_unexpected_resume_id_cannot_replace_a_role_session(self):
        self.turn(1, "develop", 1)
        initial = self.sessions(1)
        self.override = str(uuid4())
        with self.assertRaises(RuntimeError):
            self.turn(1, "develop", 2)
        self.assertEqual(self.session_maps[1], initial)
        self.assertEqual(self.sessions(1), initial)
        self.assertEqual(len(self.calls), 2)

    def test_two_roles_cannot_share_a_thread(self):
        self.turn(1, "develop", 1)
        initial = self.sessions(1)
        self.override = initial["developer"]
        with self.assertRaises(RuntimeError):
            self.turn(1, "review", 1)
        self.assertEqual(self.session_maps[1], initial)
        self.assertEqual(self.sessions(1), initial)

    def test_missing_thread_event_rejects_even_a_valid_answer(self):
        self.override = ""
        with self.assertRaises(ValueError):
            self.turn(1, "develop", 1)
        self.assertEqual(self.session_maps[1], {})
        self.assertFalse((self.root / "feature-1-v0" / "sessions.json").exists())

    def test_audit_file_cannot_redirect_a_resume(self):
        self.turn(1, "develop", 1)
        thread = self.sessions(1)["developer"]
        save(self.root / "feature-1-v0" / "sessions.json", dict(developer=str(uuid4())))
        self.turn(1, "develop", 2)
        self.assertEqual(self.calls[-1], ("develop", True, thread))
