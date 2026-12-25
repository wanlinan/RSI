"""Exercise role-specific Codex sessions without invoking the CLI."""

import json
import os
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from graph_rsi.agents import ACTIONS, ask, save


class SessionTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source_home = self.root / "login"
        self.source_home.mkdir()
        env = patch.dict(os.environ, CODEX_HOME=str(self.source_home), CODEX_SQLITE_HOME="shared")
        env.start()
        self.addCleanup(env.stop)
        self.calls = []
        self.session_maps = {}
        self.override = None
        cli = patch("graph_rsi.sandbox.agent", side_effect=self.codex)
        cli.start()
        self.addCleanup(cli.stop)

    def codex(self, cmd, **kwargs):
        self.assertEqual(cmd[:2], ["codex", "exec"])
        self.assertIn("--json", cmd)
        disabled = {cmd[i + 1] for i, arg in enumerate(cmd) if arg == "--disable"}
        self.assertTrue({"multi_agent", "multi_agent_v2", "memories"} <= disabled)
        self.assertNotIn("--no-subagents", cmd)
        self.assertNotIn("--ephemeral", cmd)
        self.assertNotIn("--last", cmd)
        answer = Path(cmd[cmd.index("--output-last-message") + 1])
        stage = answer.stem
        home = self.root / "private" / ACTIONS[stage][0] / "codex"
        self.assertEqual(kwargs["env"]["CODEX_HOME"], str(home))
        self.assertEqual(kwargs["env"]["CODEX_SQLITE_HOME"], str(home))
        self.assertEqual(kwargs["umask"], 0o077)
        self.assertIn("sqlite_home=" + json.dumps(str(home), ensure_ascii=False), cmd)
        self.assertIn("log_dir=" + json.dumps(str(home / "log"), ensure_ascii=False), cmd)
        self.assertTrue(home.is_dir())
        self.assertEqual(answer.with_suffix(".prompt.txt").read_bytes(), kwargs["input"])
        self.assertEqual(cmd[cmd.index("--sandbox") + 1],
                         "workspace-write" if stage == "develop" else "read-only")
        context = json.loads(kwargs["input"].decode().splitlines()[-1])
        self.assertNotIn("sessions", context)
        added = [Path(cmd[i + 1]) for i, arg in enumerate(cmd) if arg == "--add-dir"]
        if stage == "develop":
            analysis = answer.parents[1] / "analysis"
            self.assertEqual(Path(context["analysis_dir"]), analysis)
            self.assertEqual(Path(kwargs["analysis_dir"]), analysis)
            knowledge = self.root / "private/developer/knowledge"
            self.assertEqual(added, [analysis, knowledge])
            self.assertEqual(Path(context["knowledge_dir"]), knowledge)
            self.assertTrue(knowledge.is_dir())
            self.assertTrue(analysis.is_absolute())
            for name in ("scripts", "results", "directions"):
                self.assertTrue((analysis / name).is_dir())
        else:
            self.assertFalse(added)
            self.assertNotIn("analysis_dir", context)
            self.assertNotIn("knowledge_dir", context)
            self.assertIsNone(kwargs.get("analysis_dir"))
        responses = {
            "develop": dict(ready=True, scenario="scene 0", change="reuse", checks="unit",
                            limitations="none", require_fx=True),
            "review": dict(inspection="verified", findings=[]),
            "adjudicate": dict(decisions=[]),
        }
        save(answer, responses[stage])
        resumed = "resume" in cmd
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
        src = self.root / "work" / f"feature-{slot}"
        src.mkdir(parents=True, exist_ok=True)
        role = ACTIONS[stage][0]
        output = self.root / "private" / role / f"feature-{slot}" / f"try-{attempt}"
        output.mkdir(parents=True, exist_ok=True)
        ask(stage, src, output, sessions=self.session_maps.setdefault(slot, {}),
            experiment_log=str(self.root / "public/history.jsonl"), feature={"title": "same title"})

    def sessions(self, slot):
        result = {}
        for path in (self.root / "private").glob(f"*/feature-{slot}/session.json"):
            role = path.parents[1].name
            entry = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(set(entry), {"role", "thread_id"})
            self.assertEqual(entry["role"], role)
            result[role] = entry["thread_id"]
        return result

    def test_revisions_resume_only_the_matching_role_and_round(self):
        self.assertEqual(set(ACTIONS), {"develop", "review", "adjudicate"})
        seen = set()
        for slot in (1, 2):
            self.calls.clear()
            stages = ("develop", "review", "adjudicate")
            for attempt in (1, 2):
                for stage in stages:
                    self.turn(slot, stage, attempt)
            developer, reviewer, lead = (call[2] for call in self.calls[:3])
            sessions = dict(developer=developer, reviewer=reviewer, lead=lead)
            self.assertEqual(self.sessions(slot), sessions)
            self.assertEqual(len(set(sessions.values())), 3)
            self.assertTrue(seen.isdisjoint(sessions.values()))
            seen.update(sessions.values())
            self.assertEqual(self.calls, [
                ("develop", False, developer),
                ("review", False, reviewer),
                ("adjudicate", False, lead),
                ("develop", True, developer),
                ("review", True, reviewer),
                ("adjudicate", True, lead),
            ])

    def test_developer_analysis_is_reused_only_in_the_same_round(self):
        self.turn(1, "develop", 1)
        root = self.root / "private/developer"
        artifacts = ("opportunities.json", "scripts/custom.py", "results/evidence.txt")
        for name in artifacts:
            (root / "feature-1/analysis" / name).write_text("first round")
        self.turn(1, "develop", 2)
        self.turn(2, "develop", 1)
        for name in artifacts:
            self.assertEqual((root / "feature-1/analysis" / name).read_text(), "first round")
            self.assertFalse((root / "feature-2/analysis" / name).exists())

    @unittest.skipUnless(os.name == "posix", "Linux symlinks")
    def test_analysis_symlinks_rejected_before_cli(self):
        for slot, suffix in enumerate(("analysis", "analysis/scripts", "analysis/results"), 1):
            path = self.root / f"private/developer/feature-{slot}" / suffix
            path.parent.mkdir(parents=True)
            path.symlink_to(self.source_home, target_is_directory=True)
            with self.subTest(path=suffix), self.assertRaises(ValueError):
                self.turn(slot, "develop", 1)
        self.assertFalse(self.calls)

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
        self.assertEqual(self.sessions(1), {})

    def test_audit_file_cannot_redirect_a_resume(self):
        self.turn(1, "develop", 1)
        thread = self.sessions(1)["developer"]
        save(self.root / "private/developer/feature-1/session.json", dict(thread_id=str(uuid4())))
        self.turn(1, "develop", 2)
        self.assertEqual(self.calls[-1], ("develop", True, thread))

    def test_wrong_role_and_duplicate_attempt_rejected_before_cli(self):
        self.turn(1, "develop", 1)
        with self.assertRaises(FileExistsError):
            self.turn(1, "develop", 1)
        with self.assertRaises(ValueError):
            ask("review", self.root / "work", self.root / "private/developer/feature-1/try-1",
                sessions=self.session_maps[1])
        self.assertEqual(len(self.calls), 1)

    @unittest.skipUnless(os.name == "posix", "Linux file permissions and symlinks")
    def test_private_permissions_and_transient_login_links(self):
        for name in ("config.toml", "auth.json"):
            (self.source_home / name).write_text("test credential", encoding="utf-8")
        home = self.root / "private/developer/codex"

        def check_links(cmd, **kwargs):
            for name in ("config.toml", "auth.json"):
                self.assertTrue((home / name).is_symlink())
                self.assertEqual((home / name).resolve(), self.source_home / name)
            return self.codex(cmd, **kwargs)

        with patch("graph_rsi.sandbox.agent", side_effect=check_links):
            self.turn(1, "develop", 1)
            self.turn(1, "develop", 2)
        self.assertEqual(os.environ["CODEX_HOME"], str(self.source_home))
        self.assertEqual(os.environ["CODEX_SQLITE_HOME"], "shared")
        for name in ("config.toml", "auth.json"):
            self.assertFalse((home / name).exists())
            self.assertEqual((self.source_home / name).read_text(), "test credential")
        private = self.root / "private"
        for path in (private, *private.rglob("*")):
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o700 if path.is_dir() else 0o600)
            if path.is_file():
                self.assertNotIn(b"test credential", path.read_bytes())
        for attempt in (1, 2):
            files = private / f"developer/feature-1/try-{attempt}"
            for suffix in ("prompt.txt", "events.jsonl", "input.json", "log", "schema.json", "json"):
                self.assertTrue((files / f"develop.{suffix}").is_file())

    @unittest.skipUnless(os.name == "posix", "Linux file permissions and symlinks")
    def test_cleanup_on_start_failure_and_reject_redirected_role_home(self):
        login = self.source_home / "auth.json"
        login.write_text("login", encoding="utf-8")
        with patch("graph_rsi.sandbox.agent", side_effect=OSError("start failed")):
            with self.assertRaises(OSError):
                self.turn(1, "develop", 1)
        home = self.root / "private/developer/codex"
        self.assertFalse((home / "auth.json").is_symlink())
        self.assertEqual(login.read_text(), "login")
        home.rmdir()
        home.symlink_to(self.source_home, target_is_directory=True)
        with self.assertRaises(ValueError):
            self.turn(2, "develop", 1)
        self.assertFalse(self.calls)

    @unittest.skipUnless(os.name == "posix", "Linux file permissions and symlinks")
    def test_replaced_private_link_does_not_overwrite_original_or_lose_refresh(self):
        login = self.source_home / "auth.json"
        login.write_text("source", encoding="utf-8")
        (self.source_home / "config.toml").write_text("", encoding="utf-8")
        home = self.root / "private/developer/codex"

        def replace_link(cmd, **kwargs):
            temp = home / "new-token"
            temp.write_text("renewed", encoding="utf-8")
            temp.replace(home / "auth.json")
            return self.codex(cmd, **kwargs)

        with patch("graph_rsi.sandbox.agent", side_effect=replace_link):
            with self.assertRaisesRegex(RuntimeError, "勿打包"):
                self.turn(1, "develop", 1)
        self.assertEqual(login.read_text(), "source")
        self.assertEqual((home / "auth.json").read_text(), "renewed")
        self.assertFalse((home / "config.toml").exists())
        self.assertEqual(self.session_maps[1], {})
