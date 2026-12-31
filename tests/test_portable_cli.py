"""Exercise the Linux CLI, Git and real role transport without a service or credentials."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4


def fake_codex(root, call, args):
    """Test executable in place of the sandbox command. Never installed with RSI."""
    request = json.loads((root / "inbox/request.json").read_text(encoding="utf-8"))
    prompt = sys.stdin.buffer.read().decode()
    assert request["objective"] in prompt
    assert f"name: rsi-{root.name}" in prompt
    assert {d.name for d in (root / ".agents/skills").iterdir()} == {"rsi-" + root.name}
    assert ("name: independent-code-review" in prompt) == (root.name == "reviewer")
    assert args[args.index("--output-schema") + 1] == "/call/schema.json"
    assert args[args.index("-o") + 1] == "/call/answer.json"
    (call / "argv.json").write_text(json.dumps(args))
    session = args[args.index("resume") + 1] if "resume" in args else str(uuid4())
    print(json.dumps(dict(type="thread.started", thread_id=session)))

    number = request["round"]
    req = dict(description="Update value", acceptance_criteria=["Check value"], sources=[])
    if root.name == "developer":
        import subprocess
        runner = Path(__file__).resolve().parents[1] / "verification.py"
        (root / "workspace/project/value").write_text(str(number))
        (root / "acceptance/scripts/check.py").write_text(
            "from pathlib import Path\nassert Path('value').read_text().isdigit()\nprint('checked')")
        plan = dict(version=1, checks=[dict(id="unit", script="check.py",
                                           assertions=[dict(requirement="1", line="checked")])])
        (root / "acceptance/plan.json").write_text(json.dumps(plan))
        subprocess.run([sys.executable, "-I", "-B", str(runner)], cwd=root, check=True, capture_output=True)
        answer = dict(status="passed", report=None)
    elif root.name == "reviewer":
        answer = dict(report="review-body-sentinel", findings=[], rechecks=[], scope_changed=False)
    elif "review_path" not in request:
        answer = dict(requirements=[dict(req, id="1")], constraints=[])
    else:
        assert "review" not in request and "review-body-sentinel" not in prompt
        assert json.loads((root / request["review_path"]).read_text())["report"] == "review-body-sentinel"
        assert json.loads((root / request["results_path"]).read_text())["complete"]
        assert json.loads((root / request["development_path"]).read_text()) == {"status": "passed"}
        assert not (root / "inbox/delivery/requirements.json").exists()
        checks = [dict(id="1", passed=number == 2, evidence="unit.log")]
        audit = dict(objective_covered=True, summary="checked", checks=checks)
        answer = dict(action="complete" if number == 2 else "revise", summary="decided",
                      decisions=[], resolutions=[], acceptance_review=audit)
    (call / "answer.json").write_text(json.dumps(answer))


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux CLI")
class PortableCLI(unittest.TestCase):
    def test_frozen_role_options_across_round_limit_and_completed_resume(self):
        self.run_two_rounds(legacy=False)

    def test_legacy_run_keeps_leader_session_memory_and_frozen_model(self):
        self.run_two_rounds(legacy=True)

    def run_two_rounds(self, *, legacy):
        import flow
        import rsi

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        base = Path(tmp.name)
        repo, runs, task, config = (base / name for name in ("repo", "runs", "task.json", "config.json"))
        repo.mkdir()
        flow.git(repo, "init", "-q")
        (repo / "value").write_text("initial")
        flow.git(repo, "add", "value")
        flow.git(repo, "-c", "user.name=test", "-c", "user.email=test@example.org", "commit", "-qm", "base")
        roles = dict(leader=dict(model="model-i", effort="high"),
                     developer=dict(model="model-d", effort="medium"),
                     reviewer=dict(model="model-r", effort="low"))
        flow.save(config, dict(roles=roles))
        flow.save(task, dict(requirement="Update value"))
        calls = []

        def command(root, call, assets, npu):
            calls.append((root.name, call))
            return [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                    "--fake-codex", str(root), str(call)]

        def run(*args):
            with patch.object(sys, "argv", ["rsi.py", *map(str, args)]), \
                 patch.dict(os.environ, {"HOME": str(base), "CODEX_HOME": str(base / "empty")}), \
                 patch("doctor.check", return_value=[]), patch("agents._mounts", side_effect=command):
                return rsi.main()

        self.assertEqual(run(task, "--config", config, "--repo", repo, "--runs", runs, "--rounds", 1), 1)
        out, = runs.glob("rsi-*")
        state = out / "controller/state.json"
        self.assertEqual(flow.load(state)["status"], "round_limit")
        private = out / "controller"
        original_sessions = flow.load(private / "sessions.json")
        if legacy:
            # Reproduce the old layout without reading or modifying a real run.
            leader = out / "agents/leader"
            (leader / "memory/note").write_text("remember")
            skills = leader / ".agents/skills"
            (skills / "rsi-leader").rename(skills / "rsi-intake")
            leader.rename(out / "agents/intake")
            home = private / "homes/intake"
            home.mkdir(parents=True)
            (home / "thread").write_text(original_sessions["leader"])
            saved = flow.load(private / "runtime.json")
            saved["roles"]["intake"] = saved["roles"].pop("leader")
            flow.save(private / "runtime.json", saved)
            old_ids = original_sessions.copy()
            old_ids["intake"] = old_ids.pop("leader")
            flow.save(private / "sessions.json", old_ids)
            self.assertEqual(run("--status", out), 0)
            self.assertTrue(home.is_dir())
            self.assertFalse(leader.exists())
        config.unlink()
        self.assertEqual(run("--resume", out, "--rounds", 2), 0)
        self.assertEqual(flow.load(state)["status"], "completed")
        self.assertEqual((out / "final/project/value").read_text(), "2")
        self.assertEqual((repo / "value").read_text(), "initial")
        self.assertEqual(run("--resume", out, "--rounds", 2), 0)
        self.assertEqual([role for role, _ in calls], ["leader"] + ["developer", "reviewer", "leader"] * 2)
        sessions = flow.load(out / "controller/sessions.json")
        self.assertEqual(sessions, original_sessions)
        self.assertEqual(flow.load(private / "runtime.json")["roles"], roles)
        if legacy:
            self.assertEqual((leader / "memory/note").read_text(), "remember")
            self.assertEqual((private / "homes/leader/thread").read_text(), sessions["leader"])
            self.assertFalse(home.exists())
            self.assertFalse((out / "agents/intake").exists())
        self.assertEqual(len(set(sessions.values())), 3)
        seen = set()
        for role, call in calls:
            args = flow.load(call / "argv.json")
            self.assertEqual(args[args.index("--model") + 1], roles[role]["model"])
            self.assertIn('model_reasoning_effort="' + roles[role]["effort"] + '"', args)
            if role in seen:
                self.assertEqual(args[args.index("resume") + 1], sessions[role])
            else:
                self.assertNotIn("resume", args)
                seen.add(role)


if __name__ == "__main__" and sys.argv[1:2] == ["--fake-codex"]:
    fake_codex(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
