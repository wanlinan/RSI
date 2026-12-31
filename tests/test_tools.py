"""No real device, training process or Codex CLI is used by these tests."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

import agents

LINUX = sys.platform.startswith("linux")
if LINUX:
    import npu
    import rsi


class TemporaryCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)


class SessionEvents(TemporaryCase):
    def test_reviewer_mounts_only_baseline_objective_and_criteria_read_only(self):
        public = self.root / "public"
        (public / "baseline").mkdir(parents=True)
        for name in ("objective.json", "requirements_registry.json", "resources.json"):
            (public / name).write_text("{}")
        for role in ("reviewer", "leader", "developer"):
            root = self.root / "agents" / role
            (root / "public").mkdir(parents=True)
            with self.subTest(role=role), patch("agents.shutil.which", return_value=sys.executable), \
                 patch("agents.os.geteuid", return_value=0, create=True):
                cmd = agents._mounts(root, self.root / "call", self.root / "assets", False)
                if role == "developer":
                    index = cmd.index("/verify.py")
                    self.assertEqual(cmd[index - 2], "--ro-bind")
                else:
                    self.assertNotIn("/verify.py", cmd)
                binds = [(flag, src, dest) for flag, src, dest in zip(cmd, cmd[1:], cmd[2:])
                         if flag in ("--ro-bind", "--bind") and dest.startswith("/work/public")]
                if role == "reviewer":
                    allowed = ("baseline", "objective.json", "requirements_registry.json")
                    self.assertCountEqual(binds, [("--ro-bind", str(public / name), "/work/public/" + name)
                                                  for name in allowed])
                    self.assertTrue((root / "public/baseline").is_dir())
                    for name in allowed[1:]:
                        self.assertTrue((root / "public" / name).is_file())
                    self.assertNotIn(str(public / "resources.json"), cmd)
                    self.assertNotIn(str(self.root / "agents/developer"), cmd)
                    self.assertIn(("--ro-bind", str(root), "/work"), list(zip(cmd, cmd[1:], cmd[2:])))
                    self.assertNotIn("/resources", cmd)
                    self.assertNotIn("/work/jobs", cmd)
                else:
                    self.assertEqual(binds, [("--ro-bind", str(public), "/work/public")])

    def test_reviewer_bundle_is_private_and_refreshed(self):
        bundle = Path("rsi-reviewer/independent-code-review")
        source = agents.SKILLS / bundle
        guide = (source / "SKILL.md").read_text(encoding="utf-8")
        for role in ("leader", "developer", "reviewer"):
            root = self.root / role
            instructions = agents._role_instructions(root)
            local = root / ".agents/skills" / bundle
            if role != "reviewer":
                self.assertFalse(local.exists())
                self.assertNotIn(guide, instructions)
                continue
            self.assertIn(guide, instructions)
            for name in ("references/risk-analysis.md", "references/domains/distributed-training.md",
                         "scripts/collect-review-context.py", "agents/openai.yaml"):
                self.assertEqual((local / name).read_bytes(), (source / name).read_bytes())
            (local / "SKILL.md").write_text("stale")
            self.assertEqual(agents._role_instructions(root), instructions)
            self.assertEqual((local / "SKILL.md").read_text(encoding="utf-8"), guide)

    def test_all_roles_pin_model_and_effort_on_start_and_resume(self):
        ask = agents.Codex(timeout=10)
        for role, stages in (("leader", ("analyze", "triage", "decide")),
                             ("developer", ("develop", "develop")),
                             ("reviewer", ("review", "review")),
                             ("developer", ("preflight",))):
            run = self.root / stages[0]
            root = run / "agents" / role
            (root / "outbox").mkdir(parents=True)
            session = str(uuid4())
            for i, stage in enumerate(stages):
                with self.subTest(stage=stage, resume=bool(i)), \
                     patch("agents._mounts", return_value=["codex"]) as mounts, \
                     patch("agents.subprocess.Popen") as process:
                    def respond(*args, **kwargs):
                        call = mounts.call_args.args[1]
                        (call / "answer.json").write_text("{}")
                        event = dict(type="thread.started", thread_id=session)
                        process.call_args.kwargs["stdout"].write(json.dumps(event).encode())

                    process.return_value.communicate.side_effect = respond
                    process.return_value.returncode = 0
                    ask(stage, root, {}, {})
                    prompt = process.return_value.communicate.call_args.args[0].decode()
                    self.assertEqual("name: independent-code-review" in prompt, role == "reviewer")
                    self.assertIn((root / "AGENTS.md").read_text(encoding="utf-8"), prompt)
                    cmd = process.call_args.args[0]
                    self.assertEqual(cmd[cmd.index("--model") + 1], "gpt-6.3-astra")
                    self.assertEqual(cmd[cmd.index("-c") + 1], 'model_reasoning_effort="ultra"')
                    if i:
                        self.assertEqual(cmd[-3:], ["resume", session, "-"])
                    else:
                        self.assertNotIn("resume", cmd)

    def test_only_thread_started_identifies_session(self):
        path = self.root / "events.jsonl"
        expected = str(uuid4())
        events = [dict(type="thread.started", thread_id=expected),
                  dict(type="item.completed", thread_id=str(uuid4()))]
        path.write_text("".join(json.dumps(event) + "\n" for event in events))
        self.assertEqual(agents.thread_id(path), expected)

    def test_missing_malformed_or_duplicate_threads(self):
        path = self.root / "events.jsonl"
        thread = json.dumps(dict(type="thread.started", thread_id=str(uuid4()))) + "\n"
        for body in ("", '{"type":"turn.started"}', thread * 2,
                     '{"type":"thread.started","thread_id":"invalid"}'):
            with self.subTest(body=body):
                path.write_text(body)
                with self.assertRaises(ValueError):
                    agents.thread_id(path)


@unittest.skipUnless(LINUX, "Linux device command uses fcntl")
class DeveloperCommand(TemporaryCase):
    def setUp(self):
        super().setUp()
        self.path = self.root / "request.json"
        self.opts = dict(script="smoke.py", args=["--steps", "3"], ranks=8, timeout=300, baseline=False)

    def test_request_valid_options_and_argv(self):
        for count in (0, 1, 2, 4, 8):
            with self.subTest(ranks=count):
                data = dict(self.opts, ranks=count, args=["two words", "a;b", "--dir=/output"])
                self.path.write_text(json.dumps(data))
                self.assertEqual(npu.request(self.path), data)

    def test_request_rejects_invalid_fields_paths_and_types(self):
        for override in (dict(script="../other.py"), dict(script="/tmp/job.py"),
                         dict(script="run.sh"), dict(script="--opt.py"), dict(ranks=3),
                         dict(ranks=True), dict(timeout=0), dict(timeout=True),
                         dict(timeout=7201), dict(args="--steps"), dict(args=["x\0y"]),
                         dict(args=[1]), dict(baseline=1), dict(devices=[0, 1])):
            with self.subTest(override=override):
                self.path.write_text(json.dumps(dict(self.opts, **override)))
                with self.assertRaises(ValueError):
                    npu.request(self.path)

    def test_request_rejects_symlink_fifo_and_large_file(self):
        target = self.root / "other"
        target.write_text(json.dumps(self.opts))
        link = self.root / "link"
        link.symlink_to(target)
        with self.assertRaises((ValueError, OSError)):
            npu.request(link)
        fifo = self.root / "fifo"
        os.mkfifo(fifo)
        with self.assertRaises(ValueError):
            npu.request(fifo)
        self.path.write_text(json.dumps(dict(self.opts, args=["a" * 65536])))
        with self.assertRaises(ValueError):
            npu.request(self.path)

    def test_device_order_and_invalid_allocations(self):
        ids = ["9", "8", "10", "11", "12", "13", "14", "15"]
        with patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(ids)):
            self.assertEqual(npu.settings(), ids)
        for invalid in (ids[:-1], ids + ["16"], ids[:-1] + ["9"], ids[:-1] + ["07"],
                        ids[:-1] + ["-1"], ids[:-1] + [" 7"]):
            with self.subTest(ids=invalid), patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=",".join(invalid)):
                with self.assertRaises(ValueError):
                    npu.settings()

    def test_device_lease_contention_and_release(self):
        real_open = os.open

        def open_test_lock(path, *args, **kwargs):
            return real_open(self.root / Path(path).name, *args, **kwargs)

        idle = "No running processes found in NPU 4 \nNo running processes found in NPU 5 "
        ids = ["8", "9", "10", "11"]
        with patch("npu.board_ids", return_value=[4, 5]), patch("npu.os.open", side_effect=open_test_lock), \
             patch("npu.subprocess.check_output", return_value=idle) as info:
            with npu.lease(ids, wait=0):
                with self.assertRaises(TimeoutError), npu.lease(["9"], wait=0):
                    self.fail("overlapping device acquired")
            self.assertEqual(sum(c.args[0] == ["npu-smi", "info"] for c in info.call_args_list), 1)
            info.return_value = "No running processes found in NPU 4 "
            with self.assertRaises(TimeoutError), npu.lease(ids, wait=0):
                self.fail("board 5 has not been confirmed idle")
            info.return_value = idle
            with npu.lease(ids, wait=0):
                pass

    def test_board_mapping_single_dual_missing_and_remapped(self):
        table = "1 0 7 7 D\n1 1 8 8 D\n1 2 - - Mcu\n5 0 9 9 D\n"
        self.assertEqual(npu.board_ids(["9", "8", "7"], table), [5, 1, 1])
        for invalid in ("", "0 0 8 2 D", table + "1 0 8 8 D"):
            with self.assertRaises(ValueError):
                npu.board_ids(["8"], invalid)


@unittest.skipUnless(LINUX, "Linux controller uses fcntl")
class TrainingPreflight(TemporaryCase):
    def probe(self, out, *, exit_code=0, rank_override=None, tamper=False):
        resources = dict(devices=[str(i) for i in range(8, 16)])

        def ask(stage, root, request, schema):
            self.assertEqual(stage, "preflight")
            self.assertEqual(root, out / "agents/developer")
            self.assertEqual(request["round"], 0)
            self.assertEqual(json.loads((out / "public/resources.json").read_text()), resources)
            entry = root / "acceptance/scripts/preflight.py"
            self.assertEqual(entry.read_bytes(), (rsi.HERE / "preflight.py").read_bytes())
            if tamper:
                entry.write_text("pass\n")
            job = out / "controller/jobs/probe"
            (job / "output").mkdir(parents=True)
            command = dict(script="preflight.py", baseline=False, ranks=8, timeout=300, args=[])
            (job / "command.json").write_text(json.dumps(command))
            (job / "status.json").write_text(json.dumps({"exit": exit_code}))
            for i in range(8):
                row = dict(rank=i, device=f"npu:{i}", steps=3, backend="hccl", updated=True,
                           losses=[1.0, 0.9, 0.8], weight=0.125 * (1 - 0.001 * 32 * 204 / 512) ** 3)
                if i == 7 and rank_override:
                    row.update(rank_override)
                (job / f"output/rank-{i}.json").write_text(json.dumps(row))
            return dict(report="Developer reports success")

        return rsi.preflight(out, resources, ask)

    def test_records_verified_training_only_for_complete_evidence(self):
        self.assertEqual(self.probe(self.root), 0)
        proof = json.loads((self.root / "verified.json").read_text())
        self.assertEqual([row["rank"] for row in proof["ranks"]], list(range(8)))

    def test_developer_success_message_cannot_override_bad_training(self):
        cases = [dict(exit_code=1)] + [dict(rank_override=invalid) for invalid in (
            dict(rank=0), dict(steps=2), dict(backend="gloo"), dict(updated=False),
            dict(losses=[1.0, 1.0, 1.0]), dict(weight=0.125),
        )]
        for i, options in enumerate(cases):
            with self.subTest(options=options):
                out = self.root / str(i)
                self.assertNotEqual(self.probe(out, **options), 0)
                self.assertFalse((out / "verified.json").exists())

    def test_rejects_modified_preflight_script(self):
        with self.assertRaises(ValueError):
            self.probe(self.root, tamper=True)
        self.assertFalse((self.root / "verified.json").exists())
