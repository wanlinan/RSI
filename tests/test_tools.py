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
    def test_all_roles_pin_model_and_effort_on_start_and_resume(self):
        ask = agents.Codex(timeout=10)
        for role, stages in (("intake", ("analyze", "triage", "decide")),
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
        with patch("npu.os.open", side_effect=open_test_lock), \
             patch("npu.subprocess.check_output", return_value=idle) as info:
            with npu.lease(ids, wait=0):
                with self.assertRaises(TimeoutError), npu.lease(["9"], wait=0):
                    self.fail("overlapping device acquired")
            info.assert_called_once()
            info.return_value = "No running processes found in NPU 4 "
            with self.assertRaises(TimeoutError), npu.lease(ids, wait=0):
                self.fail("board 5 has not been confirmed idle")
            info.return_value = idle
            with npu.lease(ids, wait=0):
                pass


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
