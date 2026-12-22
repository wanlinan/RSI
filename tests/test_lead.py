"""Exercise Codex's real stdio MCP interface without a model or a training device."""
import argparse
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.tools import instrument
from graph_rsi.agents import lead
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load, save


class LeadTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.hp = self.root / "hp"
        self.hp.mkdir()
        self.out = self.root / "test run"
        self.model = self.root / "fixture.py"
        self.seed = self.root / "old.py"
        self.model.write_bytes(b"# training fixture")
        self.seed.write_bytes(b"def rewrite(gm): pass")
        checkout = patch("graph_rsi.backends.cpu.upstream.check_checkout")
        checkout.start()
        self.addCleanup(checkout.stop)

    def args(self, *extra, resume=False):
        parser = argparse.ArgumentParser()
        lead.arguments(parser.add_subparsers(dest="cmd"))
        options = ["--resume"] if resume else ["--hp", str(self.hp), "--workload-py", str(self.model),
                                             "--seed-pass", str(self.seed)]
        return parser.parse_args(["lead", "--out", str(self.out), "--trust-python", *options, *extra])

    def tools(self):
        lead.prepare(self.args())
        return instrument.Tools(self.out)

    def stdio(self, messages, trusted=True):
        args = [sys.executable, "-m", "graph_rsi.tools.instrument", str(self.out)]
        if trusted:
            args.append("--trust-python")
        return subprocess.run(args, cwd=lead.ROOT, input="".join(json.dumps(m) + "\n" for m in messages),
                              capture_output=True, encoding="utf-8", timeout=20)

    def test_refuse_implicit_python_execution(self):
        from graph_rsi.main import cli
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()), patch.object(lead, "execute") as run:
            cli(["lead", "--out", str(self.out)])
        run.assert_not_called()
        process = self.stdio([], trusted=False)
        self.assertNotEqual(process.returncode, 0)
        self.assertIn("--trust-python", process.stderr)
        self.assertFalse(self.out.exists())

    def test_real_stdio_handshake_tool_listing_and_errors(self):
        self.tools()
        messages = [
            ("initialize", dict(protocolVersion="2025-06-18")),
            ("tools/list", {}),
            ("tools/call", dict(name="inspect", arguments={"view": "seed"})),
            ("tools/call", dict(name="shell", arguments={})),
            ("tools/call", dict(name="baseline", arguments={"out": "somewhere"})),
            ("unexpected", {}),
            ("ping", {}),
        ]
        requests = [dict(jsonrpc="2.0", id=i, method=m, params=p) for i, (m, p) in enumerate(messages)]
        requests.insert(1, dict(jsonrpc="2.0", method="notifications/initialized"))
        run = self.stdio(requests)
        self.assertEqual(run.returncode, 0, run.stderr)
        replies = [json.loads(line) for line in run.stdout.splitlines()]
        self.assertEqual([r["id"] for r in replies], list(range(len(messages))))
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-06-18")
        self.assertIn("tools", replies[0]["result"]["capabilities"])
        schemas = replies[1]["result"]["tools"]
        self.assertEqual({t["name"] for t in schemas}, {"baseline", "inspect", "trial", "confirm", "finish"})
        self.assertTrue(all(not t["inputSchema"]["additionalProperties"] for t in schemas))
        seed = json.loads(replies[2]["result"]["content"][0]["text"])
        self.assertEqual(seed["source"], self.seed.read_text(encoding="utf-8"))
        self.assertTrue(all(r["result"]["isError"] for r in replies[3:5]))
        self.assertEqual(replies[5]["error"]["code"], -32601)
        self.assertEqual(replies[6]["result"], {})
        records = (self.out / "tools.jsonl").read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(r)["tool"] for r in records], ["inspect", "shell", "baseline"])
        self.assertFalse((self.out / "job").exists())

    def test_skill_is_loaded_in_one_session_and_missing_archive_is_an_error(self):
        with patch("shutil.which", return_value="codex"), patch("subprocess.run") as invoke, \
                redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "归档"):
            invoke.return_value.returncode = 0
            lead.execute(self.args())
        invoke.assert_called_once()
        cmd = invoke.call_args.args[0]
        options = invoke.call_args.kwargs
        self.assertIn("read-only", cmd)
        self.assertTrue(any("graph_rsi.tools.instrument" in item and "--trust-python" in item for item in cmd))
        guide = (options["cwd"] / "skill.md").read_text(encoding="utf-8")
        for filename in ("SKILL.md", "references/lead.md"):
            self.assertIn((lead.SKILL / filename).read_text(encoding="utf-8"), guide)
        self.assertIn(guide, options["input"].decode("utf-8"))
        self.assertFalse((self.out / "job").exists())

    def test_resume_preserves_deadline_and_frozen_inputs(self):
        tools = self.tools()
        self.assertEqual(lead.prepare(self.args(resume=True)), (self.out, tools.spec))
        with self.assertRaises(ValueError):
            lead.prepare(self.args("--budget-s", "9000", resume=True))
        with self.assertRaises(ValueError):
            lead.prepare(self.args())
        self.seed.write_bytes(b"changed original")
        self.assertNotIn("changed", tools.call("inspect", {"view": "seed"})["source"])
        (self.out / "workload.py").write_bytes(b"changed snapshot")
        with patch.object(instrument, "_command") as run, self.assertRaises(ValueError):
            tools.call("baseline", {})
        run.assert_not_called()

    def test_expired_budget_allows_inspection_only_before_baseline(self):
        tools = self.tools()
        with patch("time.time", return_value=tools.spec["deadline"] + 10), patch.object(instrument, "_command") as run:
            self.assertLess(tools.call("inspect", {})["seconds_left"], 0)
            with self.assertRaisesRegex(ValueError, "remaining"):
                tools.call("baseline", {})
        run.assert_not_called()

    def context(self):
        tools = self.tools()
        tools.run.mkdir()
        ctx = dict(next_action="write_pass", context_id="current", parent="base", workload_sha256=tools.spec["workload"],
                   pending=None, target_speedup=1.10, target_confirmed=False, attempts_left=4, seconds_left=55,
                   stop_reason=None, noise_fraction=.05, lessons=[], rules=[], profile=dict(ops=[dict(name="mm")]),
                   imported_profile=None, learning=dict(complete=False), history=[],
                   joint_graph=[dict(name="mm0", op="call_function")])
        save(tools.run / "graph_context.json", ctx)
        return tools, ctx

    def proposal(self):
        return dict(mode="seed", context_id="current", name="probe_share", hotspot="mm", node="mm0",
                    observation="two calls", mechanism="share projection", expected_effect="one call",
                    falsifier="unchanged count", compatibility="forward")

    def test_stale_pending_and_closed_calls_never_step_or_finalize(self):
        tools, ctx = self.context()
        for change in (dict(context_id="old"), dict(pending="previous"), dict(next_action="closed")):
            with self.subTest(change=change), patch.object(tools, "context", return_value={**ctx, **change}), \
                    patch.object(instrument, "_command") as run:
                for name, fields in [("trial", self.proposal()), ("confirm", {}),
                                     ("finish", dict(reason="stop", lessons=[]))]:
                    with self.assertRaisesRegex(ValueError, "Pending, stale or closed"):
                        tools.call(name, dict(context_id="current") | fields)
                run.assert_not_called()

    def test_trials_are_bound_to_profile_graph_and_original_seed(self):
        tools, ctx = self.context()
        with patch.object(tools, "context", return_value=ctx), patch.object(instrument, "_command") as run:
            for bad in (dict(hotspot="add"), dict(node="wrong"), dict(source="changed"),
                        dict(mode="new"), dict(parent="other"), dict(observation="")):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    tools.call("trial", self.proposal() | bad)
            with self.assertRaisesRegex(ValueError, "confirmation"):
                tools.call("confirm", dict(context_id="current"))
            run.assert_not_called()
            for mode, raw in [("seed", self.seed.read_bytes()), ("new", b"def rewrite(gm): return gm")]:
                args = self.proposal()
                if mode == "new":
                    args.update(mode=mode, source=raw.decode())
                tools.call("trial", args)
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[0], "step")
                self.assertIn("--trust-python", cmd)
                self.assertEqual(Path(cmd[cmd.index("--pass-py") + 1]).read_bytes(), raw)
                proposal = load(Path(cmd[cmd.index("--proposal") + 1]))
                self.assertEqual(proposal["parent"], "base")
                self.assertEqual(proposal["context_id"], "current")
                self.assertNotIn("source", proposal)
            self.assertEqual(run.call_count, 2)
            (self.out / "seed.py").write_bytes(b"modified")
            with self.assertRaises(ValueError):
                tools.call("trial", self.proposal())
            self.assertEqual(run.call_count, 2)

    def test_agent_can_read_candidate_failure_and_source_but_not_unrelated_files(self):
        tools, ctx = self.context()
        raw = self.seed.read_bytes()
        path = self.root / source.filename(0)
        path.write_bytes(raw)
        ctx["history"] = [dict(id="bad", kind="candidate", workspace=str(self.root), actions=["edit"],
                               failure="no_effect", detail="miss", memory=None, pass_sha256=source.sha(raw),
                               observation="previous graph", mechanism="rewrite")]
        with patch.object(tools, "context", return_value=ctx):
            self.assertEqual(tools.call("inspect", dict(view="failure", trial_id="bad"))["detail"], "miss")
            self.assertEqual(tools.call("inspect", dict(view="source", trial_id="bad"))["source"], raw.decode())
            self.assertEqual(tools.call("inspect", dict(view="graph"))["nodes"], ctx["joint_graph"])
            path.write_bytes(b"modified")
            for args in (dict(view="source", trial_id="bad"), dict(view="source", trial_id="../outside"),
                         dict(view="graph", offset=-1)):
                with self.assertRaises(ValueError):
                    tools.call("inspect", args)

    def test_confirm_and_finish_expose_no_source_override(self):
        tools, ctx = self.context()
        ctx["next_action"] = "confirm_best"
        args = dict(context_id="current")
        with patch.object(tools, "context", return_value=ctx), patch.object(instrument, "_command") as run:
            with self.assertRaises(ValueError):
                tools.call("confirm", dict(**args, source="edit"))
            tools.call("confirm", args)
            run.assert_called_once_with(["step", *tools.common, "--trust-python"])
            run.reset_mock()
            ctx["next_action"] = "finalize"
            for bad in (dict(reason="", lessons=[]), dict(reason="stop", lessons={})):
                with self.assertRaises(ValueError):
                    tools.call("finish", args | bad)
            run.assert_not_called()
            ctx.update(next_action="closed", target_confirmed=True, learning=dict(complete=True))
            save(tools.run / "graph_context.json", ctx)
            (tools.run / "rsi").mkdir()
            save(tools.run / "rsi/review.json", dict(lessons=[dict(id="note", decision="new")]))
            with patch.object(tools, "context", return_value=dict(ctx, next_action="finalize")):
                result = tools.call("finish", dict(**args, reason="target confirmed", lessons=[dict(id="note")]))
            self.assertTrue(result["learning_complete"])
            self.assertEqual(result["review"][0]["id"], "note")
            cmd = run.call_args.args[0]
            self.assertEqual(cmd[0], "finalize")
            self.assertEqual(load(Path(cmd[cmd.index("--lessons") + 1])), [dict(id="note")])
