"""Offline Python authoring, including optional real TextTrainer integration."""
from contextlib import redirect_stdout
from importlib.util import find_spec
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, skipUnless
from unittest.mock import patch

from graph_rsi.main import cli
from graph_rsi.experiment import source
from graph_rsi.experiment.records import load
from graph_rsi.backends.cpu import authoring as author
from graph_rsi.agents import client, server
from graph_rsi.backends.simulation import synthesis
from graph_rsi.agents.team import Team


def cat_view():
    def cat(name, inputs, user):
        return dict(name=name, op="call_function", target="aten.cat.default",
                    args=[[{"node": n} for n in inputs], 1], kwargs={}, phase="forward",
                    recomputed=False, device="cpu", dtype="torch.float32", shape=[16, 64], users=[user])

    return dict(mode="write_pass", profile=dict(ops=[dict(name="ConcatD", share=.73)]),
                joint_graph=[cat("left", ["a", "b"], "features"), cat("right", ["b", "a"], "features"),
                             cat("features", ["left", "right"], "out")], attempted=[], previous=None)


def context():
    view = cat_view()
    return dict(profile=view["profile"], imported_profile=None, joint_graph=view["joint_graph"],
                workload_sha256="fixture", parent="base", context_id="test", history=[], rules=[],
                target_speedup=1.1, noise_fraction=.05, attempts_left=3, next_action="write_pass")


class SourceTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.enterContext(patch("http.client.HTTPSConnection", side_effect=AssertionError("network")))

    def test_explicit_trust_and_separate_modes(self):
        for args in (["--write-pass"], ["--trust-python"], ["--write-pass", "--trust-python",
                                                            "--scenario", "regression"]):
            with self.subTest(args=args), self.assertRaises(ValueError):
                cli(["api-multi", "--out", str(self.out / "out"), *args])
        self.assertFalse((self.out / "out").exists())

    def test_role_schema_limits_source_to_graph(self):
        view = cat_view()
        allowed = synthesis.decide_pass("graph", view)
        for role in ("profiler", "planner", "reviewer", "reflection"):
            fields = server.catalog(role, dict(view, available=["graph"]))[1]["inputSchema"]["properties"]
            self.assertNotIn("source", fields)
        with client.channel("graph", view) as rpc:
            self.assertFalse(rpc("tools/call", name="read_graph", arguments={})["isError"])
            for change in (dict(source="a" * (server.SOURCE_BYTES+1)), dict(source=""),
                           dict(action="stop"), dict(context_id="changed"), dict(node="fake\nnode")):
                self.assertTrue(rpc("tools/call", name="submit_graph", arguments=dict(allowed, **change))["isError"])
            self.assertFalse(rpc("tools/call", name="submit_graph", arguments=allowed)["isError"])

    def test_source_checks_and_evidence_binding(self):
        proposed = synthesis.decide_pass("graph", cat_view())
        ctx = context()
        plan, raw = author._prepare(ctx, proposed)
        self.assertEqual(plan["context_id"], ctx["context_id"])
        for change in (dict(hotspot="made_up"), dict(node="missing"), dict(name="../bad"),
                       dict(source="def rewrite(gm): !!!"), dict(source="import os\ndef rewrite(gm): pass"),
                       dict(source="def rewrite(gm): open('test')"), dict(source="def wrong(gm): pass")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                author._prepare(ctx, dict(proposed, **change))
        ctx["history"].append(dict(parent="base", pass_sha256=source.sha(raw)))
        with self.assertRaisesRegex(ValueError, "同一父版"):
            author._prepare(ctx, proposed)

    def test_feedback_changes_program_and_mismatched_profile_stops(self):
        view = cat_view()
        first = synthesis.decide_pass("graph", view)
        sha = source.sha(first["source"].encode())
        view.update(attempted=[sha], previous=dict(failure="numerical_mismatch", pass_sha256=sha))
        second = synthesis.decide_pass("graph", view)
        self.assertIn("prefix = 0", first["source"])
        self.assertIn("prefix = 1", second["source"])
        self.assertNotEqual(first["source"], second["source"])
        view["profile"]["ops"][0]["name"] = "Unrelated"
        self.assertEqual(synthesis.decide_pass("graph", view)["action"], "stop")

    def test_veto_tamper_and_stale_parent_prevent_worker(self):
        ctx = context()
        draft = synthesis.decide_pass("graph", cat_view())
        original = source.sha(draft["source"].encode())
        for case in ("veto", "tamper", "stale", "repeat"):
            def ask(role, index, view):
                if role == "graph":
                    return draft
                if role == "reviewer":
                    self.assertEqual(view["sha256"], original)
                    if case == "tamper":
                        (self.out / case / "draft.py").write_text("# changed", encoding="utf8")
                    return dict(verdict="reject" if case == "veto" else "approve", reason="test")
                return synthesis.decide_pass(role, view)

            with self.subTest(case=case), patch.object(author.campaign, "_trial") as run, \
                    patch.object(author.planner, "context", return_value=dict(ctx, context_id="stale")):
                attempted = {original} if case == "repeat" else set()

                def attempt():
                    return author._round(None, self.out, ctx, SimpleNamespace(ask=ask), 1, self.out / case,
                                         None, None, attempted, 1)

                if case in ("tamper", "stale"):
                    with self.assertRaises(ValueError):
                        attempt()
                else:
                    _, result, _ = attempt()
                    self.assertEqual(result["failure"], "review_rejected" if case == "veto" else "proposal_invalid")
                run.assert_not_called()

    def test_worker_environment_drops_keys(self):
        env = dict(OPENAI_API_KEY="secret", GRAPH_RSI_GRAPH_API_KEY="secret", USERNAME="user",
                   PATH="test", RISER_TRIAL_TOKEN="trial")
        ctl = SimpleNamespace(command_env=lambda *_: env)
        author._guard_worker(ctl)
        filtered = ctl.command_env(None, None)
        self.assertEqual(filtered["RISER_TRIAL_TOKEN"], "trial")
        self.assertEqual(filtered["USERNAME"], "user")
        self.assertNotIn("secret", filtered.values())

    def test_mock_api_accepts_unregistered_python_and_revises_after_veto(self):
        env = dict(OPENAI_MODEL="stub", OPENAI_API_KEY="test")
        ctx = context()
        # The API response isn't produced by the offline generator.
        new_source = "def rewrite(gm):\n    for n in gm.graph.nodes:\n        if n.op == 'output':\n            return"
        called = []

        def respond(key, body):
            fn, = body["tools"]
            stage, role = fn["name"].split("_", 1)
            if stage == "read":
                args = {}
            else:
                view = json.loads(body["input"][-1]["output"])
                if role == "graph":
                    self.assertNotIn("options", view)
                    self.assertIn("source", fn["parameters"]["properties"])
                    self.assertIn("rewrite(gm)", body["instructions"])
                    args = {k: "说明" for k in fn["parameters"]["required"]}
                    args.update(action="propose", hotspot="ConcatD", node="features", name="independent_program",
                                source=new_source)
                    if called:
                        self.assertEqual(view["previous"]["failure"], "review_rejected")
                        self.assertEqual(view["reflection"]["lesson"], "检查节点")
                        self.assertEqual(json.loads(body["input"][0]["content"])["own_history"][0]["source"],
                                         new_source)
                        args["source"] += "\n    return None\n"
                    called.append(args["source"])
                elif role == "reviewer":
                    self.assertEqual(view["source"], called[-1])
                    self.assertNotIn("source", fn["parameters"]["properties"])
                    args = dict(verdict="reject" if len(called) == 1 else "approve", reason="检查节点")
                elif role == "profiler":
                    args = dict(focus="graph", finding="热点 ConcatD")
                else:
                    args = dict(developer="graph", reason="检查拼接")
            return dict(status="completed", output=[dict(type="function_call", name=fn["name"],
                                                         call_id="test", arguments=json.dumps(args))])

        with patch("os.environ", {**os.environ, **env}), patch.object(client, "post", side_effect=respond), \
                patch.object(author.planner, "context", return_value=ctx), \
                patch.object(author.campaign, "_trial") as trial, \
                patch.object(synthesis, "_emit", side_effect=AssertionError("template selected")):
            team = Team(SimpleNamespace(out=self.out, write_pass=True, backend="openai", model="stub"))
            team.start()
            attempted = set()
            _, denied, _ = author._round(None, self.out, ctx, team, 1, self.out / "one", None, None, attempted, 2)
            trial.assert_not_called()
            verified = dict(ctx, history=[dict(pass_sha256=source.sha((new_source+"\n    return None\n").encode()),
                                               profile=None)], target_confirmed=False, stop_reason=None)
            trial.return_value = verified
            author._round(None, self.out, ctx, team, 2, self.out / "two", denied,
                          dict(lesson="检查节点"), attempted, 1)
            self.assertEqual(trial.call_args.args[-1], called[1].encode())
            self.assertNotEqual(called[0], called[1])

    @skipUnless(os.environ.get("HP_ROOT") and all(find_spec(p) for p in ("torch", "transformers", "torchdata")),
                "Set HP_ROOT and install HyperParallel CPU trainer dependencies")
    def test_cpu_text_trainer_repair_from_imported_prof(self):
        csv = self.out / "op_statistic.csv"
        csv.write_text("OP Type,Total Time(us),Count\nConcatD,800,8\nMatMul,200,2\n", encoding="utf8")
        run = self.out / "cpu"
        workload = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi/python/concat_readout.py"
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli(["api-multi", "--write-pass", "--trust-python", "--out", str(run),
                                  "--workload-py", str(workload), "--prof", str(csv), "--max-rounds", "2"]), 0)
        summary = load(run / "summary.json")
        self.assertFalse(summary["simulation"])
        records = summary["rounds"]
        self.assertEqual(load(run / "draft-0001/proposal.json")["hotspot"], "ConcatD")
        if records[0]["observed"]["failure"] == "numerical_mismatch":
            self.assertEqual(len(records), 2)
            self.assertNotEqual(records[0]["observed"]["pass_sha256"], records[1]["observed"]["pass_sha256"])
            self.assertEqual(load(run / "sessions/graph/0002.json")["view"]["previous"], records[0]["observed"])
        final = records[-1]["observed"]
        self.assertTrue(final["parity"]["input_grad_equal"])
        self.assertTrue(final["parity"]["update_equal"])
        self.assertGreater(final["paired_cpu"]["speedup"], 0)
        self.assertEqual(final["edits"][-1]["sha256"], final["pass_sha256"])
        self.assertTrue((run / "experiment/GRAPH_REPORT.md").is_file())
