"""Offline evidence, isolation, negative controls and transfer across parent graphs."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.tools.profiler import profile
from graph_rsi.main import cli
from graph_rsi.experiment.records import load
from graph_rsi.backends.cpu import authoring as author
from graph_rsi.agents import client, server
from graph_rsi.agents.analysis import Dataset, Library, assess, corroborate
from graph_rsi.agents.analysis.validate import run
from graph_rsi.agents.team import Team


def context(name="mm"):
    op = dict(name=name, count=8, us=20., share=.2)
    other = dict(name="unmapped", count=1, us=80., share=.8)
    nodes = [dict(name=f"node_{i}", target=f"aten.{name}.default", op="call_function",
                  phase="forward", inputs=["a", "b"], args=[{"node": "a"}, {"node": "b"}],
                  users=["out"], mutable=False, aliases=False, recomputed=False) for i in range(2)]
    return dict(parent="p", joint_graph=nodes, imported_profile=None,
                profile=dict(source="torch_cpu", steps=2, ops=[other, op]))


def verified(ctx):
    parity = dict(passed=True, loss_equal=True, grad_equal=True, input_grad_equal=True, update_equal=True)
    prof = deepcopy(ctx["profile"])
    prof["ops"][-1]["count"] = 6
    row = dict(kind="candidate", id="c", parent="p", profile=prof, pass_sha256="abc", failure=None, parity=parity,
               memory=dict(violations=[]), paired_cpu=dict(speedup=1.2), decision="keep",
               edits=[dict(sha256="abc", changed=["node_1"], targets=[ctx["joint_graph"][1]["target"]])])
    result = dict(row, retained_parent="c", target_confirmed=True)
    confirmation = dict(deepcopy(row), parent="c", id="v", kind="confirm", decision="confirmed")
    return result, [row, confirmation]


SOURCE = '''def score(row, events):
    time = row["us"]
    if row["duplicates"] > 0:
        return sqrt(time) / row["count"]
    return 0'''


class InvestigationTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.bank = self.root / "methods"
        self.enterContext(patch("http.client.HTTPSConnection", side_effect=AssertionError("network")))
        self.enterContext(patch("socket.create_connection", side_effect=AssertionError("network")))

    def team(self, name, steps=12, prof=None):
        out = self.root / name
        out.mkdir()
        team = Team(SimpleNamespace(out=out, investigate_prof=True, write_pass=True, backend="offline",
                                    analysis_steps=steps, prof=None, prof_ranks=prof, analysis_skills=self.bank))
        team.start()
        return team

    def test_loop_repair_negative_feedback_then_transfer_and_tamper(self):
        team = self.team("first")
        ctx = context()
        first = team.analysis.diagnose(team, 1, ctx)
        self.assertEqual(first["hotspot"], "mm")
        self.assertNotIn("source", first)
        self.assertNotIn("trace", first)
        self.assertFalse(self.bank.exists())
        self.assertIn("error", load(self.root / "first/investigations/0001/step-04.json")["result"])
        self.assertEqual(team.sessions["graph"]["history"], [])
        self.assertFalse(team.analysis.feedback(ctx, dict(decision="crash", failure="numerical_mismatch"),
                                                [])["corroborated"])
        self.assertFalse(self.bank.exists())
        with patch("graph_rsi.agents.analysis.turn", wraps=client.turn) as turns:
            second = team.analysis.diagnose(team, 2, ctx)
        evidence = turns.call_args_list[0].args[4]
        self.assertIn('row["chains"]', evidence["previous_method"]["source"])
        self.assertEqual(evidence["previous_method"]["validation"]["method"], first["method"])
        self.assertNotEqual(first["method"], second["method"])
        self.assertEqual(load(self.root / "first/investigations/0002/input.json")["previous"]["failure"],
                         "numerical_mismatch")
        item = team.analysis.feedback(ctx, *verified(ctx))
        self.assertEqual(item["confirmed_count"], 6)
        method = self.bank / item["skill"]
        self.assertIn("duplicates", (method / "SKILL.md").read_text(encoding="utf8"))
        self.assertFalse(Library(self.bank).recall("op_statistic.csv"))
        second_team = self.team("next")
        other = context("relu")
        reused = second_team.analysis.diagnose(second_team, 1, other)
        self.assertEqual(reused["reused"], item["skill"])
        self.assertEqual(reused["hotspot"], "relu")
        self.assertEqual(reused["method"], second["method"])
        self.assertEqual(second_team.analysis.feedback(other, *verified(other))["skill"], item["skill"])
        for name in ("scripts/score.py", "SKILL.md", "receipt.json"):
            file = method / name
            original = file.read_bytes()
            file.write_bytes(b"overwrite")
            self.assertFalse(Library(self.bank).recall("torch_cpu"))
            file.write_bytes(original)

    def test_independent_confirmation_and_real_edits_required(self):
        ctx = context()
        analysis = assess(SOURCE, Dataset(ctx))
        result, history = verified(ctx)
        self.assertTrue(corroborate(ctx, analysis, result, history)["corroborated"])
        for field, value in [("edits", []), ("pass_sha256", "other"), ("parent", "wrong"),
                             ("parity", {"passed": True}), ("memory", {"violations": ["too much"]}),
                             ("profile", ctx["profile"]), ("profile", None), ("decision", "discard")]:
            rows = deepcopy(history)
            rows[0][field] = value
            self.assertFalse(corroborate(ctx, analysis, result, rows)["corroborated"], field)
        for field, value in [("parent", "other"), ("decision", "unstable"), ("profile", ctx["profile"]),
                             ("paired_cpu", {"speedup": .99}), ("pass_sha256", "unrelated")]:
            rows = deepcopy(history)
            rows[1][field] = value
            self.assertFalse(corroborate(ctx, analysis, result, rows)["corroborated"], field)
        self.assertFalse(corroborate(ctx, analysis, result, history[:1])["corroborated"])

    def test_unfamiliar_source_and_low_share_operator(self):
        ctx = context()
        ctx["profile"]["ops"][:0] = [dict(name=f"decoy{i}", us=30, count=2, share=.01) for i in range(40)]
        data = Dataset(ctx)
        self.assertEqual(data.query("query_prof", '{"offset":40}')["items"][-1]["name"], "mm")
        self.assertAlmostEqual(assess(SOURCE, data)["score"], 20 ** .5 / 8)
        team = self.team("new")
        actions = [dict(action="run_analysis_script", payload=SOURCE),
                   dict(action="query_fx_graph", payload='{"name":"mm"}'), dict(action="finish", payload="{}")]
        with patch("graph_rsi.agents.offline.decide", side_effect=actions):
            diagnosis = team.analysis.diagnose(team, 1, ctx)
        self.assertEqual(diagnosis["hotspot"], "mm")
        self.assertFalse(team.analysis.feedback(ctx, *verified(ctx))["skill"])
        self.assertFalse(self.bank.exists())

    def test_worker_rejects_unsafe_and_non_numeric_code(self):
        for body in ("import os", "return row.__class__", "return open('foo')", "return 1/0",
                     "return 2 ** 9999", "return 1e309", 'return row["secret"]', "return -1",
                     "row['us'] = 1", "while True: pass", "return min(events)", "return []",
                     "for event in events:\n        for event in events:\n            return 1"):
            with self.subTest(body), self.assertRaises(ValueError):
                run("def score(row, events):\n    " + body, [({}, [])])
        with patch("subprocess.run", side_effect=subprocess.TimeoutExpired("analysis", 6)):
            with self.assertRaisesRegex(ValueError, "timed out"):
                run(SOURCE, [({}, [])])
        with patch("subprocess.run", wraps=subprocess.run) as invoke:
            self.assertEqual(run(SOURCE, Dataset(context()).samples())[0], 0)
            self.assertNotIn("OPENAI_API_KEY", invoke.call_args.kwargs["env"])
            self.assertIn("-I", invoke.call_args.args[0])

    def test_mock_api_writes_and_repairs_its_own_method(self):
        team = self.team("api")
        session = team.sessions["profiler"]
        with patch("os.environ", {"GRAPH_RSI_PROFILER_API_KEY": "test-profiler"}):
            session["backend"] = client.Responses("profiler", "mock")
        actions = iter([("inspect_schema", "{}"), ("run_analysis_script", "def score(row, events):\n    return 1"),
                        ("save_analysis_skill", "{}"), ("run_analysis_script", SOURCE),
                        ("finish", "{}"), ("query_fx_graph", '{"name":"mm"}'), ("save_analysis_skill", "{}"),
                        ("finish", "{}")])
        seen = []

        def respond(key, body):
            self.assertEqual(key, "test-profiler")
            self.assertIn("profiler-investigation", body["instructions"])
            self.assertNotIn(str(self.root), json.dumps(body))
            fn, = body["tools"]
            self.assertIn(fn["name"], ("read_profiler", "submit_profiler"))
            args = {}
            if fn["name"] == "submit_profiler":
                seen.append(json.loads(body["input"][-1]["output"]))
                action, payload = next(actions)
                args = dict(action=action, payload=payload)
            return dict(status="completed", output=[dict(type="function_call", name=fn["name"],
                                                         call_id="fixture", arguments=json.dumps(args))])

        with patch.object(client, "post", side_effect=respond), \
                patch("graph_rsi.agents.offline.decide", side_effect=AssertionError("no template")):
            diagnosis = team.analysis.diagnose(team, 1, context())
        self.assertIn("unmapped", seen[2]["trace"][-1]["result"]["error"])
        self.assertIn("validate", seen[3]["trace"][-1]["result"]["error"])
        self.assertIn("query_fx_graph", seen[5]["trace"][-1]["result"]["error"])
        self.assertEqual(diagnosis["hotspot"], "mm")
        self.assertEqual(session["log"]["responses"], 16)
        self.assertFalse(self.bank.exists())
        trial = team.analysis.feedback(context(), *verified(context()))
        self.assertEqual((self.bank / trial["skill"] / "scripts/score.py").read_text(encoding="utf8"), SOURCE)

    def test_no_fallback_to_previous_score_after_failed_revision(self):
        team = self.team("revoke")
        actions = [dict(action="run_analysis_script", payload=SOURCE),
                   dict(action="query_fx_graph", payload='{"name":"mm"}'),
                   dict(action="save_analysis_skill", payload="{}"),
                   dict(action="run_analysis_script", payload='{"skill":"../not-allowed"}'),
                   dict(action="finish", payload="{}")]
        with patch("graph_rsi.agents.offline.decide", side_effect=actions):
            result = team.analysis.diagnose(team, 1, context())
        self.assertEqual(result["status"], "insufficient_evidence")
        self.assertIsNone(team.analysis.pending)
        self.assertFalse(self.bank.exists())

    def test_script_gates(self):
        for formula in ('1', 'row["us"]', 'row["fx_count"]', '0', 'row["peak_us"]',
                        'row["fx_count"] if row["us"] > 0 else 0'):
            with self.subTest(formula), self.assertRaises(ValueError):
                assess("def score(row, events):\n    return " + formula, Dataset(context()))

    def test_multirank_csv_and_timeline(self):
        root = self.root / "capture"
        for rank in (0, 3):
            folder = root / f"rank_{rank}" / "ASCEND_PROFILER_OUTPUT"
            folder.mkdir(parents=True)
            decoys = "".join(f"Other{i},100,2\n" for i in range(40))
            (folder / "op_statistic.csv").write_text(
                f"OP Type,Total Time(us),Count\n{decoys}MatMul,{30 + rank},2\n", encoding="utf8")
            (folder / "step_trace_time.csv").write_text(
                f"Step,Stage,Communication(Not Overlapped)\n2,5000,{rank+10}\n", encoding="utf8")
            (folder / "kernel_details.csv").write_text(
                f"Type,Duration(us),Start Time(us),Step Id\nMatMul,10,7,2\nMatMul,{20+rank},18,2\n",
                encoding="utf8")
        ctx = context()
        ctx["imported_profile"] = profile.analyze(root / "rank_0")
        data = Dataset(ctx, root)
        self.assertEqual(data.query("inspect_schema", "{}")["events"], 4)
        self.assertEqual(data.query("query_timeline", '{"table":"steps","rank":3}')["items"][0]["exposed_us"], 13)
        self.assertEqual(data.query("query_timeline", '{"step":2,"rank":3}')["items"][0]["stage_us"], 5000)
        self.assertEqual(data.query("query_timeline", '{"step":2,"rank":3}')["items"][-1]["us"], 23)
        self.assertEqual(data.query("compare_ranks", '{"name":"MatMul"}')["items"][1]["rank"], 3)
        self.assertEqual(data.query("query_fx_graph", '{"name":"MatMul"}')["total"], 2)
        for bad in ('{"path":"x"}', '{"offset":-1}', '{"rank":2}', 'null'):
            with self.assertRaises(ValueError):
                data.query("query_prof", bad)
        order = ('def score(row, events):\n    for event in events:\n'
                 '        return event["us"] * row["fx_count"]\n    return 0')
        with self.assertRaisesRegex(ValueError, "event order"):
            assess(order, data)
        team = self.team("multi", prof=root)
        result = team.analysis.diagnose(team, 1, ctx)
        self.assertEqual(result["hotspot"], "MatMul")
        self.assertEqual(data.rows[40]["name"], "MatMul")
        self.assertEqual(result["evidence"]["max_rank_us"], 33)
        self.assertIn("compare_ranks", load(self.root / "multi/sessions/profiler/0001.json")["actions"])
        self.assertTrue(team.analysis.feedback(ctx, *verified(ctx))["skill"])
        ctx["imported_profile"]["ops"][0]["count"] += 1
        with self.assertRaises(ValueError):
            Dataset(ctx, root)

    def test_budget_permissions_and_explicit_cli(self):
        team = self.team("budget", steps=1)
        self.assertEqual(team.analysis.diagnose(team, 1, context())["status"], "analysis_budget")
        self.assertFalse(self.bank.exists())
        with self.assertRaises(ValueError):
            server.catalog("graph", dict(mode="investigate"))
        with client.channel("profiler", dict(mode="investigate")) as rpc:
            rpc("tools/call", name="read_profiler", arguments={})
            for bad in (dict(action="shell", payload="{}"), dict(action="run_analysis_script", payload="x"*4097)):
                self.assertTrue(rpc("tools/call", name="submit_profiler", arguments=bad)["isError"])
        for flags in (["--analysis-steps", "4"], ["--investigate-prof"], ["--prof-ranks", "ignored"],
                      ["--investigate-prof", "--write-pass", "--analysis-steps", "0"]):
            with self.assertRaises(ValueError):
                cli(["api-multi", "--out", str(self.root / "never"), *flags])
        self.assertFalse((self.root / "never").exists())

    def test_graph_must_use_verified_target(self):
        proposal = dict(source="def rewrite(gm):\n    return None", name="other", node="wrong", hotspot="mm",
                        mechanism="m", observation="o", expected_effect="e", falsifier="f", compatibility="c")
        with self.assertRaisesRegex(ValueError, "Profiler"):
            author._prepare(dict(context(), context_id="x"), proposal,
                            diagnosis=dict(hotspot="mm", nodes=["node_1"]))
