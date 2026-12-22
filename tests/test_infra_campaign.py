"""Native controller integration. HP_ROOT enables real processes and CPU training."""
from contextlib import redirect_stdout
from copy import deepcopy
from importlib.util import find_spec
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, skipUnless

from graph_rsi.main import cli
from graph_rsi.backends.cpu import fx, planner
from graph_rsi.experiment.records import load, save


class PlanRestrictions(TestCase):
    def test_agent_can_design_a_new_equivalent_nonminimal_rule(self):
        pattern = ["neg", "abs", "neg", "abs"]
        shortest = fx.validate_rule(dict(pattern=pattern, replacement=["abs"]), allow_unsigned=True)
        ctx = dict(next_action="propose", parent="base", context_id="a", rules=[],
                   designs=[shortest], sites=[dict(id=shortest["id"], first="n", last="a", matched_ops=["neg"])],
                   suggested_scope="bounded", lessons=[], history=[], imported_profile=None)
        plan = planner.suggestion(ctx)
        plan["rule"] = dict(pattern=pattern, replacement=["abs", "abs"])
        new = planner._candidate(ctx, plan)["rules"][0]
        self.assertNotEqual(new["id"], shortest["id"])
        self.assertEqual(fx.validate_rule(new)["replacement"], ["abs", "abs"])
        for bad in (["neg", "neg", "abs"], ["neg", "abs", "neg"], ["relu"]):
            plan["rule"]["replacement"] = bad
            with self.assertRaises(ValueError):
                planner._candidate(ctx, plan)

    def test_reject_stale_unsafe_and_missing_evidence(self):
        rule = dict(id="unary-b22a191ac71cf8c3", pattern=["relu"] * 3, replacement=["relu"])
        ctx = dict(next_action="propose", parent="base", context_id="a", rules=[],
                   designs=[rule], sites=[dict(id=rule["id"], first="r0", last="r2", matched_ops=["relu"])],
                   suggested_scope="bounded", lessons=[], history=[], imported_profile=None)
        suggestion = planner.suggestion(ctx)
        self.assertEqual(planner._candidate(ctx, suggestion)["rules"], [rule])
        for fields in (dict(parent="best"), dict(context_id="b"), dict(commands={}),
                       dict(scope="extra"), dict(observation=""), dict(rule=dict(rule, replacement=[]))):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                planner._candidate(ctx, dict(suggestion, **fields))
        with self.assertRaises(ValueError):
            planner._candidate(dict(ctx, designs=[]), suggestion)
        ctx["history"] = [dict(kind="candidate", actions=[rule["id"], "scope=bounded"])]
        with self.assertRaises(ValueError):
            planner._candidate(ctx, suggestion)

    def test_graph_is_data_only(self):
        for graph in ([], {"left": ["neg"]}, dict(left=[], right=["abs"]),
                      dict(left=["relu"] * 9, right=["neg"]), dict(left=["import os"], right=["neg"]),
                      dict(left=["cast:float32>float16", "cast:float16>float32"], right=["neg"])):
            with self.subTest(graph=graph), self.assertRaises(ValueError):
                fx.validate_graph(graph)


@skipUnless(os.environ.get("HP_ROOT"), "Set HP_ROOT to run upstream controller + HyperParallel CPU tests")
class NativeCampaign(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.memory = self.base / "knowledge"
        self.out = self.base / "run"

    def call(self, action, *args):
        argv = ["infra", action, "--out", str(self.out), *map(str, args)]
        with redirect_stdout(io.StringIO()):
            self.assertEqual(cli(argv), 0)
        return load(self.out / "graph_context.json")

    def test_agent_reject_retry_confirm_then_reuse(self):
        flags = ("--memory", self.memory, "--stress-memory")
        first = self.call("init", *flags)
        self.assertTrue(first["simulation"])
        self.assertEqual(first["profile"]["graph"], "HyperParallel.GraphCompiler")
        self.assertEqual(first["learning"]["state"], "QUEUED")
        self.assertEqual(first["suggestion"]["scope"], "wide")
        proposal = self.base / "suggestion.json"
        plan = deepcopy(first["suggestion"])
        plan["observation"] = "CPU 采样和图均显示一个冗余的取绝对值操作"
        save(proposal, plan)
        failed = self.call("step", "--proposal", proposal)
        self.assertEqual(failed["parent"], first["parent"])
        self.assertEqual(failed["history"][-1]["failure"], "memory_limit")
        self.assertEqual(failed["history"][-1]["memory"]["violations"][0]["rank"], 1)
        self.assertEqual(failed["suggestion"]["scope"], "bounded")
        self.assertEqual(failed["suggestion"]["rule"], plan["rule"])
        with self.assertRaisesRegex(ValueError, "过期"):
            self.call("step", "--proposal", proposal)
        self.assertEqual(len(load(self.out / "controller.json")["attempts"]), 2)
        done = self.call("resume")
        self.assertEqual(done["next_action"], "closed")
        self.assertTrue(done["target_confirmed"])
        self.assertTrue(done["learning"]["complete"])
        rows = done["history"]
        self.assertEqual([row["decision"] for row in rows], ["baseline", "crash", "keep", "keep", "confirmed"])
        self.assertEqual(rows[-1]["parent"], rows[-2]["id"])
        self.assertEqual(rows[-1]["native"]["audit"]["hits"], [1, 1])
        self.assertLess(rows[-1]["native"]["nodes"], rows[0]["native"]["nodes"])
        self.assertEqual(len(rows[-1]["native"]["cpu_step_us"]), 20)
        self.assertEqual(load(self.out / "pass.json")["rules"], done["rules"])
        self.assertEqual(len(load(self.out / "rsi/review.json")["coverage"]), len(rows))
        self.assertEqual(self.call("finalize")["rules"], done["rules"])
        best = self.out / "trials" / done["parent"]
        confirm = self.out / "trials" / rows[-1]["id"]
        self.assertEqual(load(best / "result.json")["source_digest"], load(confirm / "result.json")["source_digest"])
        self.assertNotEqual(load(best / "context.json")["trial_token"], load(confirm / "context.json")["trial_token"])
        self.assertEqual(set(load(confirm / "result.json")["stage_seconds"]),
                         {"precheck", "benchmark", "profile", "validate", "cleanup"})
        save(best / "audit.json", {})
        with self.assertRaisesRegex(ValueError, "凭据"):
            self.call("status")

        self.out = self.base / "second"
        reused = self.call("init", *flags, "--max-trials", 1)
        self.assertEqual(reused["suggestion"]["scope"], "bounded")
        self.assertIn("graph-memory-veto", {x["id"] for x in reused["lessons"]})
        stopped = self.call("resume")
        self.assertEqual(stopped["stop_reason"], "trial_budget_exhausted")
        self.assertFalse(stopped["target_confirmed"])
        self.assertTrue(stopped["learning"]["complete"])
        self.assertEqual(load(self.out / "rsi/report.json")["lessons"][0]["decision"], "reuse")

    def test_custom_graph_and_external_profile_then_no_match(self):
        example = Path(__file__).resolve().parents[1] / "examples/hyperinfrarsi"
        first = self.call("init", "--graph", example / "feature-chains.json",
                          "--prof", example / "synthetic", "--target-mfu", 31)
        self.assertEqual(first["imported_profile"]["ops"][0]["name"], "Cast")
        self.assertTrue(first["suggestion"]["rule"]["id"].startswith("cast-"))
        self.assertEqual(first["profile"]["source"], "torch_cpu")
        done = self.call("resume")
        self.assertTrue(done["target_confirmed"])
        self.assertEqual(done["rules"][0]["replacement"], [])
        self.assertEqual(done["history"][-1]["native"]["audit"]["hits"], [1])
        self.out = self.base / "unrelated"
        csv = self.base / "op_statistic.csv"
        csv.write_text("OP Type,Total Time(us),Count\nMatMul,100,3\n", encoding="utf-8")
        quiet = self.call("run", "--prof", csv)
        self.assertEqual(len(quiet["history"]), 1)
        self.assertFalse(quiet["target_confirmed"])
        self.assertEqual(quiet["lessons"], [])
        self.assertFalse((self.out / "pass.json").exists())

    @skipUnless(find_spec("transformers") and find_spec("torchdata"), "Install the optional trainer dependencies")
    def test_text_trainer_runs_the_agent_rule_and_reprofiles(self):
        ctx = self.call("init", "--trainer", "--target-mfu", 31, "--max-trials", 2)
        self.assertTrue(ctx["trainer"])
        self.assertEqual(ctx["profile"]["graph"], "TextTrainer.train_step")
        proposal = self.out / "proposal.json"
        save(proposal, dict(ctx["suggestion"],
                            rule=dict(pattern=fx.DEFAULT_GRAPH["left"], replacement=["abs", "abs"])))
        candidate = self.call("step", "--proposal", proposal)
        self.assertIn(["abs", "abs"], [site["pattern"] for site in candidate["sites"]])
        done = self.call("resume")
        self.assertTrue(done["target_confirmed"])
        for row in done["history"][1:]:
            trainer = row["trainer"]
            self.assertEqual(trainer["updates"], 2)
            self.assertTrue(trainer["loss_grad_update_equal"])
            self.assertEqual(trainer["hits"], [1])
            before, after = trainer["nodes"]
            self.assertEqual(before - after, 2)
        self.assertIn("TextTrainer", (self.out / "GRAPH_REPORT.md").read_text(encoding="utf-8"))

    def test_no_run_with_wrong_config_or_preexisting_review(self):
        current = self.call("init", "--target-mfu", 29)
        self.assertEqual(current["next_action"], "confirm_best")
        raw = self.out / "rsi/review.json"
        save(raw, {"lessons": [{"validation": [{"argv": ["bad"]}]}]})
        with self.assertRaisesRegex(ValueError, "复盘记录"):
            self.call("step")
        raw.unlink()
        confirmed = self.call("step")
        self.assertTrue(confirmed["target_confirmed"])
        self.call("finalize")
        self.assertFalse((self.out / "pass.json").exists())
        config = load(self.out / "config.json")
        config["commands"]["validate"] = ["do-not-execute"]
        save(self.out / "config.json", config)
        with self.assertRaises(ValueError):
            self.call("resume")
