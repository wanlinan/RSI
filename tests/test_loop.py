"""Closed loop integration tests. Only synthetic observations are used."""
import io
import json
import tempfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest import TestCase

from graph_rsi.main import DEFAULT, cli
from graph_rsi.backends.simulation.demo import Demo, example_profile
from graph_rsi.legacy.campaign import Campaign
from graph_rsi.experiment.records import load, lock
from graph_rsi.legacy.policy import baseline, designs, key, learn, propose


class LoopTest(TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        quiet = redirect_stdout(io.StringIO())
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)
        self.cfg = dict(DEFAULT, steps=7, warmup=2)

    def run_case(self, case="normal", **options):
        return Campaign(Demo(self.cfg, case), self.out, self.cfg, **options).run(1)

    def rows(self, i=1):
        path = self.out / f"round-{i:04}" / "trials.jsonl"
        return list(map(json.loads, path.read_text(encoding="utf8").splitlines()))

    def test_policy_persists_and_changes_next_round(self):
        r = self.run_case()
        self.assertEqual(r["status"], "accepted")
        self.assertTrue(r["simulation"])
        self.assertEqual(len(r["windows"]), 2)
        self.assertTrue(r["spec"]["rules"])
        rows = self.rows()
        self.assertTrue(any(i["status"] == "memory" for i in rows))
        self.assertTrue(any(i["status"] == "ok" and len(i["spec"]["rules"]) > 1 for i in rows))
        self.assertEqual(len(rows), 2 + self.cfg["candidates"] + 8)
        state = load(self.out / "state.json")
        self.assertTrue(state["tight"])
        self.run_case()
        self.assertEqual(self.rows(2)[2]["spec"], r["spec"])
        self.assertEqual(load(self.out / "round-0002/policy-in.json"), state)
        self.assertIn("模拟", (self.out / "round-0001/report.md").read_text(encoding="utf8"))
        self.assertNotEqual(self.rows()[2]["spec"], self.rows(2)[2]["spec"])

    def test_memory_no_winner(self):
        result = self.run_case("memory")
        self.assertEqual(result["status"], "baseline")
        self.assertTrue(all(i["status"] == "memory" for i in self.rows()[2:]))
        self.assertIsNone(load(self.out / "state.json")["champion"])

    def test_quality_last_rank_stops(self):
        self.assertEqual(self.run_case("quality")["status"], "stopped")
        self.assertEqual(len(self.rows()), 4)
        self.assertIn("rank 3 step 7", self.rows()[-1]["reason"])

    def test_no_effect_rejected(self):
        self.run_case("noop")
        self.assertEqual(self.rows()[2]["status"], "no_effect")
        self.assertTrue(all(not i["spec"]["rules"] or i["status"] == "no_effect" for i in self.rows()))

    def test_regression_on_confirm(self):
        result = self.run_case("regression")
        self.assertEqual(result["status"], "baseline")
        self.assertEqual(result["spec"], baseline())
        self.assertEqual(result["failure"], "regression")
        self.assertIsNone(load(self.out / "state.json")["champion"])

    def test_flat_and_fixed(self):
        result = self.run_case("flat", fixed=True)
        self.assertEqual(result["status"], "baseline")
        self.assertEqual(load(self.out / "state.json"), {"champion": None})
        self.run_case("flat", fixed=True)
        self.assertEqual([r["spec"] for r in self.rows()], [r["spec"] for r in self.rows(2)])

    def test_one_rank_missing_or_invalid_control_cannot_win(self):
        class Incomplete(Demo):
            def execute(self, path, spec, timeout, profile=False):
                super().execute(path, spec, timeout)
                if "control" in path.name:
                    (path / "rank-7.json").unlink()

        with self.assertRaisesRegex(RuntimeError, "基线无效"):
            Campaign(Incomplete(self.cfg), self.out, self.cfg).run(1)
        self.assertFalse((self.out / "state.json").exists())
        self.assertEqual(load(self.out / "round-0001/decision.json")["status"], "aborted")

    def test_cannot_mix_or_double_write(self):
        with lock(self.out), self.assertRaisesRegex(RuntimeError, "已有任务"):
            self.run_case()
        self.run_case()
        self.cfg["memory_mib"] += 1
        with self.assertRaises(ValueError):
            self.run_case()

    def test_plan_is_profile_and_graph_dependent(self):
        p = example_profile()
        sites = [dict(kind="reuse", op="aten.index_select.default", count=3),
                 dict(kind="reuse", op="aten._to_copy.default", count=1)]
        self.assertEqual(designs(p, []), [])
        self.assertEqual(designs(p, sites)[0]["op"], sites[0]["op"])
        p["ops"][0]["share"] = .001
        self.assertEqual(designs(p, sites)[0]["op"], sites[1]["op"])
        self.assertEqual(designs({**p, "ops": []}, sites), [])
        state = {}
        rejected, _ = propose(p, sites, state, [], None)
        learn(state, rejected, "memory")
        next_spec, _ = propose(p, sites, state, [], None)
        self.assertNotEqual(key(rejected), key(next_spec))

    def test_auto_profile_is_separate_and_refreshes_on_champion(self):
        class Collect(Demo):
            profiles = []

            def execute(self, path, spec, timeout, profile=False):
                if profile:
                    self.profiles.append(spec)
                    Demo(dict(self.contract, steps=self.contract["warmup"] + 2)).execute(path, spec, timeout)
                    dst = path / "profile/rank_0/test/ASCEND_PROFILER_OUTPUT"
                    dst.mkdir(parents=True)
                    (dst / "op_statistic.csv").write_text("OP Type,Count,Total Time(us)\nCast,2,500\n")
                else:
                    super().execute(path, spec, timeout)

        backend = Collect(self.cfg)
        backend.identity["backend"] = "test"
        Campaign(backend, self.out, self.cfg).run(2)
        self.assertEqual(backend.profiles[0], baseline())
        self.assertEqual(backend.profiles[1], load(self.out / "round-0001/decision.json")["spec"])
        self.assertTrue(all("profile" not in row["name"] for row in self.rows()))
        self.assertEqual(len(backend.profiles), 2)

    def test_cli_stops(self):
        self.assertEqual(cli(["demo", "--scenario", "quality", "--out", str(self.out)]), 2)
        self.assertFalse((self.out / "round-0002").exists())

    def test_independent_recheck_and_reject_simulated_deployment(self):
        plan = self.run_case()
        target = self.out / "recheck"
        decision = self.out / "round-0001/decision.json"
        with self.assertRaisesRegex(ValueError, "真机方案"):
            cli(["verify", "--out", str(target), "--repo", ".", "--decision", str(decision)])
        fresh = Campaign(Demo(self.cfg), target, self.cfg)
        result = fresh.run(1, replay=plan["spec"])
        self.assertEqual(result["status"], "accepted")
        self.assertEqual(result["spec"], plan["spec"])
        self.assertEqual(len(result["windows"]), 2)
        self.assertFalse(list(target.rglob("*screen")))

    def test_invalid_persisted_suggestions(self):
        from graph_rsi.legacy.policy import validate_spec
        for spec in (dict(baseline(), training_steps=2), dict(baseline(), aclgraph_mode="dynamic"),
                     dict(baseline(), rules=[dict(kind="unknown", op="ignore", span=4)])):
            with self.assertRaises(ValueError):
                validate_spec(spec)

    def test_strict_recheck_limits(self):
        from graph_rsi.legacy.cli import recheck_config
        original = dict(memory_slack=.01, memory_mib=2048., min_gain=.04)
        cfg = recheck_config({"limits": original})
        self.assertEqual((cfg["memory_slack"], cfg["memory_mib"], cfg["min_gain"]), (.01, 1024., .04))
        with self.assertRaises(ValueError):
            recheck_config({})
