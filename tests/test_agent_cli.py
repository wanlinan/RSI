"""Drive the outer agent loop through files and CLI calls, using only the simulator."""
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from graph_rsi.main import cli
from graph_rsi.backends.simulation.context import previous_experience
from graph_rsi.backends.simulation.proposal import resolve
from graph_rsi.backends.simulation.demo import Demo
from graph_rsi.experiment.records import load, save, source_hashes
from graph_rsi.experiment.contract import baseline


class AgentCliTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name) / "run"
        self.proposal = Path(tmp.name) / "proposal.json"

    def command(self, name, *args):
        with redirect_stdout(io.StringIO()):
            return cli([name, "--out", str(self.out), *args])

    def context(self):
        return json.loads((self.out / "context.json").read_text(encoding="utf8"))

    def start(self, scenario="normal", rounds=3):
        self.assertEqual(self.command("agent-init", "--max-rounds", str(rounds), "--scenario", scenario), 0)
        return self.context()

    def submit(self, changes, **fields):
        plan = dict(context_id=self.context()["context_id"], parent="baseline", changes=changes,
                    evidence="采样显示仍有未被计算覆盖的通信", hypothesis="调整通信调度能减少等待")
        plan.update(fields)
        self.proposal.write_text(json.dumps(plan, ensure_ascii=False), encoding="utf8")
        return self.command("agent-step", "--proposal", str(self.proposal))

    def reject(self, changes, **fields):
        before = self.context()
        rounds = set(self.out.glob("round-*"))
        with self.assertRaises((ValueError, RuntimeError)):
            self.submit(changes, **fields)
        self.assertEqual(self.context(), before)
        self.assertEqual(set(self.out.glob("round-*")), rounds)

    def result(self, number):
        folder = self.out / f"round-{number:04}"
        decision = json.loads((folder / "decision.json").read_text(encoding="utf8"))
        self.assertIs(decision["simulation"], True)
        rows = list(map(json.loads, (folder / "trials.jsonl").read_text(encoding="utf8").splitlines()))
        self.assertEqual([r["spec"] for r in rows[:2]], [baseline(), baseline()])
        screens = [r for r in rows if r["name"].endswith("-screen")]
        self.assertEqual(len(screens), int(number != 1))
        return decision, rows

    def test_feedback_parent_and_budget(self):
        initial = self.start()
        self.assertIs(initial["simulation"], True)
        self.assertIsNone(initial["best"])
        self.assertEqual(initial["history"], [])
        self.assertEqual(initial["remaining_rounds"], 3)
        self.assertTrue(initial["profile"]["ops"])
        self.assertTrue(initial["sites"])
        self.assertEqual(len(self.result(1)[1]), 2)

        self.assertEqual(self.submit({"fsdp_allgather_prefetch": True}), 0)
        decision, rows = self.result(2)
        self.assertEqual(decision["status"], "baseline")
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[2]["status"], "memory")
        failure = self.context()["history"][0]["memory"]
        self.assertEqual(failure["max_extra_mib"], 1536.)
        self.assertEqual({(v["rank"], v["metric"]) for v in failure["violations"]},
                         {(i, k) for i in range(8) for k in ("allocated", "reserved")})
        self.assertIsNone(self.context()["best"])
        self.assertNotEqual(initial["context_id"], self.context()["context_id"])

        reduce = {"fsdp_overlap_grad_reduce": True}
        self.reject(reduce, context_id=initial["context_id"])
        self.reject({"fsdp_allgather_prefetch": True})
        self.assertEqual(self.submit(reduce), 0)
        accepted, rows = self.result(3)
        self.assertEqual(accepted["status"], "accepted")
        self.assertEqual(len(accepted["windows"]), 2)
        self.assertEqual(len(rows), 2 + 1 + 8)
        self.assertEqual(self.context()["best"], {**baseline(), **reduce})
        self.assertEqual(self.submit({"fsdp_bucketing": True}, parent="best"), 0)
        final, rows = self.result(4)
        combined = dict(baseline(), **reduce, fsdp_bucketing=True)
        self.assertEqual(rows[2]["spec"], combined)
        self.assertEqual(final["spec"], combined)
        ctx = self.context()
        self.assertEqual(ctx["best"], combined)
        self.assertEqual(ctx["limits"], initial["limits"])
        self.assertEqual(len(ctx["history"]), 3)
        self.assertEqual(ctx["remaining_rounds"], 0)
        self.reject({"aclgraph_mode": "static"})
        with self.assertRaises(ValueError):
            cli(["verify", "--repo", ".", "--out", str(self.out.parent / "check"),
                 "--decision", str(self.out / "round-0004/decision.json")])

    def test_no_replacement_by_slower_or_over_budget_candidate(self):
        self.start()
        prefetch = dict(fsdp_allgather_prefetch=True, max_in_flight_gb=.0625)
        self.assertEqual(self.submit(prefetch), 0)
        winner = dict(baseline(), **prefetch)
        self.assertEqual(self.context()["best"], winner)
        self.assertEqual(self.submit({"fsdp_overlap_grad_reduce": True}), 0)
        self.assertEqual(self.result(3)[0]["status"], "accepted")
        self.assertEqual(self.context()["best"], winner)
        self.assertEqual(self.submit({"fsdp_allgather_prefetch": True}), 0)
        self.assertEqual(self.result(4)[1][2]["status"], "memory")
        self.assertEqual(self.context()["best"], winner)

    def test_invalid_proposals_do_not_consume_rounds(self):
        self.start(rounds=1)
        valid = {"fsdp_overlap_grad_reduce": True}
        for fields in ({"evidence": " "}, {"hypothesis": ""}, {"parent": "best"},
                       {"parent": "unknown"}, {"limits": {"min_gain": 0}}, {"command": "ignored"}):
            with self.subTest(fields=fields):
                self.reject(valid, **fields)
        rule = dict(kind="reuse", op="aten.index_select.default", span=10)
        for changes in ({}, {**valid, "steps": 1}, {**valid, "memory_mib": 4096},
                        {"fsdp_bucketing": 1}, {"rules": [dict(rule, kind="unregistered")]},
                        {"rules": [dict(rule, span=0)]}, {"rules": [dict(rule, module="untrusted")]}):
            with self.subTest(changes=changes):
                self.reject(changes)
        self.assertEqual(self.submit({"rules": [rule]}, evidence="GatherV3 热点与图中重复索引吻合",
                                     hypothesis="复用索引结果可减少重复计算"), 0)
        self.assertEqual(self.result(2)[0]["status"], "accepted")

    def test_confirmation_can_overrule_screen(self):
        self.start("regression")
        self.assertEqual(self.submit({"fsdp_overlap_grad_reduce": True}), 0)
        decision, rows = self.result(2)
        self.assertEqual(rows[2]["status"], "ok")
        self.assertEqual(decision["status"], "baseline")
        self.assertEqual(decision["failure"], "regression")
        self.assertIsNone(self.context()["best"])

    def test_two_invalid_trials_stop_across_calls(self):
        self.start("quality")
        self.assertEqual(self.submit({"fsdp_overlap_grad_reduce": True}), 0)
        self.assertEqual(self.result(2)[1][2]["status"], "invalid")
        self.assertEqual(self.submit({"fsdp_bucketing": True}), 2)
        self.assertEqual(self.result(3)[1][2]["status"], "invalid")
        self.assertIsNone(self.context()["best"])
        self.reject({"aclgraph_mode": "static"})

    def test_parent_can_keep_consumed_rewrite_while_adding_another_feature(self):
        # A previous rewrite exposed a new site. It disappeared after the best graph used it.
        rules = [dict(kind="reuse", op="aten.index_select.default", span=10),
                 dict(kind="reuse", op="aten._to_copy.default", span=8)]
        ctx = dict(context_id="v3", sites=[rules[0]], best=dict(baseline(), rules=rules))
        plan = dict(parent="best", context_id="v3", changes={"fsdp_bucketing": True},
                    evidence="测到小通信", hypothesis="合并小通信")
        self.assertEqual(resolve(plan, ctx, [])["rules"], rules)
        with self.assertRaises(ValueError):
            resolve({**plan, "parent": "baseline", "changes": {"rules": rules}}, ctx, [])

    def test_reinitialize_with_text_experience_without_carrying_decisions(self):
        self.start()
        self.submit({"fsdp_overlap_grad_reduce": True}, reflection="原图通信未覆盖")
        old = self.out
        self.out = old.parent / "fresh"
        self.command("agent-init", "--experience", str(old), "--max-rounds", "1")
        ctx = self.context()
        self.assertIsNone(ctx["best"])
        self.assertEqual(ctx["history"], [])
        self.assertEqual(ctx["prior_experience"][0]["reflection"], "原图通信未覆盖")
        self.assertNotIn("spec", ctx["prior_experience"][0])
        save(old / "context.json", dict(load(old / "context.json"), simulation=False))
        with self.assertRaises(ValueError):
            previous_experience(old, False)

    def test_preflight_and_hash_guards(self):
        for switch, value in (("--min-gain", ".01"), ("--memory-slack", ".1"),
                              ("--memory-mib", "1100"), ("--max-rounds", "0")):
            with self.assertRaises(ValueError):
                self.command("agent-init", switch, value)
        ctx = self.start()
        with self.assertRaises(ValueError):
            self.command("agent-step", "--proposal", str(self.proposal), "--repo", ".")
        self.reject({"rules": [dict(kind="inverse_transpose", op="aten.transpose.int", span=1)]})
        self.reject({"max_in_flight_gb": .0625, "fsdp_bucketing": True})
        self.reject({"aclgraph_mode": "static", "fsdp_bucketing": True,
                     "fsdp_overlap_grad_reduce": True, "fsdp_allgather_prefetch": True,
                     "rules": ctx["suggested_rules"][:1]})
        self.assertIn("legacy/generated_passes/inverse_transpose.py", source_hashes())
        with patch("graph_rsi.backends.simulation.protocol.source_hashes", return_value={}):
            self.reject({"fsdp_overlap_grad_reduce": True})
        save(self.out / "context.json", dict(ctx, remaining_rounds=99))
        self.reject({"fsdp_overlap_grad_reduce": True})

    def test_source_change_during_screen_aborts_instead_of_learning(self):
        self.start()
        actual = source_hashes()

        def current_source():
            return {} if (self.out / "round-0002/03-screen/rank-0.json").exists() else actual

        with patch("graph_rsi.backends.simulation.protocol.source_hashes", current_source), self.assertRaises(RuntimeError):
            self.submit({"fsdp_overlap_grad_reduce": True})
        self.assertEqual(load(self.out / "round-0002/decision.json")["status"], "aborted")
        self.assertEqual(load(self.out / "state.json")["history"], [])

    def test_live_profile_refresh_after_promotion_without_real_npu(self):
        class FakeDevice(Demo):
            def __init__(self, repo, out, cfg):
                super().__init__(cfg)
                self.identity["backend"] = "fake"

            def execute(self, path, spec, timeout, profile=False):
                if profile:
                    Demo(dict(self.contract, steps=self.contract["warmup"] + 2)).execute(path, spec, timeout)
                    target = path / "profile/rank_0/ASCEND_PROFILER_OUTPUT"
                    target.mkdir(parents=True)
                    name = "Cast" if spec == baseline() else "GatherV3"
                    (target / "op_statistic.csv").write_text(f"OP Type,Count,Total Time(us)\n{name},2,12\n")
                else:
                    super().execute(path, spec, timeout)

        with patch("graph_rsi.backends.simulation.protocol.Ascend", FakeDevice):
            self.command("agent-init", "--repo", ".")
            self.assertEqual(self.context()["profile"]["target"], "baseline")
            for flag in ("fsdp_overlap_grad_reduce", "fsdp_bucketing"):
                save(self.proposal, dict(parent="baseline", context_id=self.context()["context_id"],
                                         changes={flag: True}, evidence="通信", hypothesis="重叠或分桶"))
                self.command("agent-step", "--repo", ".", "--proposal", str(self.proposal))
                self.assertEqual(self.context()["profile"]["target"], "round-0002")
                self.assertEqual(self.context()["profile"]["ops"][0]["name"], "GatherV3")
        self.assertEqual(load(self.out / "round-0002/profile.json")["ops"][0]["name"], "Cast")
        self.assertFalse((self.out / "round-0003/next-profile-job").exists())
