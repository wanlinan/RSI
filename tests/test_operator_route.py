"""Exercise paired operator proposals without running an NPU trial."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from graph_rsi.controller import Controller
from graph_rsi.experiment import scheduler
from graph_rsi.experiment.contract import DEFAULT
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment.source import sha
from graph_rsi.tools.graph import window_index


SOURCE = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
COMM = ("from graph_rsi.comm_pass import optimize_communication\n"
        "def rewrite(gm):\n    optimize_communication(gm, mode='prefetch', budget_mib=1, depth=1)\n")
FIELDS = dict(direction="reduce_cast", observation="repeated cast", mechanism="reuse",
              falsifier="unchanged cast count", source=SOURCE)


class OperatorRoute(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.out = Path(temp.name)
        rows = [dict(name="arg", op="placeholder"),
                dict(name="cast_1", target="aten._to_copy.default", inputs=["arg"], comm_type="?"),
                dict(name="ag", barrier="collective", inputs=["cast_1"]),
                dict(name="wait", barrier="wait"), dict(name="unpaired", comm_type="all_reduce"),
                dict(name="hidden", target="_c10d_functional.all_reduce.default"),
                dict(name="other", barrier="other_comm"), dict(name="free", barrier="storage_free")]
        self.rows = [dict(dict(position=i, op="call_function", target="?", inputs=[]), **row)
                     for i, row in enumerate(rows)]
        site = dict(name="ag", launch=2, wait=3, kind="fsdp_all_gather", earliest_start=1,
                    latest_wait=3, output_bytes=512, advance_compute=1, delay_compute=0,
                    private_prepare=False, extra_window_ops={})
        (self.out / "prof-t01.json").write_bytes(b"{}")
        path = self.out / "index-t01.json"
        save(path, dict(profile="t01", parent="", report=sha(b"{}"), rows=self.rows, sites=[site]))
        self.status = dict(analysis_id="t01", analysis_parent="", best_sha256="", best_id=None,
                           window_sha256=sha(path.read_bytes()), diagnosis=dict(report_sha256=sha(b"{}")),
                           candidate_analysis=True, autonomous=False, next_action="trial", min_gain=.003,
                           history=[dict(id="t01", stage="profile", sha256="", step_ms=100,
                                         rolled_back=False)], context_id="x", draft_sha256="",
                           attempts_left=2, missed_directions=[], target_speedup=.1, measured=0,
                           candidate_analyses=[])

    def test_exact_compute_node_only(self):
        index = window_index.fetch(self.out, self.status)
        region = window_index.operator_window(index, "cast_1")
        self.assertEqual(region["node"], self.rows[1])
        self.assertEqual(region["input_nodes"], self.rows[:1])
        for name in ("arg", "ag", "wait", "unpaired", "hidden", "other", "free", "cast", "absent"):
            with self.subTest(name=name):
                self.assertIsNone(window_index.operator_window(index, name))
                with self.assertRaises(ValueError):
                    self.proposal(dict(FIELDS, mode="new", operator_anchor=name))

    def proposal(self, args, **status):
        return scheduler.proposal(self.out, dict(events=[]), args, dict(self.status, **status), "t02")[0]

    def test_operator_anchor_requires_current_index_and_paired_mode(self):
        args = dict(FIELDS, mode="new", operator_anchor="cast_1")
        for status in (dict(analysis_parent="stale"), dict(window_sha256="stale"),
                       dict(autonomous=True), dict(candidate_analysis=False)):
            with self.subTest(status=status), self.assertRaises(ValueError):
                self.proposal(args, **status)
        for extra in (dict(overlap_anchor="ag"), dict(overlap_purpose="probe"),
                      dict(source=COMM), dict(operator_anchor="x" * 101)):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                self.proposal(dict(args, **extra))
        self.assertFalse((self.out / "t02.py").exists())

    def propose(self, query="cast_1", focus="graph", kind="rewrite", source=SOURCE,
                verdict="approve", affected=(2,)):
        self.reviews, self.trials, self.replays = [], [], []

        def ask(role, turn, view):
            if role == "reviewer":
                self.reviews.append(view)
                return dict(verdict=verdict, reason="independent review")
            self.assertEqual(role, "lead")
            if view["task"] == "plan":
                return dict(developer="lead", query=query, focus=focus, purpose="improve")
            self.assertEqual(view["task"], "propose")
            return dict(FIELDS, action="propose", kind=kind, source=source)

        def call(name, args):
            if name == "inspect":
                return dict(items=self.rows) if args.get("view") == "graph" else self.status
            if name == "inspect_experience":
                return dict(items=[])
            if name in ("inspect_kernel_hardware", "inspect_fx_dependency", "inspect_communication_path"):
                return {}
            if name == "replay_schedule":
                self.replays.append(args)
                return dict(replay=dict(available=True, valid=True, affected_launches=list(affected)))
            if name == "trial":
                self.trials.append(self.proposal(args))
                return {}
            self.fail(name)

        loop = Controller(SimpleNamespace(ask=ask), SimpleNamespace(call=call, out=self.out),
                          dict(rejections=[]), DEFAULT)
        loop.propose(self.status)
        return loop.log["rejections"]

    def test_reviewed_rewrite_binds_compute_node(self):
        self.assertFalse(self.propose())
        self.assertEqual(self.reviews[0]["parallelism"]["accelerator"]["ep_size"], 2)
        self.assertEqual(self.reviews[0]["exact_window"]["node"]["name"], "cast_1")
        self.assertFalse(self.replays)
        hypothesis = self.trials[0]["hypothesis"]
        self.assertEqual(hypothesis["operator_anchor"], "cast_1")
        self.assertEqual(hypothesis["reference_id"], "t01")
        self.assertEqual(hypothesis["index_sha256"], self.status["window_sha256"])
        self.assertNotIn("overlap_anchor", hypothesis)

    def test_reloads_lessons_for_another_decision_on_the_same_profile(self):
        items = [dict(qualification="validated", trial_id="a", pass_sha256="foo")]
        def call(name, args):
            self.assertEqual(name, "inspect_experience")
            return dict(items=[r for r in items if r["qualification"] == args["query"]])
        loop = Controller(SimpleNamespace(), SimpleNamespace(call=call), {}, DEFAULT)
        self.assertEqual(loop.experience(self.status)["lessons"], items)
        items.append(dict(qualification="negative", trial_id="b", pass_sha256="bar"))
        self.assertEqual(loop.experience(self.status)["lessons"], items)

    def test_first_numeric_failure_for_each_rank_in_step_order(self):
        trace = [dict(rank=0, step=9), dict(rank=0, step=10), dict(rank=7, step=3)]
        def call(name, args):
            if name == "inspect_trial_pressure":
                return dict(trial_id="t02")
            if name == "inspect" and args["view"] == "failure":
                return dict(accuracy_trace=trace)
            if name == "inspect" and args["view"] == "source":
                return dict(hypothesis=dict(operator_anchor="cast_1"))
            self.assertEqual(name, "reflect")
        def ask(role, turn, view):
            self.assertEqual(role, "lead")
            self.assertEqual(view["first_mismatch_by_rank"], [trace[2], trace[0]])
            return dict(trigger="精度超差", mechanism="转换", claim="先检查第七卡", limits="仅此形状")
        loop = Controller(SimpleNamespace(ask=ask), SimpleNamespace(call=call), {}, DEFAULT)
        loop.reflect(dict(lesson_ids_due=["t02"], context_id="ctx",
                          history=[dict(id="t02", stage="preflight", failure="numerical_mismatch")]))

    def test_rejected_plans_do_not_consume_trial(self):
        for params in (dict(kind="schedule"), dict(source=COMM), dict(focus="comm"),
                       dict(query="missing"), dict(query="wait"), dict(verdict="reject")):
            with self.subTest(params=params):
                self.assertTrue(self.propose(**params))
                self.assertFalse(self.trials)
                self.assertFalse(self.replays)

    def test_without_communication_sites_still_requires_exact_node(self):
        path = self.out / "index-t01.json"
        save(path, dict(load(path), rows=self.rows[:2], sites=[]))
        self.status["window_sha256"] = sha(path.read_bytes())
        self.assertTrue(self.propose(query="missing"))
        self.assertFalse(self.trials)
        self.assertFalse(self.propose(focus="memory"))
        self.assertEqual(self.trials[0]["hypothesis"]["operator_anchor"], "cast_1")

    def test_communication_schedule_still_requires_target_hit(self):
        plan = dict(query="ag", focus="comm", kind="schedule", source=COMM)
        self.assertTrue(self.propose(**plan, affected=()))
        self.assertTrue(self.replays)
        self.assertFalse(self.trials)
        self.assertFalse(self.propose(**plan))
        self.assertTrue(self.replays)
        hypothesis = self.trials[0]["hypothesis"]
        self.assertEqual(hypothesis["overlap_anchor"], "ag")
        self.assertNotIn("operator_anchor", hypothesis)
