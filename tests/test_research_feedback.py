from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from graph_rsi.agents.persistent import Research
from graph_rsi.backends.npu.job import _pass_diagnostic
from graph_rsi.controller import Controller
from graph_rsi.experiment import critical_path, session
from graph_rsi.experiment.judge import DEFAULT


class ResearchFeedback(TestCase):
    def test_same_fx_is_diagnostic_only_and_requires_all_ranks_on_one_parent(self):
        audit = [dict(before="start", after="a"), dict(before="start", after="b")]
        first = dict(id="t1", stage="preflight", parent="p", decision="discard",
                     sha256="one", metrics=dict(step_ms=100, audit=audit))
        second = dict(first, id="t2", sha256="two", metrics=dict(step_ms=102, audit=audit))
        rows = session._history([first, second], "8,9")
        self.assertNotIn("same_fx_by_rank", rows[0])
        self.assertEqual(rows[1]["same_fx_by_rank"],
                         dict(trial="t1", ranks=2, prior_ms=100, diagnostic_only=True))
        self.assertEqual(rows[1]["step_ms"], 102)
        self.assertNotIn("same_fx_by_rank", second)
        for other in [dict(second, parent="q"), dict(second, stage="verify"), dict(second, restore=True),
                      dict(second, decision="failed"), dict(second, sha256="one")]:
            self.assertNotIn("same_fx_by_rank", session._history([first, other], "8,9")[-1])
        for records in [audit[:1], audit[::-1], [audit[0], dict(audit[1], before="different")],
                        [audit[0], dict(audit[1], after="c")], [audit[0], {}]]:
            other = dict(second, metrics=dict(step_ms=102, audit=records))
            self.assertNotIn("same_fx_by_rank", session._history([first, other], "8,9")[-1])

    def test_killed_worker_exposes_only_observed_progress_and_control_contention(self):
        from graph_rsi.backends.npu.job import _termination_progress
        from graph_rsi.experiment.rounds import _summary
        log = ("Training:   3%| | 1/30 [00:31]\rTraining:   7%| | 2/30 [00:33]\n"
               "failed (exitcode: -9) local_rank: 0 (pid: 123) of binary: /private/path\n")
        result = _termination_progress(log)
        self.assertEqual(result, dict(diagnostic_only=True, first_reported_local_rank=0,
                                      last_logged_step=2, total_steps=30))
        self.assertEqual(_termination_progress("SIGKILL"), {"diagnostic_only": True})
        control = dict(available=False, busy_parent="A1", queued_before=["B"])
        event = dict(id="t1", stage="preflight", decision="failed", sha256="x",
                     metrics=dict(reason="process_killed", termination=result, contemporary_parent=control))
        self.assertEqual(session._short(event)["contemporary_parent"], control)
        for row in (session._short(event), _summary(event)):
            self.assertEqual(row["termination"], result)
            self.assertEqual(row["decision"], "failed")
            self.assertIsNone(row.get("step_ms"))

    def test_guard_hits_are_not_presented_as_runtime_branch_hits(self):
        def trace(*lines):
            return dict(hp=dict(runtime_delta=dict(lines={"muon": list(lines)})))

        metrics = dict(audit=[trace(213, 214), trace(213, 214, 217), trace(213, 214), {}],
                       layer_hits=[[1]] * 4)
        event = dict(id="t56", stage="preflight", sha256="x", decision="discard", metrics=metrics)
        info = session._short(event)
        self.assertEqual(info["layer_hits"], metrics["layer_hits"])
        self.assertEqual(info["hp_warmup"]["by_module"], [
            dict(module="muon", ranks=[0, 2], lines="213,214", truncated=False),
            dict(module="muon", ranks=[1], lines="213,214,217", truncated=False)])
        self.assertNotIn("hp_warmup", session._short(dict(event, metrics=dict(audit=[{}, {"hp": None}]))))
        legacy = {"hp": {"executed_lines": {"x": list(range(1, 50))}}}
        info = session._short(dict(event, metrics=dict(audit=[legacy])))
        self.assertTrue(info["hp_warmup"]["by_module"][0]["truncated"])
        self.assertNotIn("audit", info)

    def test_only_fixed_target_modes_show_the_legacy_speedup(self):
        loop = Controller(SimpleNamespace(), SimpleNamespace(call=Mock()), dict(rejections=[]), DEFAULT)
        status = dict(min_gain=.003, target_speedup=1.02)
        self.assertEqual(loop.objective(status)["target_speedup"], 1.02)
        goal = loop.objective(dict(status, until_deadline=True))
        self.assertNotIn("target_speedup", goal)
        self.assertIn("当前最优父版", goal["goal"])
        self.assertEqual(goal["min_gain"], .003)

    def test_preflight_scale_uses_the_winning_timed_run_only(self):
        loop = Controller(SimpleNamespace(), SimpleNamespace(call=Mock()), dict(rejections=[]), DEFAULT)
        base = dict(id="t00", stage="baseline", decision="ok", step_ms=1700, sha256="")
        row = dict(id="t45", stage="preflight", decision="keep", step_ms=1532.8324705, sha256="parent",
                   contemporary_parent=dict(a1_ms=1524., a2_ms=1526.))
        history = [base, row, dict(row, id="t46", stage="verify", decision="accepted", step_ms=1525.),
                   dict(row, id="t47", stage="profile-pass", step_ms=1675.),
                   dict(row, id="t50", sha256="loser", decision="discard", step_ms=1535.)]
        status = dict(history=history, min_gain=.003, until_deadline=True, best_id="t45",
                      best_sha256="parent", analysis_parent="parent")
        goal = loop.objective(status)["preflight_reference"]
        self.assertEqual((goal["parent_id"], goal["parent_step_ms"]), ("t45", row["step_ms"]))
        self.assertAlmostEqual(goal["required_ms"], 4.5984974115)
        restore = dict(status, history=[base, dict(row, restore=True)], min_gain=.01)
        self.assertAlmostEqual(loop.objective(restore)["preflight_reference"]["required_ms"], 15.328324705)
        for edits in (dict(history=[base]), dict(analysis_parent="archive"), dict(best_id="t46"),
                      dict(best_id="t50"), dict(history=[base, dict(row, sha256="another")])):
            self.assertNotIn("preflight_reference", loop.objective({**status, **edits}))
        for bad in (None, True, 0, -1, float("inf"), float("nan")):
            self.assertFalse(loop.preflight_reference(dict(status, history=[base, dict(row, step_ms=bad)])))

    def test_steering_distinguishes_new_edits_from_inherited_hits(self):
        loop = Controller(SimpleNamespace(), SimpleNamespace(call=Mock()), dict(rejections=[]), DEFAULT)
        loop.ask = Mock(return_value={"guidance": "ok"})
        trial = dict(id="t65", stage="preflight", decision="discard", sha256="a",
                     hits=[19] * 8, layer_hits=[[1, 3, 6, 9]] * 8)
        long_chain = dict(trial, id="t69", hits=[12] * 8, layer_hits=[[1] * 9 + [3]] * 8)
        status = dict(analysis_parent="", best_id=None, best_sha256="", min_gain=.003,
                      history=[trial, long_chain, dict(id="t70", stage="preflight", decision="failed")],
                      target_speedup=1.02)
        loop.steer(status)
        first, second, failure = loop.ask.call_args.kwargs["recent"]
        self.assertEqual(first["chain_hits_by_rank"], [19] * 8)
        self.assertEqual(first["added_layer_hits_by_rank"], [9] * 8)
        self.assertEqual(second["added_layer_hits_by_rank"], [3] * 8)
        self.assertNotIn("added_layer_hits_by_rank", failure)
        self.assertEqual(trial["hits"], [19] * 8)
        self.assertEqual(trial["layer_hits"], [[1, 3, 6, 9]] * 8)

    def test_steering_refreshes_on_first_baseline_and_shares_the_scale(self):
        loop = Controller(SimpleNamespace(), SimpleNamespace(call=Mock()), dict(rejections=[]), DEFAULT)
        loop.ask = Mock(return_value={"guidance": "ok"})
        status = dict(analysis_parent="", best_id=None, best_sha256="", min_gain=.003,
                      history=[], target_speedup=1.02)
        loop.steer(status)
        self.assertNotIn("preflight_reference", loop.ask.call_args.kwargs["objective"])
        status["history"].append(dict(id="t00", stage="baseline", decision="ok", step_ms=1500))
        loop.steer(status)
        loop.steer(status)
        self.assertEqual(loop.ask.call_count, 2)
        sent = loop.ask.call_args.kwargs
        self.assertEqual(sent["objective"], loop.objective(status))
        self.assertEqual(sent["objective"]["preflight_reference"]["required_ms"], 4.5)
        self.assertEqual(sent["progress"]["parent_step_ms"], 1500)

    def test_operator_costs_bound_to_trial_and_isolated_from_reviewer(self):
        team = SimpleNamespace(ask=Mock(return_value=dict(guidance="look at the slowest rank")))
        tools = SimpleNamespace(call=Mock(), spec=dict(device=dict(executor="local"), profile_candidates=True))
        loop = Controller(team, tools, dict(rejections=[]), DEFAULT)
        loop.out = Path("campaign")
        evidence = dict(available=True, diagnostic_only=True)
        status = dict(history=[], analysis_parent="", min_gain=.003, target_speedup=1.02,
                      candidate_analyses=[dict(trial_id="t10")])
        with patch("graph_rsi.experiment.operator_deltas.compare", return_value=evidence) as compare, \
                patch.object(critical_path, "brief", return_value=dict(trial_id="t10", available=True,
                             slowest=[], signals=[], mean_delta_ms={})):
            loop.ask("optimizer", task="candidate", trial_id="t10")
            self.assertEqual(team.ask.call_args.args[2]["operator_deltas"], evidence)
            loop.steer(status)
            self.assertEqual(team.ask.call_args.args[2]["feedback"]["profile_only"]["operator_deltas"], evidence)
            loop.ask("reviewer", task="review")
            self.assertNotIn("operator_deltas", team.ask.call_args.args[2])
            compare.assert_called_once_with(loop.out, "t10")
            loop.ask("optimizer", task="reflect", trial_id="t11")
            self.assertEqual(compare.call_count, 2)

    def test_rank_feedback_keeps_peer_changes_separate_and_optional(self):
        table = dict(columns=["step", "rank", "free", "wait"], rows=[[10, 6, -3., 281.], [10, 7, 181., None]])
        report = dict(available=True, trial_id="t72", parent="a", candidate="b", paired_delta_ms=table,
                      possible_cross_group_links=[dict(peer=6, waiting_rank=7)], private="omit")
        with patch.object(critical_path, "read", return_value=report):
            summary = critical_path.rank_context(Path("campaign"), "t72")
            self.assertEqual(summary["paired_delta_ms"], table)
            self.assertTrue(summary["diagnostic_only"])
            self.assertNotIn("private", summary)
            self.assertFalse(critical_path.rank_context(Path("campaign"), "t71"))
        with patch.object(critical_path, "read", side_effect=OSError("missing capture")):
            self.assertEqual(critical_path.rank_context(Path("campaign"), "t72"), {})

    def test_direct_lead_and_optimizer_can_use_the_same_measured_rank_deltas(self):
        team = SimpleNamespace(live=SimpleNamespace(workspace="private"))
        tools = SimpleNamespace(call=Mock(), spec=dict(device=dict(executor="local"), profile_candidates=True))
        loop = Controller(team, tools, dict(rejections=[]), DEFAULT)
        loop.out = Path("campaign")
        loop.ask = Mock(return_value=dict(guidance=""))
        status = dict(history=[], analysis_parent="", min_gain=.003, target_speedup=1.02,
                      candidate_analyses=[dict(trial_id="t72")])
        evidence = dict(trial_id="t72", diagnostic_only=True, candidate="b")
        with patch.object(critical_path, "rank_context", return_value=evidence) as read, \
                patch.object(loop, "operator_costs", return_value={}), \
                patch.object(critical_path, "brief", return_value=dict(available=True, trial_id="t72",
                             slowest=[], signals=[], mean_delta_ms={})):
            loop.steer(status)
            self.assertEqual(loop.ask.call_args.kwargs["feedback"]["profile_only"]["rank_context"], evidence)
            self.assertEqual(loop.rank_context["t72"], evidence)
            read.assert_called_once_with(loop.out, "t72")

    def test_candidate_failure_does_not_disclose_log_or_paths(self):
        raw = ('[rank3]:   File "<graph_pass_' + 'f' * 64 + '>", line 13, in rewrite\n'
               '[rank3]: NameError: name \'sensitive_input\' is not defined in /private/data\n')
        lines, note = _pass_diagnostic(raw)
        self.assertEqual(lines, [13])
        self.assertEqual(note["error"], "NameError")
        self.assertEqual(note["line"], 13)
        self.assertNotIn("sensitive", str(note))
        self.assertNotIn("/private", str(note))
        self.assertEqual(_pass_diagnostic("NameError: unrelated"), ([], None))

    def test_interleaved_rank_failures_are_kept_separate(self):
        frame = '  File "<graph_pass_' + 'a' * 64 + '>", line 53, in rewrite'
        raw = "\n".join([
            "[rank1]: " + frame, "[rank3]: " + frame,
            "[rank0]: ValueError: Schedule changed FX operations, metadata or dependencies",
            "[rank3]: ValueError: /private/guard", "[rank1]: ValueError: unknown details",
            "[rank5]: ValueError: no_effect", "[rank2]: " + frame, "[rank4]: NameError: secret",
            "[rank2]:   File '/private/path', line 1", "[rank2]: NameError: other",
        ])
        lines, note = _pass_diagnostic(raw)
        self.assertEqual(lines, [53])
        self.assertEqual(note["by_rank"], [
            dict(error="schedule_graph", line=None, ranks=[0]),
            dict(error="ValueError", line=53, ranks=[1, 3]),
            dict(error="no_effect", line=None, ranks=[5]),
        ])
        self.assertNotIn("private", str(note))
        self.assertNotIn("secret", str(note))
        _, single = _pass_diagnostic(frame + "\nValueError: unknown details")
        self.assertEqual(single["line"], 53)
        self.assertNotIn("by_rank", single)

    def test_only_one_pause_reassessment_without_device_submission(self):
        live = SimpleNamespace(submission=Mock(return_value=None), pause_reason="no safe measurement")
        team = SimpleNamespace(live=live, ask=Mock(return_value=dict(guidance="check assumptions")))
        tools = SimpleNamespace(call=Mock())
        loop = Controller(team, tools, dict(rejections=[]), DEFAULT)
        status = dict(history=[], analysis_parent="", measured_left=2, min_gain=.003, target_speedup=1.02)
        self.assertIsNone(loop.propose(status))
        self.assertEqual(loop.propose(status), "optimizer_paused")
        self.assertEqual(team.ask.call_count, 2)
        feedback = team.ask.call_args.args[2]["feedback"]
        self.assertEqual(feedback["pause_request"], live.pause_reason)
        self.assertEqual(loop.log["pauses"][-1]["reason"], live.pause_reason)
        tools.call.assert_not_called()

    def test_replay_diagnostic_reaches_next_feedback(self):
        diag = dict(stage="rewrite", attempt=2, line=7, hint="idempotence")
        tools = SimpleNamespace(call=Mock(return_value=dict(replay=dict(
            available=True, valid=False, reason="rewrite_failed", diagnostic=diag))))
        loop = Controller(SimpleNamespace(), tools, dict(rejections=[]), DEFAULT)
        loop.autonomous = True
        status = dict(context_id="c", next_action="trial")
        author = dict(scope=dict(anchor="ag"), source="s", kind="schedule", direction="prefetch",
                      report="o\nm\nf")
        loop.submit(status, {}, {}, author, 1, "d", "chain", None)
        self.assertEqual(loop.revision_context(status)["feedback"]["validation"]["reason"]["diagnostic"], diag)
        self.assertEqual(tools.call.call_count, 1)

    def test_research_sees_actual_verification_by_chain(self):
        trial = dict(id="t11", stage="preflight", sha256="chain")
        check = session._short(dict(id="t12", stage="verify", sha256="chain", decision="rejected",
            metrics=dict(gate=.015, windows=[dict(control=dict(step_ms=101), candidate=dict(step_ms=100),
                                                gain=.0099, variation=.015, accepted=False, reasons=["steady_gain"])])))
        status = dict(history=[trial, check], analysis_parent="", candidate_analyses=[
            dict(parent="", trial_id="t11", direction="prefetch", gain=.02)])
        with patch.object(critical_path, "brief", return_value=dict(available=True, slowest=[dict(step=9)],
                                                                   signals=["slowest_rank_changed"])):
            row, = Research.recent_outcomes(SimpleNamespace(out=None), status)
        self.assertEqual(row["historical_gain"], .02)
        self.assertEqual(row["verification"]["decision"], "rejected")
        self.assertEqual(row["verification"]["gate"], .015)
        self.assertEqual(row["verification"]["windows"][0]["control_ms"], 101)
        self.assertEqual(row["slowest"][0]["step"], 9)

    def test_compare_each_steps_stragglers_after_rank_switch(self):
        def report(slow, values):
            rows = [dict(rank=i, stage_us=stage, exposed_us=exposed, compute_us=0, overlap_us=0, free_us=0)
                    for i, (stage, exposed) in enumerate(values)]
            return dict(rank_imbalance=dict(available=True, ranks=[0, 1], rank_count=2, steps=[
                dict(step=9, slowest_rank=slow, by_rank=rows)]))
        a = report(0, [(12000, 5000), (10000, 9000)])
        b = report(1, [(7000, 1000), (11000, 8000)])
        with patch.object(critical_path.cause, "compare",
                          return_value=dict(available=True, ranks=[0, 1], steps=[9], complete=True, signals=[])):
            data = critical_path._compare({}, [a, b])
        row, = data["slowest"]
        self.assertEqual(row["max_stage_delta_ms"], -1)
        self.assertEqual(row["slowest_delta_ms"]["exposed"], 3)
        self.assertEqual(data["mean_delta_ms"]["exposed"], -2.5)
