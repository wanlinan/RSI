"""Exercise the normal shell path without a live model or a device."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from uuid import uuid4
import json

from graph_rsi.agents import direct
from graph_rsi.controller import Controller
from graph_rsi.agents.team import instructions


class DirectTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_review_response_stays_in_the_complete_report(self):
        live = direct.Direct.__new__(direct.Direct)
        live.loop = Mock(revision="rev")
        live.loop.team.sessions = {"optimizer": dict(backend=Mock(), instructions="research", log={})}
        live.loop.team.directory = live.workspace = self.root
        live.layers, live.space = [], Mock()
        view = dict(brief=dict(review=dict(comments="shape"), review_assessment="defer"))
        for suffix in ("", "\n[检视处理] keep the guard"):
            with patch.object(direct, "develop", return_value="faster" + suffix) as develop, \
                    patch.object(direct, "freeze", return_value={}) as freeze:
                result = live.exchange(view)
                self.assertIn("defer", develop.call_args.args[3])
                self.assertEqual(freeze.call_args.args[3], "faster" + suffix)
                self.assertEqual(set(result), {"result"})

    def test_direct_report_and_brief_are_not_duplicated(self):
        live = direct.Direct.__new__(direct.Direct)
        loop = live.loop = Controller.__new__(Controller)
        loop.team, loop.log, loop.tools = SimpleNamespace(live=live), {}, Mock()
        loop.team.sessions = {"optimizer": dict(backend=Mock(), instructions="research", log={})}
        loop.team.directory = live.workspace = self.root
        loop.revision, loop.review, loop.autonomous = "rev", None, True
        loop.current_objective, loop.guidance = {"goal": "step time"}, "avoid materialization"
        loop.limits, loop.turn = {}, 0
        live.layers, live.space = [], Mock()
        live.space.draft = self.root
        (self.root / "pass.py").write_text("def rewrite(gm): return gm", encoding="utf8")
        report = "x.py:123\n\n" + "完整报告\n" * 1600 + "[检视处理] 保留保护条件。"
        brief = dict(advice=loop.guidance, objective=loop.current_objective, workspace="/hp")
        def ask(role, index, view):
            self.assertNotIn("objective", view)
            self.assertNotIn("guidance", view)
            data = live.exchange(view)
            self.assertEqual(set(data), {"result"})
            return data["result"]
        loop.team.ask = ask
        with patch.object(direct, "develop", return_value=report) as develop:
            result = loop.ask("optimizer", task="submit_pass", brief=brief)
        self.assertEqual(result["report"], report)
        self.assertEqual(develop.call_args.args[3].count(loop.guidance), 1)
        self.assertFalse({"observation", "mechanism", "falsifier", "review_response"} & result.keys())

    def test_review_context_is_optional_and_not_a_device_gate(self):
        live = direct.Direct.__new__(direct.Direct)
        live.workspace, live.loop, live.layers = self.root, SimpleNamespace(revision="a"*40), []
        self.assertIn("gm.recompile()", live.review_context("schedule", "")["codepass._run"])
        self.assertEqual(live.review_context("runtime", ""), {})
        self.assertEqual(live.review_context("hp_patch", "hp_edits = ("), {})

    def test_joined_source_and_schedule_require_explicit_opt_in(self):
        overlay = "hp_edits = (('hyper_parallel/components/ops/x.py', 'a', 'b'),)\n"
        graph = "# launches: a b\ndef rewrite(gm):\n    for n in gm.graph.nodes: n.target = 'f'\n"
        file = self.root / "pass.py"
        with patch.object(direct.worktree, "snapshot", return_value=overlay) as snapshot:
            file.write_bytes((graph + "'''\n# include-hp\n'''\n").encode())
            self.assertFalse(direct.hp_patch.joint(direct.freeze(self.root, "rev", [], "FX")["source"].encode()))
            snapshot.assert_not_called()
            file.write_bytes(("# include-hp\r\n" + graph).encode())
            author = direct.freeze(self.root, "rev", [], "joint")
            snapshot.assert_called_once_with(self.root / "hyper-parallel", "rev", [], validate=True)
            self.assertEqual(author["kind"], "schedule")
            self.assertEqual(author["scope"]["member_names"], ["a", "b"])
            self.assertTrue(direct.hp_patch.joint(author["source"].encode()))
            snapshot.return_value = ""
            with self.assertRaises(ValueError):
                direct.freeze(self.root, "rev", [], "missing HP edits")
            file.write_bytes(author["source"].encode())
            with self.assertRaises(ValueError):
                direct.freeze(self.root, "rev", [], "prebundled")

    def test_code_context_goes_to_reviewer_only(self):
        live = direct.Direct.__new__(direct.Direct)
        loop = Controller.__new__(Controller)
        loop.team, loop.log, loop.tools = SimpleNamespace(live=live), {}, Mock()
        loop.ask = Mock(return_value={"comments": "ok"})
        author = dict(kind="schedule", source="def rewrite(gm): return gm", observation="private")
        loop.code_review(author, "layer", "chain")
        call = loop.ask.call_args
        self.assertEqual(call.args, ("reviewer",))
        self.assertEqual(call.kwargs["source"], author["source"])
        self.assertNotIn("observation", call.kwargs)
        self.assertIn("gm.recompile()", call.kwargs["code_context"]["codepass._run"])
        self.assertEqual(live.review, dict(layer_sha256="layer", chain_sha256="chain", comments="ok"))
        loop.tools.index_rounds.assert_called_once_with(live.review)

    def test_shell_and_thread_isolation(self):
        session = self.root / "api-a/sessions/optimizer"
        session.mkdir(parents=True)
        tid = str(uuid4())
        (session / "events.jsonl").write_text(json.dumps(dict(type="thread.started", thread_id=str(uuid4()))))
        commands = []
        def cli(cmd, **kw):
            commands.append(cmd)
            self.assertEqual(kw["cwd"], session)
            Path(cmd[cmd.index("--output-last-message")+1]).write_text("ok")
            for obj in (dict(type="thread.started", thread_id=tid), dict(type="turn.completed")):
                kw["stdout"].write((json.dumps(obj)+"\n").encode())
            return SimpleNamespace(returncode=0)
        from graph_rsi.agents.role_terminal import Terminal
        backend = SimpleNamespace(executable="codex", model="gpt-6.2-sol", terminal=Terminal(lambda _: {}))
        usage = dict(input_tokens=0, output_tokens=0, responses=0)
        with patch.object(direct.subprocess, "run", cli):
            for _ in range(2):
                self.assertEqual(direct.develop(backend, self.root, session, "prompt", usage), "ok")
        self.assertNotIn("resume", commands[0])
        self.assertEqual(commands[1][-3:], ["resume", tid, "-"])
        for cmd in commands:
            self.assertIn("read-only", cmd)
            self.assertIn("shell_tool", cmd)
            self.assertIn("unified_exec", cmd)
            self.assertTrue(any("mcp_servers.rsi_lab.url" in flag for flag in cmd))
        self.assertEqual(usage["responses"], 2)
        self.assertNotIn("swa_probe", instructions("optimizer"))

    def test_submission_without_a_plan_or_anchor(self):
        raw = "hp_edits = (('hyper_parallel/components/ops/x.py', 'a', 'b'),)\n"
        with patch.object(direct.worktree, "snapshot", return_value=raw) as freeze:
            author = direct.freeze(self.root, "rev", [], "多层共用中间结果，减少重复计算。\n\nCPU 已验证。")
        self.assertEqual(author["source"], raw)
        self.assertEqual(author["scope"]["anchor"], "__whole_model__")
        self.assertEqual(author["report"], "多层共用中间结果，减少重复计算。\n\nCPU 已验证。")
        self.assertFalse({"mechanism", "observation", "falsifier"} & author.keys())
        freeze.assert_called_once_with(self.root / "hyper-parallel", "rev", [], validate=True)

    def test_multi_file_label_uses_changed_lines_not_first_module_or_context(self):
        context = "unchanged\n" * 10
        raw = "hp_edits = " + repr((
            ("hyper_parallel/components/ops/guard.py", context, context + "guard\n"),
            ("hyper_parallel/components/ops/attention.py", "old\n", "fused\nnew\n")))
        with patch.object(direct.worktree, "snapshot", return_value=raw):
            author = direct.freeze(self.root, "rev", [], "联合修改")
        self.assertEqual(author["direction"], "hp_attention")
        self.assertEqual(author["source"], raw)

    def test_profile_locations_follow_the_accepted_parent_and_last_attempt(self):
        live = object.__new__(direct.Direct)
        live.job = self.root
        live.loop = SimpleNamespace(operator_cache={})
        s = dict(analysis_parent="", history=[])
        self.assertEqual(live.profile_paths(s), {})
        (self.root / "profile").mkdir()
        self.assertEqual(live.profile_paths(s)["parent_profile"], str(self.root / "profile"))
        a = self.root / "profiles" / "a" / "profile-pass"
        b = self.root / "candidate-profiles" / "b" / "profile-pass"
        for path in (a, b):
            path.mkdir(parents=True)
        s.update(analysis_parent="a", history=[dict(id="t34", stage="preflight", sha256="b",
                                                  candidate_profile=dict(available=True)), dict(stage="verify")])
        self.assertEqual(live.profile_paths(s), dict(parent_profile=str(a),
                                                   last_candidate_profile=dict(id="t34", path=str(b))))
        live.loop.operator_cache["t34"] = dict(available=True, diagnostic_only=True, rows=[])
        self.assertEqual(live.profile_paths(s)["last_candidate_profile"]["contrast"],
                         live.loop.operator_cache["t34"])
        live.loop.rank_context = {"t34": dict(candidate="other")}
        self.assertNotIn("rank_context", live.profile_paths(s)["last_candidate_profile"])
        live.loop.rank_context["t34"] = dict(candidate="b", diagnostic_only=True)
        self.assertEqual(live.profile_paths(s)["last_candidate_profile"]["rank_context"],
                         live.loop.rank_context["t34"])
        s["history"].append(dict(stage="preflight", id="t35"))
        self.assertNotIn("last_candidate_profile", live.profile_paths(s))

    def test_direct_misses_include_local_cost_and_distinct_unprofiled_gains(self):
        trial = dict(id="t41", stage="preflight", parent="best", sha256="new", gain=.0043,
                     direction="topk", contemporary_parent=dict(available=True, gain=.004, drift=.002,
                                                                uncertain=False))
        verify = dict(id="t42", stage="verify", sha256="new", gate=.0072,
                      windows=[dict(gain=.0012), dict(gain=.0095)])
        status = dict(analysis_parent="best", history=[trial, verify, dict(trial, id="other", parent="old")])
        misses = [dict(trial_id="t41", verification_id="t42", parent="best"),
                  dict(trial_id="other", parent="old"), dict(trial_id="outside", parent="best")]
        info = dict(available=True, candidate="new", mean_delta_ms=dict(compute=-8.9, exposed=80, wait=75))
        with patch.object(direct.critical_path, "brief", return_value=info) as brief:
            row, = direct.same_parent_results(self.root, status, misses)
            brief.assert_called_once_with(self.root, "t41")
        self.assertEqual(row["abba_gains"], [.0012, .0095])
        self.assertEqual(row["prof_candidate_minus_parent_ms"]["compute"], -8.9)
        self.assertEqual((row["historical_gain"], row["contemporary_gain"], row["gate"]), (.0043, .004, .0072))
        with patch.object(direct.critical_path, "brief", side_effect=ValueError("unavailable")):
            row, = direct.same_parent_results(self.root, status, misses)
            self.assertNotIn("prof_candidate_minus_parent_ms", row)
            self.assertEqual(row["trial_id"], "t41")

    def test_graph_pass_does_not_need_to_pick_one_node(self):
        source = "def rewrite(gm):\n    gm.graph.eliminate_dead_code()\n"
        (self.root / "pass.py").write_bytes(source.encode())
        author = direct.freeze(self.root, "rev", [], "消除整图冗余")
        self.assertEqual(author["scope"]["anchor"], "__whole_model__")
        self.assertEqual(author["kind"], "rewrite")

    def test_archive_does_not_invoke_any_role(self):
        calls = []
        live = object.__new__(direct.Direct)
        live.loop = SimpleNamespace(call=lambda name, data: calls.append(name))
        live.archive(dict(next_action="diagnose", analysis_parent="", context_id="ctx", min_gain=.003))
        self.assertEqual(calls, ["diagnose"])

    def test_schedule_retains_declared_group(self):
        src = "# launches: ag_23 ag_25\ndef rewrite(gm):\n    return gm\n"
        (self.root / "pass.py").write_bytes(src.encode())
        author = direct.freeze(self.root, "rev", [], "提前两个通信")
        self.assertEqual(author["scope"]["member_names"], ["ag_23","ag_25"])
        self.assertEqual(author["kind"], "schedule")
        self.assertEqual(author["source"], src)
