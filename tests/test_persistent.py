"""One scripted MCP client across two full NPU trials. No CLI, API model, SSH or training."""
import http.client
import json
from types import SimpleNamespace
from threading import Thread
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

from graph_rsi.agents import lead_transport, persistent, team
from graph_rsi.experiment.records import load
from graph_rsi.experiment.source import sha
from graph_rsi.tools import hp_reader

if __package__:
    from . import test_candidate_review as candidate, test_multi_device as device
    from . import test_autonomous_provenance as upstream, test_lead_scope as scope_tests
else:
    import test_candidate_review as candidate, test_multi_device as device
    import test_autonomous_provenance as upstream, test_lead_scope as scope_tests


class SessionTest(TestCase):
    setUp = candidate.CandidateRoleLoopTest.setUp
    launch = candidate.CandidateRoleLoopTest.launch
    captures = 0
    no_sample = False
    autonomous = False
    pause_before_trial = False
    wrong_scope = False

    def rpc(self, device_id, action, **args):
        if action == "window_index":
            index = scope_tests.graph()
            for site in index["sites"]:
                site.update(private_prepare=False, extra_window_ops=[])
            return dict(available=True, **index)
        if action == "replay":
            return dict(available=True, valid=True, affected_launches=[7, 1])
        if action == "hp_source":
            return dict(results=[upstream.page(upstream.DECLARATION, upstream.METHOD, upstream.BODY, offset=0)])
        result = candidate.CandidateRoleLoopTest.rpc(self, device_id, action, **args)
        if action == "analyze":
            result["report"]["fx_dependency"]["nodes"] = 9
        return result

    def reply(self, body):
        self.assertTrue(body["tool_choice"]["name"].endswith("reviewer"))
        return device.MultiDeviceTest.reply(self, body)

    def rpc_tool(self, name, ok=True, **args):
        conn = http.client.HTTPConnection(self.host, timeout=10)
        try:
            req = dict(id=1, jsonrpc="2.0", method="tools/call", params=dict(name=name, arguments=args))
            conn.request("POST", "/mcp", json.dumps(req), {"Authorization": "Bearer " + self.token})
            reply = json.loads(conn.getresponse().read())["result"]
            text = reply["content"][0]["text"]
            self.assertEqual(reply["isError"], not ok, text[:180])
            return json.loads(text) if ok else text
        finally:
            conn.close()

    def conversation(self):
        sources = iter((device.THIRD, device.FIRST, device.SECOND))
        denied = http.client.HTTPConnection(self.host, timeout=5)
        denied.request("POST", "/mcp")
        self.assertEqual(denied.getresponse().status, 403)
        denied.close()
        old = None
        while True:
            obs = self.rpc_tool("observe")
            if obs["state"] != "research":
                self.assertEqual(obs["state"], "paused" if self.pause_before_trial or self.wrong_scope else "closed")
                return
            view, kind, ticket = obs["evidence"], obs["record"], obs["ticket"]
            self.receipts.append(kind)
            self.rpc_tool("trial", ok=False)
            if old:
                self.rpc_tool("record", ok=False, ticket=old, record=kind, answer="{}")
            old = ticket
            if kind == "parent":
                self.assertNotIn("reports", view)
                self.assertNotIn("graph", view)
                self.rpc_tool("prof_view", view="communication")
                self.assertIn("node", self.rpc_tool("inspect_target", query="mm_1"))
                catalog = json.loads(self.rpc_tool("strategies", group="", offset=0)["fragment"])
                self.assertNotIn("priority", catalog)
                self.assertNotIn("untried_priority", catalog)
                chosen = json.loads(self.rpc_tool("strategies", group="family_1", offset=0)["fragment"])
                self.assertEqual(chosen["positions"], [1, 4, 7])
                self.rpc_tool("parent_source", offset=0)
                answer = device.fixture.NOTES
            elif kind == "pass":
                if self.pause_before_trial:
                    self.assertEqual(self.receipts, ["parent", "pass"])
                    self.rpc_tool("pause", ticket=ticket, reason="缺少验证假设的证据")
                    continue
                if len(self.receipts) == 3:
                    self.assertEqual(obs["review"]["verdict"], "reject")
                if self.wrong_scope and len(self.receipts) == 3:
                    self.assertEqual(obs["review"]["reason"]["reason"], "strategy_coverage_mismatch")
                    self.rpc_tool("pause", ticket=ticket, reason="检查命中不符")
                    continue
                self.assertEqual(view["task"], "submit_pass")
                self.assertNotIn("query", obs["contract"]["fields"])
                self.assertNotIn("plan", view)
                self.assertNotIn("parallel_strategies", view)
                args = dict(device.fixture.DRAFT, source=next(sources), kind="schedule",
                            anchor="reduce_scatter_tensor_0",
                            member_names=["reduce_scatter_tensor_0", "reduce_scatter_tensor_2"])
                if self.wrong_scope:
                    self.assertEqual(obs["contract"]["fields"]["direction"]["pattern"], "^[a-z][a-z0-9_]{1,47}$")
                    error = self.rpc_tool("review_pass", ok=False, ticket=ticket, **dict(args, direction="前移聚集"))
                    self.assertIn("reuse this ticket", error)
                    self.assertEqual(self.rpc_tool("observe")["ticket"], ticket)
                    self.rpc_tool("review_pass", ok=False, ticket=ticket, **dict(args, member_names=[]))
                    args["member_names"][1] = "reduce_scatter_tensor_1"
                if self.autonomous:
                    args.pop("member_names")
                    args.update(upstream.AUTHOR, purpose="improve", anchor="mm_1")
                    self.rpc_tool("review_pass", ok=False, ticket=ticket, **args)
                    batch = [dict(operation="read", path=upstream.FILE, query="", offset=0, limit=50)]
                    self.rpc_tool("hp_source", requests=json.dumps(batch))
                if view.get("refinement"):
                    self.assertEqual(view["revision_source"], device.FIRST)
                    self.rpc_tool("trial_evidence", ok=False, trial_id="../not-a-trial", offset=0)
                    self.rpc_tool("trial_evidence", trial_id=view["refinement"]["trial_id"], offset=0)
                    self.assertTrue(self.rpc_tool("experience", query="negative", offset=0)["items"])
                    args.update(strategy="refine")
                self.rpc_tool("review_pass", ticket=ticket, **args)
                continue
            elif kind == "candidate":
                self.assertEqual(obs["review"]["verdict"], "approve")
                action = "promote" if view["evidence"]["decision"] == "keep" else "refine"
                answer = dict(candidate.RESULT, recommendation=action)
            else:
                self.assertEqual(kind, "lesson")
                self.results.pop("preflight", None)
                answer = dict(trigger="等待", mechanism="改变发起位置", limits="本次测试",
                              claim="结论为" + view["receipt"]["decision"])
            self.rpc_tool("record", ticket=ticket, record=kind, answer=json.dumps(answer))

    def launch_client(self, lab, url, token):
        self.token, self.host = token, urlsplit(url).netloc
        self.raised = None

        def client():
            try:
                self.conversation()
            except BaseException as exc:
                self.raised = exc

        self.thread = Thread(target=client, daemon=True)
        self.thread.start()
        return SimpleNamespace(poll=lambda: 1 if self.raised else None)

    def test_one_live_lead_reviewer_veto_revision_and_verified_winner(self):
        self.receipts, self.reviews = [], ["reject", "approve", "approve"]
        self.results["preflight"] = "discard"
        lead = SimpleNamespace(model="fixture", decide=lambda *a: self.fail("One-shot Lead called"))
        reviewer = SimpleNamespace(model="review", request=self.reply)
        with (patch.object(team, "Codex", side_effect=lambda role, _: lead if role == "lead" else reviewer),
              patch.object(lead_transport, "start", side_effect=self.launch_client) as start,
              patch.object(lead_transport, "stop", side_effect=lambda lab: self.thread.join(5))):
            try:
                self.assertEqual(self.launch("live", "--backend", "codex", "--profile-candidates",
                                             "--profile-memory", "--max-rounds", "2"), 0)
            finally:
                if self.raised:
                    raise self.raised
            start.assert_called_once()
        self.assertEqual(self.receipts[:8], ["parent", "pass", "pass", "candidate", "lesson",
                                             "pass", "candidate", "lesson"])
        summary = load(self.root / "live/summary.json")
        self.assertEqual((summary["promotions"], summary["measured"]), (1, 2))
        self.assertEqual(summary["best_sha256"], sha(device.SECOND.encode()))
        self.assertEqual([task for task, _ in self.views], ["review"] * 3)
        for _, view in self.views:
            self.assertNotIn("plan", view)
            self.assertEqual(view["joint_strategy"]["positions"], [1, 7])
        run = next((self.root / "live").glob("api-*/summary.json"))
        self.assertEqual([r["positions"] for r in load(run)["strategy_runs"]], [[1, 7], [1, 7]])
        turns = [load(path) for path in (run.parent / "sessions/lead").glob("[0-9]*.json")]
        self.assertEqual(len({r["session_id"] for r in turns}), 1)
        self.assertEqual(sum(r["view"]["task"] == "submit_pass" for r in turns), 3)
        self.assertFalse(any(r["view"]["task"] in ("plan", "propose") for r in turns))
        state = load(run.parent.parent / "campaign.json")
        self.assertFalse(any("kernel_hardware" in fields for fields in state["views"].values()))

    def test_wrong_members_after_approval_never_wait_or_spend_a_trial(self):
        self.receipts, self.wrong_scope, self.reviews = [], True, ["approve"]
        lead = SimpleNamespace(model="fixture", decide=lambda *a: self.fail("Unexpected one-shot Lead"))
        reviewer = SimpleNamespace(model="review", request=self.reply)
        with (patch.object(team, "Codex", side_effect=lambda role, _: lead if role == "lead" else reviewer),
              patch.object(lead_transport, "start", side_effect=self.launch_client) as start,
              patch.object(lead_transport, "stop", side_effect=lambda lab: self.thread.join(5)),
              patch("graph_rsi.controller.Controller.wait_for_slot", side_effect=AssertionError) as wait):
            try:
                self.assertEqual(self.launch("coverage", "--backend", "codex", "--profile-candidates",
                                             "--profile-memory", "--measured-trials", "1"), 2)
            finally:
                if self.raised:
                    raise self.raised
        start.assert_called_once()
        wait.assert_not_called()
        self.assertEqual(len(self.views), 1)
        self.assertFalse(any(t["stage"] == "preflight" for t in self.starts.values()))
        report = load(next((self.root / "coverage").glob("api-*/summary.json")))
        self.assertEqual((report["stop_reason"], report["measured"]), ("lead_paused", 0))

    def test_cli_resumes_only_own_thread_and_does_not_forward_credentials(self):
        root = self.root
        old = root / "api-old/sessions/lead"
        new = root / "api-new/sessions/lead"
        old.mkdir(parents=True)
        new.mkdir(parents=True)
        thread_id = str(uuid4())
        (old / "events.jsonl").write_text(json.dumps(dict(type="thread.started", thread_id=thread_id)))
        session = dict(backend=SimpleNamespace(executable="codex", model="fixture"), instructions="test", log={})
        lab = SimpleNamespace(out=root, folder=new, team=SimpleNamespace(sessions={"lead": session}))
        with patch("subprocess.Popen") as launch, patch.dict("os.environ", OPENAI_API_KEY="hidden"):
            lead_transport.start(lab, "http://127.0.0.1:1234/mcp", "secret")
        cmd = launch.call_args.args[0]
        self.assertEqual(cmd[-3:], ["resume", thread_id, "-"])
        self.assertNotIn("--ephemeral", cmd)
        self.assertNotIn("secret", " ".join(cmd))
        self.assertNotIn("OPENAI_API_KEY", launch.call_args.kwargs["env"])

    def test_local_source_is_optional_and_bound_to_training_revision(self):
        def rpc(action, *, requests):
            self.assertEqual(action, "hp_source")
            return dict(results=hp_reader.batch(self.root, upstream.REVISION, requests))

        identity = dict(hp=upstream.REVISION)
        tools = SimpleNamespace(device=dict(executor="local", identity=identity), _rpc=rpc)
        loop = SimpleNamespace(team=SimpleNamespace(directory=self.root, deadline=float("inf")), out=self.root,
                               tools=tools, spec=dict(device=tools.device), autonomous=False,
                               call=lambda name, args: self.assertEqual(name, "inspect"))
        lab = persistent.Research(loop)
        view = dict(mode="npu", task="submit_pass", kinds=["schedule", "rewrite"])
        draft = dict(device.fixture.DRAFT, kind="schedule", anchor="reduce_scatter_tensor_0", ticket="pass")
        lab.ticket, lab.pending = draft["ticket"], view
        info = lab.call("observe", {})["hp_source"]
        self.assertEqual(info, dict(revision=upstream.REVISION, read_only=True, citation_required=False))
        self.assertTrue(lab.call("review_pass", draft)["received"])
        lab.answer, lab.pending = None, view

        def query(*items):
            return lab.call("hp_source", dict(requests=json.dumps(items)))["pages"]

        read = dict(operation="read", path=upstream.FILE, query="", offset=0, limit=1)
        search = dict(read, operation="search", path="hyper_parallel", query="FixturePass")
        fx = dict(operation="fx", query=draft["anchor"], offset=0, limit=1)
        with (patch.object(hp_reader, "_inventory", return_value={upstream.FILE: ("oid", 1)}),
              patch.object(hp_reader, "_sources", return_value=[(upstream.FILE, b"class FixturePass:\n")]),
              patch.object(lab, "_index", return_value=scope_tests.graph())):
            found, node, page = query(search, fx, read)
            self.assertEqual(found["items"][0]["path"], upstream.FILE)
            self.assertEqual(node["items"][0]["name"], draft["anchor"])
            self.assertEqual(page["revision"], upstream.REVISION)
            self.assertEqual(page["items"], [dict(line=1, text="class FixturePass:")])
            self.assertFalse(query(dict(read, path="hyper_parallel/../outside.py"))[0]["available"])
            with self.assertRaises(ValueError):
                query(dict(read, operation="write"))
            with patch.dict(identity, hp="2" * 40), self.assertRaisesRegex(ValueError, "Unbound"):
                query(read)
        self.assertTrue(lab.call("review_pass", draft)["received"])

    def test_nonlocal_source_still_requires_autonomous_mode(self):
        self.assertNotIn("hp_source", {t["name"] for t in persistent.catalog(False, False)})
        self.assertIn("hp_source", {t["name"] for t in persistent.catalog(False, True)})

    def test_autonomous_submission_requires_source_and_binds_review(self):
        self.receipts, self.autonomous = [], True
        candidate.npu_transport.deploy.return_value["hp"] = upstream.REVISION
        lead = SimpleNamespace(model="fixture", decide=lambda *a: self.fail("One-shot Lead called"))
        reviewer = SimpleNamespace(model="review", request=self.reply)
        with (patch.object(team, "Codex", side_effect=lambda role, _: lead if role == "lead" else reviewer),
              patch.object(lead_transport, "start", side_effect=self.launch_client) as start,
              patch.object(lead_transport, "stop", side_effect=lambda lab: self.thread.join(5))):
            try:
                self.assertEqual(self.launch("source", "--backend", "codex", "--autonomous-pass",
                                             "--profile-memory"), 0)
            finally:
                if self.raised:
                    raise self.raised
            start.assert_called_once()
        receipt, = (self.root / "source").glob("authorship-*.json")
        doc = load(receipt)
        self.assertEqual(doc["origin"]["mode"], "hyperparallel")
        self.assertEqual(doc["role"], "lead")
        records = [load(receipt.parent / row["path"]) for row in doc["files"]]
        self.assertNotEqual(records[0]["session_id"], records[1]["session_id"])
        self.assertEqual(records[0]["view"]["research_history"], records[1]["view"]["research_history"])

    def test_pause_before_measured_goal_does_not_close_or_claim_success(self):
        self.receipts, self.pause_before_trial = [], True
        lead = SimpleNamespace(model="fixture", decide=lambda *a: self.fail("One-shot Lead called"))
        with (patch.object(team, "Codex", return_value=lead),
              patch.object(lead_transport, "start", side_effect=self.launch_client),
              patch.object(lead_transport, "stop", side_effect=lambda lab: self.thread.join(5))):
            try:
                self.assertEqual(self.launch("pause", "--backend", "codex", "--profile-memory",
                                             "--profile-candidates", "--measured-trials", "1"), 2)
            finally:
                if self.raised:
                    raise self.raised
        folder = self.root / "pause"
        report = load(next(folder.glob("api-*/summary.json")))
        self.assertEqual((report["stop_reason"], report["measured"]), ("lead_paused", 0))
        self.assertFalse(load(folder / "campaign.json")["closed"])

    def test_disconnect_never_spends_a_ticket_or_starts_a_second_lead(self):
        lead = SimpleNamespace(model="fixture", decide=lambda *a: self.fail("One-shot Lead called"))
        with (patch.object(team, "Codex", return_value=lead),
              patch.object(lead_transport, "start", return_value=SimpleNamespace(poll=lambda: 1)) as start,
              patch.object(lead_transport, "stop"), self.assertRaisesRegex(RuntimeError, "resume")):
            self.launch("dropped", "--backend", "codex", "--profile-candidates", "--profile-memory")
        start.assert_called_once()
        state = load(self.root / "dropped/campaign.json")
        self.assertIsNone(state["pending"])
        self.assertFalse(state["closed"])
        self.assertFalse(any(t["stage"] == "preflight" for t in self.starts.values()))
