"""Offline contracts for the NPU research broker and source provenance.

The broker receives only synthetic source pages and an opaque proposal token.
No model, training, or device connection is required.
"""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from graph_rsi.experiment.source import sha
from graph_rsi.experiment.records import load, save
from graph_rsi.tools import research
from graph_rsi.agents.server import RoleServer, VERSION


REV = "1" * 40
FILE = "hyper_parallel/module/example.py"
PARENT = "2" * 64
CHAIN = "3" * 64
LAYER = "opaque model result"
ANCHOR = "node_1"
READ = dict(operation="read", path=FILE, offset=9, limit=3, query="")
SEARCH = dict(operation="search", path="hyper_parallel", offset=0, limit=20, query="symbol")
FX = dict(operation="fx", offset=0, limit=3, query=ANCHOR)
INDEX = dict(rows=[dict(name=f"node_{n}", position=n, target="operator", op="call_function")
                   for n in range(5)])


def page(request, **updates):
    items = [dict(path=FILE, line=10, text="   "), dict(path=FILE, line=11, text="symbol"),
             dict(path=FILE, line=12, text="[redacted]")]
    if request["operation"] == "tree":
        items = [dict(path=FILE)] if request["offset"] == 0 else []
    result = dict(available=True, revision=REV, sha256="4" * 64, operation=request["operation"],
                  offset=request["offset"], path=request["path"], items=items, next_offset=None)
    result.update(updates)
    return result


def remote(operation, *, requests):
    assert operation == "hp_source"
    return dict(results=[page(q) for q in requests])


def server(role, **view):
    service = RoleServer(role)
    service.dispatch("initialize", dict(protocolVersion=VERSION,
                                         _meta={"graph-rsi/view": dict(mode="npu", autonomous=True, **view)}))
    return service


class QueryContract(unittest.TestCase):
    def test_device_rejects_legacy_agents_and_separates_review_from_authoring(self):
        for role in ("profiler", "planner", "graph", "memory", "comm", "reflection", "accuracy"):
            with self.subTest(role=role), self.assertRaises(ValueError):
                server(role, task="research")
        for role, other in (("lead", "reviewer"), ("reviewer", "lead")):
            svc = server(role, task="propose", kinds=["schedule"]) if role == "lead" else server(role)
            read, submit = svc.dispatch("tools/list", {})["tools"]
            svc.call(dict(name=read["name"], arguments={}))
            fields = submit["inputSchema"]["properties"]
            self.assertEqual("verdict" in fields, role == "reviewer")
            self.assertEqual("source" in fields, role == "lead")
            with self.assertRaises(ValueError):
                svc.call(dict(name="submit_" + other, arguments=dict(verdict="approve", reason="ok")))

    def test_queries_validate_bounds_and_separate_fx_from_source(self):
        valid = [dict(SEARCH, operation="tree", query=""), SEARCH, READ, FX]
        self.assertEqual(research.query_batch(json.dumps(valid)), valid)
        for bad in (None, "", "\n[]", "not json", "{}", "[]", json.dumps([READ] * 7),
                    json.dumps([dict(READ, path="x" * 4100)])):
            with self.subTest(value=str(bad)[:20]), self.assertRaises(ValueError):
                research.query_batch(bad)
        for q in (None, {}, dict(FX, path=FILE), dict(FX, limit=31), dict(READ, limit=True),
                  dict(READ, limit=121), dict(READ, limit=0), dict(READ, offset=-1),
                  dict(READ, offset=1.5), dict(READ, offset=10_000_001), dict(READ, query="\n"),
                  dict(SEARCH, query="x" * 101), dict(READ, path=1), dict(READ, operation="write"),
                  dict(READ, source=LAYER), {k: v for k, v in READ.items() if k != "path"}):
            with self.subTest(query=q), self.assertRaises(ValueError):
                research.query_batch(json.dumps([q]))

    def test_research_server_has_one_read_then_one_query_only(self):
        svc = server("lead", task="research", research_catalog=[FILE])
        read, submit = svc.dispatch("tools/list", {})["tools"]
        self.assertEqual([read["name"], submit["name"]], ["read_lead", "submit_lead"])
        self.assertEqual(set(submit["inputSchema"]["properties"]), {"requests", "action"})
        payload = dict(name=submit["name"], arguments=dict(action="query", requests=json.dumps([READ])))
        self.assertTrue(svc.dispatch("tools/call", payload)["isError"])
        result = svc.dispatch("tools/call", dict(name=read["name"], arguments={}))
        self.assertEqual(json.loads(result["content"][0]["text"])["research_catalog"], [FILE])
        for changes in (dict(action="propose"), dict(source=LAYER), dict(requests="[]"),
                        dict(requests=json.dumps([dict(FX, path=FILE)]))):
            args = dict(payload["arguments"], **changes)
            self.assertTrue(svc.dispatch("tools/call", dict(payload, arguments=args))["isError"])
        self.assertFalse(svc.dispatch("tools/call", payload)["isError"])
        self.assertTrue(svc.dispatch("tools/call", payload)["isError"])

    def test_exact_fx_context_and_literal_fallback_are_local(self):
        tools = SimpleNamespace(_rpc=Mock(side_effect=AssertionError("Unexpected SSH")))
        queries = [FX, dict(FX, query="operator", offset=3), dict(FX, query="absent")]
        context, hits, missing = research.execute(tools, INDEX, queries)
        self.assertEqual([r["position"] for r in context["items"]], [0, 1, 2])
        self.assertEqual([r["position"] for r in hits["items"]], [3, 4])
        self.assertFalse(missing["available"])
        tools._rpc.assert_not_called()

    def test_broker_keeps_page_order_and_rejects_wrong_revision_path_and_offset(self):
        tools = SimpleNamespace(device=dict(identity=dict(hp=REV)), _rpc=Mock(side_effect=remote))
        pages = research.execute(tools, INDEX, [SEARCH, FX, READ])
        self.assertEqual([r["operation"] for r in pages], ["search", "fx", "read"])
        self.assertEqual(pages[2]["items"][1], dict(line=11, text="symbol"))
        tools._rpc.assert_called_once_with("hp_source", requests=[SEARCH, READ])
        for mismatched in (dict(revision="5" * 40), dict(path="hyper_parallel/other.py"),
                           dict(offset=8), dict(operation="tree")):
            tools._rpc = Mock(return_value=dict(results=[page(READ, **mismatched)]))
            with self.subTest(mismatched=mismatched), self.assertRaises(ValueError):
                research.execute(tools, INDEX, [READ])

    def test_controller_passes_previous_evidence_to_real_role_server_before_read(self):
        evidence = dict(parent=PARENT, plan=dict(query=ANCHOR, developer="lead"), private_detail="excluded")
        tools = SimpleNamespace(device=dict(identity=dict(hp=REV)), _rpc=Mock(side_effect=remote))
        seen = []

        def ask(role, **view):
            self.assertEqual((role, view["task"]), ("lead", "research"))
            svc = server(role, **view)
            read = svc.call(dict(name="read_" + role, arguments={}))
            self.assertNotIn("private_detail", read)
            seen.append(len(read["research_history"]))
            if read["can_finish"]:
                self.assertEqual(read["research_catalog"], [])
                return svc.call(dict(name="submit_" + role, arguments=dict(action="ready", requests="[]")))
            self.assertEqual(read["research_catalog"], [FILE])
            if len(seen) == 2:
                self.assertEqual(read["research_history"][0]["pages"][0]["operation"], "search")
            req = [SEARCH, FX] if len(seen) == 1 else [READ]
            return svc.call(dict(name="submit_" + role, arguments=dict(action="query", requests=json.dumps(req))))

        loop = SimpleNamespace(tools=tools, revision=REV, directory=[], ask=ask)
        history = research.investigate(loop, "lead", evidence, INDEX)
        self.assertEqual(seen, [0, 1, 2])
        self.assertEqual(len(history), 2)
        self.assertEqual([p["path"] for p in research.reads(history)], [FILE])
        self.assertEqual(tools._rpc.call_count, 3)

    def test_misses_have_a_hard_limit_and_never_fall_back_to_unbound_sources(self):
        tools = SimpleNamespace(device=dict(identity=dict(hp=REV)), _rpc=Mock(side_effect=remote))
        ask = Mock(return_value=dict(action="query", requests=json.dumps([SEARCH])))
        loop = SimpleNamespace(tools=tools, revision=REV, directory=[FILE], ask=ask)
        with self.assertRaises(ValueError):
            research.investigate(loop, "lead", {}, INDEX)
        self.assertEqual(ask.call_count, research.MAX_ROUNDS)
        loop.directory = []
        tools._rpc = Mock(return_value=dict(results=[page(READ, revision="0" * 40)]))
        ask.reset_mock()
        with self.assertRaises(ValueError):
            research.investigate(loop, "lead", {}, INDEX)
        ask.assert_not_called()

    def test_only_matching_nonempty_one_based_read_lines_are_citable(self):
        history = [dict(pages=[page(SEARCH), page(READ)])]
        for text in ("example.py:9", "example.py:10", "example.py:12", "example.py:13",
                     "other_example.py:11", "example.py:110", "other.py:11"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                research.citations(history, text, REV)
        valid = "已核对 hyper_parallel/module/example.py:11"
        self.assertEqual(research.citations(history, valid, REV),
                         [dict(path=FILE, line=11, sha256="4" * 64)])
        for pages in ([page(SEARCH)], [page(READ, sha256="bad")], [page(READ, revision="0" * 40)],
                      [page(READ, available=False)]):
            with self.assertRaises(ValueError):
                research.citations([dict(pages=pages)], valid, REV)


class AuthorshipContract(unittest.TestCase):
    """Previous graph receipts remain verifiable, new proposals require a separate reviewer."""

    def setUp(self):
        out = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        root = out / ("api-" + "a" * 32) / "sessions"
        self.loop = SimpleNamespace(out=out, team=SimpleNamespace(directory=root), revision=REV)
        self.tools = SimpleNamespace(out=out, device=dict(identity=dict(hp=REV)))
        self.author = dict(action="propose", source=LAYER, kind="schedule", observation="见 example.py:11")
        self.evidence = dict(plan=dict(query=ANCHOR, developer="graph"), parent=PARENT,
                             research_history=[dict(requests=[READ], pages=[page(READ)])])
        self.developer = root / "graph/0003.json"
        self.reviewer = root / "reviewer/0004.json"
        for path in (self.developer, self.reviewer):
            path.parent.mkdir(parents=True)
        save(self.developer, dict(view=self.evidence, result=self.author))
        save(self.reviewer, dict(view=dict(parent=PARENT, proposal=self.author, chain_sha256=CHAIN,
                                            layer_sha256=sha(LAYER.encode())), result=dict(verdict="approve")))
        self.record = out / ("authorship-" + CHAIN + ".json")

    def issue(self):
        return research.receipt(self.loop, "graph", 3, sha(LAYER.encode()), CHAIN,
                                self.evidence, self.author, 4)

    def verify(self, digest, **changes):
        fields = dict(parent=PARENT, chain=CHAIN, source=LAYER, anchor=ANCHOR, digest=digest)
        return research.verify(self.tools, **dict(fields, **changes))

    def test_receipt_binds_role_records_parent_source_revision_and_target(self):
        digest = self.issue()
        self.assertEqual(self.verify(digest)["citations"], [dict(path=FILE, line=11, sha256="4" * 64)])
        for changes in (dict(parent="a" * 64), dict(source=LAYER + " "), dict(chain="../invalid"),
                        dict(anchor="other_node")):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self.verify(digest, **changes)
        self.tools.device["identity"]["hp"] = "9" * 40
        with self.assertRaises(ValueError):
            self.verify(digest)

    def test_lead_and_reviewer_must_be_independent_and_bound_to_the_same_run(self):
        lead = self.loop.team.directory / "lead/0003.json"
        lead.parent.mkdir()
        view = dict(self.evidence, mode="npu", task="propose", plan=dict(query=ANCHOR, developer="lead"))
        proposal = dict(session_id="1" * 32, view=view, result=self.author)
        review = dict(load(self.reviewer), session_id="2" * 32)
        review["view"]["mode"] = "npu"
        save(lead, proposal)
        save(self.reviewer, review)

        def issue():
            return research.receipt(self.loop, "lead", 3, sha(LAYER.encode()), CHAIN, view, self.author, 4)

        self.assertEqual(self.verify(issue())["role"], "lead")
        for path, invalid in [
            (lead, dict(proposal, view=dict(view, task="plan"))),
            (lead, dict(proposal, session_id="")),
            (self.reviewer, dict(review, session_id=proposal["session_id"])),
            (self.reviewer, dict(review, view=dict(review["view"], layer_sha256="9" * 64))),
            (self.reviewer, dict(review, result=dict(verdict="reject"))),
        ]:
            original = path.read_bytes()
            save(path, invalid)
            with self.subTest(record=invalid), self.assertRaises(ValueError):
                self.verify(issue())
            path.write_bytes(original)

        issue()
        other = self.loop.out / ("api-" + "b" * 32) / "sessions/reviewer/0004.json"
        other.parent.mkdir(parents=True)
        other.write_bytes(self.reviewer.read_bytes())
        record = load(self.record)
        record["files"][1]["path"] = other.relative_to(self.loop.out).as_posix()
        save(self.record, record)
        with self.assertRaises(ValueError):
            self.verify(sha(self.record.read_bytes()))

    def test_tampering_with_any_record_is_rejected(self):
        digest = self.issue()
        for path in (self.record, self.developer, self.reviewer):
            original = path.read_bytes()
            path.write_bytes(original + b" ")
            with self.subTest(file=path.name), self.assertRaises(ValueError):
                self.verify(digest)
            path.write_bytes(original)

    def test_hashing_a_rejected_review_or_mismatched_proposal_does_not_authorize_it(self):
        for role, key, value in ((self.reviewer, "verdict", "reject"), (self.developer, "source", "different")):
            original = role.read_bytes()
            data = load(role)
            data["result"][key] = value
            save(role, data)
            digest = self.issue()
            with self.subTest(field=key), self.assertRaises(ValueError):
                self.verify(digest)
            role.write_bytes(original)
