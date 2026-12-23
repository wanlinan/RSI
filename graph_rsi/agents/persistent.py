"""A single Codex conversation owns NPU research. Only the controller can spend a trial."""
from __future__ import annotations

import json
import threading
import time
from uuid import uuid4

from graph_rsi.agents import lead_prof, lead_raw, lead_transport, server
from graph_rsi.agents.client import encode, seconds_left
from graph_rsi.tools import research
from graph_rsi.tools.graph import window_index
from graph_rsi.tools.instrument import STR, tool

RECORD = {"diagnose": "parent", "candidate": "candidate", "reflect": "lesson", "accuracy": "accuracy"}


def catalog(local, autonomous):
    """Static schemas. The currently valid record and exact enums come from observe."""
    items = [
        tool("observe", "See the current experiment, receipts, review feedback and required fields. "
             "Long polls during review or device work. Repeat while busy. Stop on closed or paused.", {}),
        tool("evidence", "Read an omitted field of the current evidence by key. Start at offset=0; "
             "concatenate the JSON fragments until next_offset is null.",
             dict(key=STR, offset=dict(type="integer", minimum=0)), ["key", "offset"]),
        tool("record", "Save the required parent/candidate diagnosis, lesson or accuracy response. "
             "Copy ticket and record type from observe. answer is a JSON object encoded as a string.",
             dict(ticket=STR, record=STR, answer=STR), ["ticket", "record", "answer"]),
        tool("review_pass", "Submit one complete implementation and rationale for independent review. "
             "Use the exact FX name, a stable direction and full rewrite(gm). If approved, the controller "
             "checks replay and runs the experiment. Call observe for the verdict and actual result.",
             dict(ticket=STR, query=STR, reason=STR, purpose=STR, strategy=STR, focus=STR, kind=STR,
                  direction=STR, source=STR, observation=STR, mechanism=STR, falsifier=STR),
             ["ticket", "query", "reason", "kind", "direction", "source", "observation", "mechanism", "falsifier"]),
        tool("inspect_target", "Inspect an exact FX node, neighboring sites, failed layer and Python API.",
             dict(query=STR), ["query"]),
        tool("experience", "Search verified and negative observations in this device scope. "
             "query='' for all or use validated / negative. Advance with next_offset.",
             dict(query=STR, offset=dict(type="integer", minimum=0)), ["query", "offset"]),
        tool("pause", "Pause before sending a candidate if no safe experiment remains. Explain why.",
             dict(ticket=STR, reason=STR), ["ticket", "reason"]),
        *lead_prof.catalog(trial_id="bound"),
    ]
    if autonomous:
        items.append(tool("hp_source", "Look up the training revision. requests is a JSON array string, "
                          "1..6 objects with operation (tree/search/read/fx), path (hyper_parallel/...; omit for fx), "
                          "query ('' for read/tree), offset (zero based), limit (1..120 or 1..30 for fx). "
                          "Use read before proposing and cite an actual file.py:line in observation. "
                          "Only the last three batches containing actual read lines are used for review.",
                          dict(requests=STR), ["requests"]))
    if local:
        from graph_rsi.agents.prof_python import descriptor
        items.extend(lead_raw.descriptors(["parent", "candidate"]))
        items.append(tool("prof_files", "List bound CSV and trace/communication JSON files and sizes for prof_python.",
                          dict(sample=dict(type="string", enum=["parent", "candidate"]),
                               rank=dict(type="integer", minimum=0, maximum=7)), ["sample", "rank"]))
        items.append(descriptor())
    return items


def _contract(view):
    item = server.catalog("lead", view)[-1]
    return dict(hint=item["description"], fields=item["inputSchema"]["properties"])


def _author_view(view):
    kinds = ["schedule"] if view.get("phase") == "draft" else ["schedule", "rewrite"]
    return dict(view, task="propose", kinds=kinds, combined_submission=True)


def _proposal(view, args):
    fields = _contract(view)["fields"]
    plan = dict(developer="lead", **{k: args[k] for k in fields if k != "developer"})
    author = dict(action="propose", **{k: args[k] for k in _contract(_author_view(view))["fields"] if k != "action"})
    if set(args) != (set(plan) - {"developer"}) | (set(author) - {"action"}):
        raise ValueError("Use only the fields in observe, including the indicated optional fields")
    if len(plan["query"]) > 100:
        raise ValueError("Use one exact FX node name")
    return server.check_lead(view, plan), server.check_lead(_author_view(view), author)


class Research:
    """The controller waits at durable receipt boundaries. Tools never expose DeviceTools.call."""

    def __init__(self, controller):
        self.loop = controller
        self.team = controller.team
        self.out = controller.out
        self.folder = self.team.directory / "lead"
        self.local = controller.spec["device"].get("executor") == "local"
        self.tools = {t["name"]: t for t in catalog(self.local, controller.autonomous)}
        self.condition = threading.Condition()
        self.pending = self.answer = self.done = self.review = self.implementation = None
        self.process = self.transport = None
        self.reads = []
        self.profile = None
        self.queries = []

    def source_reads(self):
        return list(self.reads)

    def observe(self):
        # Let the controller own all state transitions and all device waits.
        with self.condition:
            self.condition.wait_for(lambda: self.pending or self.done, timeout=45)
            if self.done:
                return self.done
            if not self.pending:
                return dict(state="busy", review=self.review, instruction="Call observe again")
            view = self.pending
            task = view.get("task", "accuracy")
            result = dict(state="research", ticket=self.ticket, review=self.review,
                          record=RECORD.get(task, "pass"), contract=_contract(view))
            if task == "plan":
                result["contract"] = dict(
                    target={k: v for k, v in result["contract"]["fields"].items() if k != "developer"},
                    implementation=_contract(_author_view(view)))
                fields = result["contract"]["implementation"]["fields"]
                fields.pop("action")
                fields["kind"] = dict(type="string", enum=_author_view(view)["kinds"])
            if task in ("candidate", "reflect"):
                result["trial_id"] = view["trial_id"]
            # Large FX windows or source layers should not truncate the contract or
            # crowd the whole conversation. The Lead chooses which fields to read.
            remaining = 14000
            result.update(evidence={}, paged_fields={})
            for key, data in sorted(view.items(), key=lambda item: len(encode(item[1]))):
                size = len(encode(data))
                if size <= remaining:
                    result["evidence"][key] = data
                    remaining -= size
                else:
                    result["paged_fields"][key] = size
            return result

    def exchange(self, view):
        """The two legacy plan/source receipts are split from ONE verified review_pass call."""
        if view.get("task") == "propose":
            if not self.implementation or self.implementation[0] != view["plan"]:
                raise RuntimeError("Missing matching Lead submission")
            _, author = self.implementation
            self.implementation = None
            return dict(result=server.check_lead(view, author), tools=["review_pass"],
                        queries=[dict(tool="hp_source", result=row) for row in self.reads])
        if self.process is None:
            self.start()
        with self.condition:
            if view.get("mode") == "npu" and self.profile != view.get("profile_id"):
                self.profile = view.get("profile_id")
                self.reads.clear()
            self.ticket, self.pending = uuid4().hex, view
            self.queries, self.implementation, self.answer = [], None, None
            self.condition.notify_all()
            try:
                while self.answer is None:
                    if self.process.poll() is not None:
                        raise RuntimeError("持续 Lead 已退出，保留原任务并使用 --resume，详见 sessions/lead/codex.log")
                    self.condition.wait(timeout=seconds_left(1))
                return dict(result=self.answer, queries=self.queries, tools=[self.submission])
            finally:
                self.pending = None

    def _read(self, view, name, args):
        trial = view.get("trial_id")
        if name == "evidence":
            offset = args["offset"]
            raw = encode(view[args["key"]])
            if type(offset) is not int or not 0 <= offset < len(raw):
                raise ValueError("Invalid evidence offset")
            return dict(fragment=raw[offset:offset + 10000],
                        next_offset=offset + 10000 if offset + 10000 < len(raw) else None)
        if name == "experience":
            return self.loop.call("inspect_experience", args)
        if name == "prof_files":
            rank = args["rank"]
            capture = lead_raw._captures(self.out, trial).get(args["sample"])
            if not capture or type(rank) is not int or not 0 <= rank <= 7:
                raise ValueError("Unavailable sample or rank")
            files = lead_raw._files(capture[1], rank, include_json=True)
            return dict(profile_id=capture[0], files={k: p.stat().st_size for k, p in files.items()})
        if name == "prof_python":
            from graph_rsi.agents.prof_python import analyze
            return analyze(self.out, self.folder, args, trial_id=trial)
        if name.startswith("prof_csv_"):
            return lead_raw.query(self.out, name, args, trial_id=trial)
        if name.startswith("prof_"):
            return lead_prof.query(self.loop.call, name, args, trial_id=trial)
        status = self.loop.call("inspect", {})
        if name == "hp_source":
            requests = research.query_batch(args["requests"])
            index = None
            if any(q["operation"] == "fx" for q in requests):
                if not status.get("diagnosis"):
                    raise ValueError("Use prof_graph before the parent diagnosis")
                index = window_index.fetch(self.out, status)
                if index is None:
                    raise ValueError("No bound FX index")
            result = dict(requests=requests, pages=research.execute(self.loop.tools, index, requests))
            if any(research.reads([result])):
                self.reads = [*self.reads, result][-research.MAX_ROUNDS:]
            return result
        if name == "inspect_target" and view.get("task") in ("diagnose", "plan"):
            query = args["query"]
            if not isinstance(query, str) or not 1 <= len(query) <= 100:
                raise ValueError("Expected exact FX node")
            graph = self.loop.graph(query=query)
            if not graph.get("items"):
                raise ValueError("Missing target")
            evidence = {}
            self.loop.developer_evidence(status, evidence, dict(query=query), query, graph)
            index = window_index.fetch(self.out, status) if status.get("diagnosis") else None
            if index:
                evidence["window"] = window_index.neighborhood(index, query, any_node=self.loop.autonomous)
            return evidence
        raise ValueError("Unavailable for this capture")

    def call(self, name, args):
        if name not in self.tools or not isinstance(args, dict):
            raise ValueError("Unknown tool")
        schema = self.tools[name]["inputSchema"]
        if set(args) - set(schema["properties"]) or not set(schema["required"]) <= set(args):
            raise ValueError("Invalid arguments")
        if name == "observe":
            return self.observe()
        with self.condition:
            view = self.pending
            if not view or time.monotonic() >= self.team.deadline:
                raise ValueError("No active research context. Call observe.")
            task = view.get("task", "accuracy")
            if name not in ("review_pass", "record", "pause"):
                if task == "accuracy":
                    raise ValueError("Only accuracy records are available")
                result = self._read(view, name, args)
                self.queries.append(dict(tool=name, arguments=args, result=result))
                return result
            if args["ticket"] != self.ticket:
                raise ValueError("Stale ticket. Call observe.")
            if name == "record" and task in RECORD and args["record"] == RECORD[task]:
                answer = server.check_lead(view, json.loads(args["answer"]))
                if task == "reflect":
                    from graph_rsi.memory.experience import _check
                    _check(dict(trial_id=view["receipt"]["id"], **answer))
            elif name == "review_pass" and task == "plan":
                answer, author = _proposal(view, {k: v for k, v in args.items() if k != "ticket"})
                if self.loop.autonomous:
                    research.origin(author, self.reads, self.loop.revision)
                self.implementation = answer, author
                self.review = None
            elif name == "pause" and task == "plan":
                answer = dict(developer="stop", reason=args["reason"], query="无")
                for k, v in _contract(view)["fields"].items():
                    if k not in answer:
                        answer[k] = v["enum"][0]
                server.check_lead(view, answer)
            else:
                raise ValueError("Wrong record. Inspect the outstanding contract with observe.")
            self.pending, self.answer, self.submission = None, answer, name
            self.condition.notify_all()
            return dict(received=True, instruction="Call observe for the outcome; do not resubmit.")

    def start(self):
        self.transport = lead_transport.serve(self)
        url, token = self.transport.__enter__()
        self.process = lead_transport.start(self, url, token)

    def close(self, status):
        if self.transport is None:
            return
        try:
            with self.condition:
                self.done = dict(state="closed" if status.get("learning_complete") else "paused",
                                 review=self.review, result={k: status.get(k) for k in
                                 ("stop_reason", "measured", "promotions", "best_sha256", "target_confirmed")})
                self.condition.notify_all()
            if self.process:
                lead_transport.stop(self)
        finally:
            self.transport.__exit__(None, None, None)


def run(loop):
    lab = Research(loop)
    loop.team.live = lab
    status = {}
    try:
        status = loop.run()
        return status
    finally:
        lab.close(status)
        loop.team.live = None
