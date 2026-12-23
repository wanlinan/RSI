"""A single Codex conversation owns NPU research. Only the controller can spend a trial."""
from __future__ import annotations

import json
import re
import threading
import time
from uuid import uuid4

from graph_rsi.agents import lead_prof, lead_raw, lead_transport, server
from graph_rsi.agents.client import encode, seconds_left
from graph_rsi.tools import research
from graph_rsi.tools.graph import parallel_strategy, window_index
from graph_rsi.tools.graph.review import python_api
from graph_rsi.experiment import profiling, critical_path
from graph_rsi.tools.instrument import STR, tool

RECORD = {"diagnose": "parent", "candidate": "candidate", "reflect": "lesson", "accuracy": "accuracy"}


DIRECTION = r"^[a-z][a-z0-9_]{1,47}$"


def _pass_tool(local=False):
    name = dict(type="string", pattern="^[A-Za-z_][A-Za-z_0-9]{0,99}$")
    fields = dict.fromkeys(profiling.PLAN, STR)
    if local:
        fields["screen"] = dict(type="string", enum=["three_layer"], description=(
            "Optional three-layer, 12-step paired screen before the full run. Use for hypotheses that "
            "apply unchanged on both graphs. Only a measured positive, safe result advances. "
            "Omit for full-network-only work. Never changes the acceptance standard."))
    fields["direction"] = dict(type="string", pattern=DIRECTION,
                               description="Stable lowercase ASCII identifier, for example advance_group_2.")
    return tool("review_pass", "When ready, submit a complete rewrite(gm) for independent review. "
                "Explain the whole-step path, concurrent costs, propagation, joint scope and exclusions. "
                "Anchor identifies one member, not the research scope. Declare all changed launches in "
                "member_names including anchor, or use a named strategy_group. For a justified isolated "
                "probe or compute rewrite omit both. No plan or prescribed inspection sequence.",
                dict(ticket=STR, anchor=name, kind=dict(type="string", enum=["schedule", "rewrite"]),
                     purpose=dict(type="string", enum=["improve", "probe"]),
                     strategy=dict(type="string", enum=["new", "refine"]),
                     strategy_group=STR, member_names=dict(type="array", items=name, minItems=1,
                                                            maxItems=2048, uniqueItems=True),
                     **fields),
                ["ticket", "anchor", "kind", *profiling.PLAN])


def _fragment(value, offset):
    raw = encode(value)
    if type(offset) is not int or not 0 <= offset < len(raw):
        raise ValueError("Invalid evidence offset")
    end = offset + 10000
    return dict(fragment=raw[offset:end], next_offset=end if end < len(raw) else None)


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
        _pass_tool(local),
        tool("strategy_map", "Whole parent FX inventory. Use family='' for counts or an exact family key "
             "for all members across layers, shapes and phases, including blocked or unpaired calls. "
             "Use launch/wait positions to inspect dependencies. Families are not binding groups. "
             "Concatenate JSON fragments via next_offset starting at zero.",
             dict(family=STR, offset=dict(type="integer", minimum=0)), ["family", "offset"]),
        tool("strategies", "Optional rank-zero discovery. Use group='' for the catalog or an exact group "
             "ID for members and checks. Concatenate JSON fragments via next_offset, starting at zero.",
             dict(group=STR, offset=dict(type="integer", minimum=0)), ["group", "offset"]),
        tool("parent_source", "Page through the current Pass chain, starting at offset=0.",
             dict(offset=dict(type="integer", minimum=0)), ["offset"]),
        tool("trial_evidence", "Page through a completed preflight's paired measurements. "
             "Use an id from history. Start at offset=0 and concatenate JSON fragments.",
             dict(trial_id=STR, offset=dict(type="integer", minimum=0)), ["trial_id", "offset"]),
        tool("inspect_target", "Optionally inspect an FX compute or launch node, without selecting it for review.",
             dict(query=STR), ["query"]),
        tool("experience", "Search verified and negative observations in this device scope. "
             "query='' for all or use validated / negative. Advance with next_offset.",
             dict(query=STR, offset=dict(type="integer", minimum=0)), ["query", "offset"]),
        tool("pause", "Pause before sending a candidate if no safe experiment remains. Explain why.",
             dict(ticket=STR, reason=STR), ["ticket", "reason"]),
        *lead_prof.catalog(trial_id="bound"),
    ]
    if local or autonomous:
        # Access to training sources is independent of proposal provenance policy.
        policy = ("Read the source and cite a read file.py:line in observation. Only the last three batches "
                  "with source lines count. Do not reuse RSI passes. For a native upstream Pass use rewrite, "
                  "read the definition and full run method, and cite a line inside the class."
                  if autonomous else "Optional research. No source citation is required for review.")
        items.append(tool("hp_source", "Read-only HyperParallel Python at the bound training revision, or parent FX. "
                          "requests is a JSON array string of 1..6 objects. Each has operation (tree/search/read/fx), "
                          "path (hyper_parallel or a subpath, omit for fx), query ('' for tree/read, "
                          "2..100 literal characters for search, node or target for fx), zero-based offset, "
                          "limit (1..120, up to 30 for fx). " + policy,
                          dict(requests=STR), ["requests"]))
    if local:
        from graph_rsi.agents.prof_python import descriptor
        items.extend(lead_raw.descriptors(["parent", "candidate"]))
        items.append(tool("prof_files", "List bound CSV and trace/communication JSON files and sizes for prof_python.",
                          dict(sample=dict(type="string", enum=["parent", "candidate"]),
                               rank=dict(type="integer", minimum=0, maximum=7)), ["sample", "rank"]))
        items.append(descriptor())
        items.append(tool("critical_path", "Bound whole-step candidate minus parent. Compare rank/step deltas, "
                          "resource pressure, slow ranks and possible cross-group wait links. Read-only. "
                          "Use a diagnosed preflight ID or the one under analysis. Start at offset=0.",
                          dict(trial_id=STR, offset=dict(type="integer", minimum=0)), ["trial_id", "offset"]))
        items.append(tool("wait_chain", "Trace possible waiting peers and prior collectives on different "
                          "groups in the same step. query='' uses the largest local wait gap or specify an "
                          "exact HCCL name, optionally with @group. Hypotheses only, no clock alignment.",
                          dict(sample=dict(type="string", enum=["parent", "candidate"]),
                               step=dict(type="integer", minimum=0), rank=dict(type="integer", minimum=0, maximum=7),
                               query=dict(type="string", maxLength=128), depth=dict(type="integer", minimum=1, maximum=6)),
                          ["sample", "step", "rank", "query", "depth"]))
    return items


def _contract(view):
    if view.get("task") == "submit_pass":
        item = _pass_tool(view.get("three_layer_screen", False))
        schema = item["inputSchema"]
        schema["properties"]["kind"]["enum"] = view["kinds"]
        if not view.get("refinement"):
            schema["properties"]["strategy"]["enum"] = ["new"]
        return dict(hint=item["description"], fields=schema["properties"], required=schema["required"])
    item = server.catalog("lead", view)[-1]
    schema = item["inputSchema"]
    return dict(hint=item["description"], fields=schema["properties"], required=schema["required"])


def _proposal(view, args):
    # The source and scope travel together in a single, immutable Lead receipt.
    author = dict(action="propose", kind=args["kind"], **{k: args[k] for k in profiling.PLAN})
    server.check_lead(dict(view, task="propose", combined_submission=True), author)
    if not re.fullmatch(DIRECTION, author["direction"]):
        raise ValueError("direction must match [a-z][a-z0-9_]{1,47}. Correct it and reuse this ticket and source.")
    scope = dict(anchor=args["anchor"], purpose=args.get("purpose", "improve"), strategy=args.get("strategy", "new"))
    if author["kind"] not in view["kinds"] or scope["purpose"] not in ("improve", "probe"):
        raise ValueError("Invalid implementation kind or purpose")
    if scope["strategy"] not in ("new", "refine") or (scope["strategy"] == "refine" and not view.get("refinement")):
        raise ValueError("No matching refinement reference")
    if "screen" in args:
        if args["screen"] != "three_layer" or not view.get("three_layer_screen") or view.get("phase") != "trial":
            raise ValueError("Three-layer screening requires a bound local trial and a measured parent")
        scope["screen"] = "three_layer"
    if "strategy_group" in args:
        if not isinstance(args["strategy_group"], str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,99}", args["strategy_group"]):
            raise ValueError("Invalid strategy identifier")
        scope["strategy_group"] = args["strategy_group"]
    names = args.get("member_names", [])
    if not isinstance(names, list) or len(names) > 2048 or ("member_names" in args and not names):
        raise ValueError("Expected a nonempty array of at most 2048 launches")
    for n in [scope["anchor"], *names]:
        if not isinstance(n, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]{0,99}", n):
            raise ValueError("Expected an exact FX name")
    if names:
        if len(set(names)) != len(names) or scope["anchor"] not in names:
            raise ValueError("Declare distinct launches including the anchor")
        scope["member_names"] = names
    return dict(author, scope=scope)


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
        self.pending = self.answer = self.done = self.review = None
        self.process = self.transport = None
        self.screen = None
        self.reads = []
        self.profile = None
        self.queries = []

    def _index(self, status):
        """Lazily bind a read or a final submission to the current parent."""
        if status["analysis_id"] == "archive":
            return None
        if not status.get("window_sha256") or not status.get("diagnosis"):
            info = self.loop.call("inspect_communication_windows", {})
            if not info.get("available"):
                return None
            status = dict(status, window_sha256=info["window_sha256"],
                          diagnosis=status.get("diagnosis") or dict(report_sha256=info["report_sha256"]))
        return window_index.fetch(self.out, status)

    def diagnose(self, status):
        # Archive checks do not select the windows shown to the Lead.
        note = self.loop.ask("lead", task="diagnose", parent=status["analysis_parent"],
                             min_gain=status["min_gain"], **self.loop.experience(status))
        self.loop.call("diagnose", dict(context_id=status["context_id"], **note))

    def recent_outcomes(self, status):
        """Same-parent diagnostics are optional context, never a new trial or a ranking."""
        rows = []
        for record in reversed(status.get("candidate_analyses", [])):
            if record.get("parent") != status["analysis_parent"]:
                continue
            key = record["trial_id"]
            info = critical_path.brief(self.out, key)
            row = dict(trial_id=key, direction=record["direction"], historical_gain=record.get("gain"),
                       mean_prof_delta_ms=info.get("mean_delta_ms"), next_test=record.get("next_test", "")[:100])
            if info.get("contemporary_parent"):
                row["contemporary_parent"] = info["contemporary_parent"]
            rows.append(row)
            if len(rows) == 5:
                break
        return rows

    def submission(self, status):
        """Give the Lead the ledger and tools. Resolve scope only after it submits."""
        from graph_rsi.memory import refinement
        phase = status["next_action"]
        loop = self.loop
        evidence = dict(phase=phase, parent=status["analysis_parent"], diagnosis=status["diagnosis"],
                        min_gain=status["min_gain"], remaining=status["attempts_left"],
                        measured=status["measured"], measured_left=status.get("measured_left"),
                        history=status["history"], rejected=loop.prior_rejections + loop.refusals,
                        previous_strategies=[r for r in loop.strategy_runs if r["parent"] == status["analysis_parent"]],
                        python_api=python_api(), **loop.experience(status))
        # Give both roles the distribution, never a preselected target. Submission
        # still rebinds the declared members against the current authenticated index.
        if phase == "trial" and status.get("window_sha256") and status.get("diagnosis"):
            parent_index = self._index(status)
            if parent_index:
                evidence["strategy_map"] = parallel_strategy.inventory(parent_index)
        if (self.local and phase == "trial" and loop.spec.get("continuous") and status.get("best_sha256")
                and status["best_sha256"] == status["analysis_parent"]):
            from graph_rsi.backends.npu import screening
            evidence["three_layer_screen"] = True
            outcomes = screening.recent(self.out, loop.spec, status["analysis_parent"])
            if outcomes:
                evidence["screen_history"] = [screening.summary(r) for r in outcomes[-6:]]
        if getattr(self.team, "accuracy", None) and self.team.accuracy.last:
            evidence["accuracy"] = self.team.accuracy.last
        if status.get("draft_sha256") and status["analysis_parent"] == status["inherited"]:
            evidence["archived_draft"] = loop.call("inspect_draft", {})
        reference = None
        if status.get("candidate_analysis") and phase == "trial":
            analyses = status["candidate_analyses"]
            evidence["candidate_analyses"] = analyses
            if self.local:
                evidence["recent_outcomes"] = self.recent_outcomes(status)
                if status.get("best_sha256"):
                    evidence["timing_control"] = "A1 / B / A2 without Prof before diagnostic capture. " \
                        "A1/A2 use the same parent. Diagnostic only. Historical gate and two ABBA windows unchanged."
            reference = (refinement.select(self.out, status, analyses) if analyses
                         else None if loop.autonomous else refinement.seed(self.out, status))
            if reference:
                evidence["refinement"] = {k: v for k, v in reference.items() if k != "source"}
                evidence["revision_source"] = reference["source"]
        kinds = ["schedule"] if phase == "draft" else ["schedule", "rewrite"]
        author = loop.ask("lead", task="submit_pass", kinds=kinds, **evidence)
        if author["action"] == "pause":
            return None
        scope = author["scope"]
        current = loop.call("inspect", {})
        if current["context_id"] != status["context_id"] or current["analysis_id"] != status["analysis_id"]:
            raise ValueError("Stale parent or submission context")
        index = self._index(current)
        anchor = scope["anchor"]
        if phase == "draft":
            if scope.get("strategy_group") or scope.get("member_names"):
                raise ValueError("Group replay needs a measured parent")
        else:
            if not index:
                raise ValueError("Submission requires a bound parent index")
            selection = {k: scope[k] for k in ("anchor", "strategy_group", "member_names") if k in scope}
            group = parallel_strategy.bind(index, loop.autonomous, selection)
            if group:
                evidence["joint_strategy"] = group
            elif not loop.autonomous and author["kind"] != "rewrite":
                raise ValueError("Use a compute rewrite or declare the affected communication launches")
            evidence["exact_window"] = window_index.neighborhood(index, anchor, any_node=True)
            if status.get("candidate_analysis"):
                evidence["overlap_goal"] = dict(parent_profile=status["analysis_id"], min_gain=status["min_gain"])
        layers = loop.parent_layers(status)
        if loop.autonomous:
            evidence["research_history"] = list(self.reads)
        if scope["strategy"] != "refine":
            reference = None
            evidence.pop("revision_source", None)
        evidence.update(scope=scope, layer_count=len(layers))
        return dict(evidence=evidence, index=index, author=author, layers=layers, reference=reference)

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
            if task != "accuracy" and "hp_source" in self.tools:
                result["hp_source"] = dict(revision=self.loop.spec["device"]["identity"]["hp"],
                                           read_only=True, citation_required=self.loop.autonomous)
            if self.screen:
                result["screen"] = self.screen
            if task in ("candidate", "reflect"):
                result["trial_id"] = view["trial_id"]
            # Large FX windows or source layers should not truncate the contract or
            # crowd the whole conversation. The Lead chooses which fields to read.
            remaining = 14000
            result.update(evidence={}, paged_fields={})
            focus = {"recent_outcomes", "critical_path", "contemporary_parent"}
            for key, data in sorted(view.items(), key=lambda item: (item[0] not in focus, len(encode(item[1])))):
                size = len(encode(data))
                if size <= remaining:
                    result["evidence"][key] = data
                    remaining -= size
                else:
                    result["paged_fields"][key] = size
            return result

    def exchange(self, view):
        """Wait for one receipt in the running Lead process, regardless of tool count."""
        if self.local and view.get("task") == "candidate":
            info = critical_path.brief(self.out, view["trial_id"])
            control = info.pop("contemporary_parent", None)
            view = dict(view, critical_path=info, contemporary_parent=control)
        if self.process is None:
            self.start()
        with self.condition:
            if view.get("mode") == "npu" and self.profile != view.get("profile_id"):
                self.profile = view.get("profile_id")
                self.reads.clear()
            self.ticket, self.pending = uuid4().hex, view
            self.queries, self.answer = [], None
            self.condition.notify_all()
            try:
                while self.answer is None:
                    if self.process.poll() is not None:
                        raise RuntimeError("持续 Lead 已退出，保留原任务并使用 --resume，详见 sessions/lead/codex.log")
                    self.condition.wait(timeout=seconds_left(1))
                return dict(result=self.answer, queries=self.queries, tools=[self.submitted_tool])
            finally:
                self.pending = None

    def _read(self, view, name, args):
        trial = view.get("trial_id")
        if name == "evidence":
            return _fragment(view[args["key"]], args["offset"])
        if name == "experience":
            return self.loop.call("inspect_experience", args)
        if name == "wait_chain":
            return lead_raw.wait_chain(self.out, trial, args)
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
                index = self._index(status)
                if index is None:
                    raise ValueError("No bound FX index")
            result = dict(requests=requests, pages=research.execute(self.loop.tools, index, requests))
            if self.loop.autonomous and any(research.reads([result])):
                self.reads = [*self.reads, result][-research.MAX_ROUNDS:]
            return result
        if name == "critical_path":
            return _fragment(critical_path.read(self.out, args["trial_id"]), args["offset"])
        if name == "trial_evidence":
            key = args["trial_id"]
            if not status.get("candidate_analysis") or not any(
                    e["id"] == key and e["stage"] == "preflight" and not e.get("restore")
                    for e in status["history"]):
                raise ValueError("Choose a completed candidate from this campaign")
            return _fragment(self.loop.call("inspect_candidate_evidence", dict(trial_id=key)), args["offset"])
        if name == "parent_source":
            return _fragment(self.loop.parent_layers(status), args["offset"])
        if name in ("strategy_map", "strategies"):
            index = self._index(status)
            if not index:
                raise ValueError("No bound FX index")
            if name == "strategy_map":
                return _fragment(parallel_strategy.inventory(index, args["family"]), args["offset"])
            menu, _ = parallel_strategy.catalog(index, self.loop.autonomous)
            menu.pop("priority", None)
            key = args["group"]
            if key != "":
                if key not in menu["choices"]:
                    raise ValueError("Unknown group on this parent")
                menu = parallel_strategy.bind(index, self.loop.autonomous,
                                              dict(anchor=menu["choices"][key]["anchor"], strategy_group=key))
            return _fragment(menu, args["offset"])
        if name == "inspect_target":
            query = args["query"]
            if not isinstance(query, str) or not 1 <= len(query) <= 100:
                raise ValueError("Expected exact FX node")
            return self.loop.call("inspect_communication_windows", dict(query=query)).get("window") or self.loop.graph(query=query)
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
            elif name == "review_pass" and task == "submit_pass":
                answer = _proposal(view, args)
                if self.loop.autonomous:
                    research.origin(answer, self.reads, self.loop.revision)
                self.review = self.screen = None
            elif name == "pause" and task == "submit_pass":
                reason = args["reason"]
                if not isinstance(reason, str) or not reason.strip() or len(reason) > 600 or not reason.isprintable():
                    raise ValueError("Expected a short reason for pausing")
                answer = dict(action="pause", reason=reason)
            else:
                raise ValueError("Wrong record. Inspect the outstanding contract with observe.")
            self.pending, self.answer, self.submitted_tool = None, answer, name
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
