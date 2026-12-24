"""Bind the DSV4.1 campaign to its device and persist each state transition."""
from __future__ import annotations

import time
from pathlib import Path
from uuid import uuid4

from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment import profiling as prof_lead
from graph_rsi.experiment import rounds, scheduler as cont, storage
from graph_rsi.experiment.records import exclusive, json_sha, load, read_source, save, sha
from graph_rsi.memory import bank
from graph_rsi.tools.instrument import CONTEXT, STR, tool


def prepare(args, out):
    if not args.recipe or not args.devices or not args.container or out.exists():
        raise ValueError("需要 --container、--recipe、--devices 和未使用过的输出目录")
    config = cont.options(args)
    if getattr(args, "until_deadline", False):
        config["until_deadline"] = True
    budget = 43200 if args.budget_s is None else args.budget_s
    trials = 4 if args.max_rounds is None else args.max_rounds
    goal = 1.02 if args.target_speedup is None else args.target_speedup
    if not 1 <= trials <= 100 or not 1 < goal <= 100 or not 1 <= budget <= 86400:
        raise ValueError("预算上限 24 小时，候选数在 1 至 100 之间，加速比大于 1 且不超过 100")
    wait = args.wait_devices_s if args.wait_devices_s is not None else 0
    if not 0 <= wait <= budget:
        raise ValueError("等待设备的时间不得超过总预算")
    if args.measured_trials is not None:
        if not 1 <= args.measured_trials <= trials:
            raise ValueError("实测目标须在 1 和最大提交次数之间")
        config["measured_trials"] = args.measured_trials
    binding = dict(defer_idle=bool(wait or args.profile_run))
    if args.executor == "local":
        binding["executor"] = "local"
    device = npu_transport.bind(args.recipe, args.devices, args.npu, args.container, **binding)
    memory = args.memory.resolve() if args.memory else out.parent / "device-memory"
    bank.history(memory, device["scope"])
    spec = dict(device=device, deadline=int(time.time()) + budget, trials=trials, target=goal,
                memory=str(memory), continuous=config, analyze_prof=True)
    inherited = cont.bootstrap(spec, config)
    if wait:
        spec["wait_devices_s"] = wait
    if args.profile_memory:
        spec["profile_memory"] = True
    if args.profile_candidates or args.autonomous:
        spec.update(profile_candidates=True, candidate_analysis=True)
    if args.autonomous:
        if inherited:
            from graph_rsi.tools.research import check_parent
            check_parent(inherited)
        spec["autonomous"] = True
    if args.profile_run:
        spec["profile_archive"] = prof_lead.archive(args.profile_run, device, config["inherited"])
    out = storage.create(out, getattr(args, "workspace", None))
    if inherited:
        (out / "inherited.py").write_bytes(inherited)
    save(out / "mission.json", spec)
    save(out / "campaign.json", dict(events=[], pending=None, closed=False, reads=[]))
    return out, spec


FIELDS = ("report",)


def _continuous_tools():
    lessons = dict(type="array", items=dict(type="object"))
    views = ["status", "graph", "profile", "model", "source", "failure", "verification"]
    return [
        tool("inspect", "Inspect status, the current profile, graph, or a previous trial.",
             dict(view=dict(type="string", enum=views), query=STR, trial_id=STR, offset=dict(type="integer", minimum=0))),
        tool("baseline", "Measure the original graph.", CONTEXT, ["context_id"]),
        tool("restore", "Remeasure the historical winner against the original.", CONTEXT, ["context_id"]),
        tool("profile", "Capture the current best profile and post-transform graph.",
             dict(**CONTEXT, trial_id=STR), ["context_id"]),
        tool("trial", "Append one layer to the current best.",
             dict(**CONTEXT, mode=dict(type="string", enum=["new"]), source=STR, direction=STR,
                  overlap_anchor=STR, operator_anchor=STR, overlap_purpose=STR, **dict.fromkeys(FIELDS, STR)),
             ["context_id", "mode", "direction", "source", *FIELDS]),
        tool("confirm", "Verify a candidate in two independent ABBA windows.",
             dict(**CONTEXT, trial_id=STR), ["context_id", "trial_id"]),
        tool("wait", "Collect the pending job without relaunching it.", {}),
        tool("reflect", "Write one lesson for the first outstanding trial.",
             dict(**CONTEXT, lessons=lessons), ["context_id", "lessons"]),
        tool("finish", "Record outstanding lessons and close the experiment.",
             dict(**CONTEXT, reason=STR, lessons=lessons), ["context_id", "reason", "lessons"]),
    ]


def _receipt(pending, result, config):
    from graph_rsi.backends.npu.verify import valid_acceptance
    stage = pending["stage"]
    outcomes = {"baseline": {"ok"}, "profile": {"ok"}, "profile-pass": {"ok"},
                "preflight": {"keep", "discard"}, "verify": {"accepted", "rejected", "discard"}}
    if (not isinstance(result, dict) or set(result) != {"metrics", "decision"}
            or result["decision"] not in outcomes[stage] | {"failed", "blocked"}
            or not isinstance(result["metrics"], dict)):
        raise ValueError("Unexpected device response")
    data = result["metrics"]
    if result["decision"] == "accepted":
        try:
            valid = (valid_acceptance(data, pending["sha256"])
                     and data["config_sha256"] == config
                     and data["gate"] >= pending.get("min_gain", 0.02)
                     and ("performance_metric" not in data or "parent" in pending)
                     and ("parent" not in pending or (data["parent_sha256"] == pending["parent"]
                         and data["min_gain"] == pending["min_gain"])))
        except (KeyError, ValueError, TypeError):
            valid = False
        if not valid:
            raise ValueError("Invalid ABBA verification receipt")
    return {k: pending[k] for k in ("id", "stage", "sha256", "hypothesis", "parent", "restore",
                                       "direction") if k in pending} | result


def _event(state, key):
    for event in state["events"]:
        if event["id"] == key:
            return event
    raise ValueError("Unknown trial_id")


def _warmup_lines(audits):
    """Report the existing second-step trace. A hit on a condition can skip its body."""
    groups = {}
    for rank, audit in enumerate(audits):
        hp = audit.get("hp") or {}
        delta = hp.get("runtime_delta") or {}
        lines = delta.get("lines") or hp.get("executed_lines") or {}
        for module, numbers in lines.items():
            key = module, tuple(numbers)
            groups.setdefault(key, []).append(rank)
    if not groups:
        return None
    return dict(note="第 2 步实际执行的改动行。条件命中不代表分支体执行，layer_hits 中 HP 计数是修改处数。",
                by_module=[dict(module=name, ranks=ranks, lines=",".join(map(str, lines[:32])),
                                truncated=len(lines) > 32)
                           for (name, lines), ranks in list(groups.items())[:8]],
                truncated=len(groups) > 8)


def _short(event):
    metrics = event["metrics"]
    row = {key: event[key] for key in ("id", "stage", "decision", "sha256")}
    row.update({k: metrics[k] for k in ("step_ms", "total_ms", "tokens_per_s", "gain", "memory", "max_error", "reason",
                                        "hits", "layer_hits", "cumulative_gain", "performance_metric", "mismatch", "errors",
                                        "pass_lines", "pass_diagnostic", "termination", "peak_allocated_mib", "peak_reserved_mib")
                if k in metrics})
    if event["stage"] == "preflight" and metrics.get("audit"):
        warmup = _warmup_lines(metrics["audit"])
        if warmup:
            row["hp_warmup"] = warmup
    if "contemporary_parent" in metrics:
        control = metrics["contemporary_parent"]
        row["contemporary_parent"] = {k: control[k] for k in (
            "available", "reason", "busy_parent", "queued_before", "a1_ms", "a2_ms", "historical_ms",
            "gain", "drift", "uncertain", "interrupted")
            if k in control}
        if "a1_ms" not in row["contemporary_parent"] and control.get("stages", {}).get("A1", {}).get("step_ms"):
            row["contemporary_parent"]["a1_ms"] = control["stages"]["A1"]["step_ms"]
    if "candidate_profile" in metrics:
        sample = metrics["candidate_profile"]
        row["candidate_profile"] = {k: sample[k] for k in ("available", "reason", "profile_memory") if k in sample}
    if "windows" in metrics:
        row["gate"] = metrics.get("gate")
        row["windows"] = []
        for w in metrics["windows"]:
            summary = {k: w[k] for k in ("gain", "throughput_gain", "total_gain", "accepted", "reasons", "variation")
                       if k in w}
            for side in ("control", "candidate"):
                if side in w:
                    summary[side + "_ms"] = w[side]["step_ms"]
            row["windows"].append(summary)
    row["failure"] = row.get("reason")
    return row


def _history(events, devices):
    """Annotate repeated FX structures in the brief, without editing or reusing measurements."""
    rows = [_short(e) for e in events]
    seen = {}
    ranks = len(devices.split(",")) if isinstance(devices, str) and devices else 0
    for event, row in zip(events, rows):
        if (event["stage"] != "preflight" or event.get("restore") or row["decision"] == "failed"
                or row.get("step_ms") is None or "parent" not in event):
            continue
        audits = event["metrics"].get("audit")
        if not ranks or not isinstance(audits, list) or len(audits) != ranks:
            continue
        pair = tuple((a.get("before"), a.get("after")) for a in audits if isinstance(a, dict))
        if len(pair) != ranks or not all(isinstance(v, str) and v for item in pair for v in item):
            continue
        key = event["parent"], pair
        previous = seen.get(key)
        if previous and previous["sha256"] != row["sha256"]:
            row["same_fx_by_rank"] = dict(trial=previous["id"], ranks=ranks,
                                          prior_ms=previous["step_ms"], diagnostic_only=True)
        seen[key] = row
    return rows


class DeviceTools:
    def __init__(self, out, *, persistent_lead=False):
        self.persistent_lead = persistent_lead
        self.out = out = storage.ledger(out)
        self.spec = load(out / "mission.json")
        self.device = self.spec["device"]
        self.scope = self.device["scope"]
        self.memory = Path(self.spec["memory"])
        self.path = out / "campaign.json"
        self._accuracy_diagnostics = {}
        self.config = self.spec["continuous"]
        self.catalog = _continuous_tools()
        extra = prof_lead.catalog()
        if self.spec.get("candidate_analysis"):
            from graph_rsi.experiment import candidates
            extra.extend(candidates.catalog())
            trial = next(item for item in self.catalog if item["name"] == "trial")
            trial["inputSchema"]["properties"]["revision_of"] = STR
            if self.spec.get("autonomous"):
                trial["inputSchema"]["properties"]["authorship"] = STR
                trial["inputSchema"]["required"].extend(["authorship", "overlap_anchor", "overlap_purpose"])
                replay = next(t for t in extra if t["name"] == "replay_schedule")
                replay["inputSchema"]["properties"]["target_node"] = STR
                replay["inputSchema"]["required"].append("target_node")
        self.catalog.extend(extra)
        self.prof_tools = {item["name"] for item in extra}

    def index_rounds(self, review=None):
        """Reconstruct the index on resume, or attach a code-only comment to its exact chain."""
        with exclusive(self.out):
            state = load(self.path)
            if review is not None:
                state.setdefault("code_reviews", {})[review["chain_sha256"]] = review
                state.setdefault("review_followups", {}).setdefault(json_sha(review), {})
                save(self.path, state)
            rounds.export(self.out, state)

    def record_review_note(self, review, role, path, text):
        """Keep advice outside the experimental receipts, context hash and experience bank."""
        with exclusive(self.out):
            state = load(self.path)
            chain = review["chain_sha256"]
            if state.get("code_reviews", {}).get(chain) != review:
                return
            notes = state.setdefault("review_followups", {}).setdefault(json_sha(review), {})
            key = path.relative_to(self.out).as_posix()
            notes[key] = dict(role=role, text=text, record=key, sha256=sha(path.read_bytes()))
            save(self.path, state)
            rounds.export(self.out, state)

    def _rpc(self, action, **data):
        if action == "start" and self.persistent_lead and self.device.get("executor") == "local":
            from graph_rsi.backends.npu.paired_preflight import eligible
            if eligible(data["request"]):
                data["paired"] = True
        return npu_transport.rpc(self.device, action, **data)

    def _mismatch_evidence(self, event):
        metrics = event["metrics"]
        if "accuracy_diagnostic" in metrics or self.device.get("executor") != "local":
            return metrics.get("accuracy_diagnostic")
        # Recover old local preflights on resume without rewriting their receipts.
        key = json_sha(event)
        if key not in self._accuracy_diagnostics:
            try:
                from graph_rsi.backends.npu.job import mismatch_diagnostic
                root = Path(npu_transport._validate(self.device)) / "job"
                config = self.device["identity"]["resources"][0]
                note = mismatch_diagnostic(root, config, event["sha256"], event.get("parent"), metrics.get("mismatch"))
            except (OSError, KeyError, ValueError, TypeError, IndexError):
                note = None
            self._accuracy_diagnostics[key] = note
        return self._accuracy_diagnostics[key]

    def _status(self, state):
        history = _history(state["events"], self.device.get("devices"))
        for row, event in zip(history, state["events"]):
            if (row["stage"] == "preflight" and row["decision"] == "failed"
                    and row["failure"] == "numerical_mismatch"):
                diagnostic = self._mismatch_evidence(event)
                if diagnostic:
                    row["accuracy_diagnostic"] = diagnostic
        left = int(self.spec["deadline"] - time.time())
        remaining = self.spec["trials"] - sum(e["stage"] == "preflight" for e in history)
        context = [self.spec, state["events"], state["closed"], state.get("reflected", {}),
                   state.get("diagnoses"), state.get("draft")]
        if self.spec.get("candidate_analysis"):
            context.append(state.get("candidate_diagnoses", {}))
        result = dict(context_id=json_sha(context), autonomous=bool(self.spec.get("autonomous")),
                      seconds_left=left, attempts_left=remaining, history=history,
                      pending=state["pending"]["stage"] if state["pending"] else None,
                      target_speedup=self.spec["target"], learning_complete=state["closed"],
                      lessons=bank.history(self.memory, self.scope))
        cont.status(state, self.config, result)
        return prof_lead.status(self, state, result)

    def _inspect(self, state, args):
        view = args.get("view", "status")
        if view == "status":
            return self._status(state)
        data = prof_lead.inspect(self, state, args)
        if data is not None:
            return data
        key = args.get("trial_id")
        if view in ("profile", "graph") and not key:
            raise ValueError("Capture the incumbent profile first")
        event = _event(state, key) if key else None
        if view == "model":
            return self._rpc("model")
        if view == "verification" and event and event["stage"] == "verify":
            return event["metrics"]
        if view == "source" and event and event["stage"] == "preflight":
            return dict(layers=cont.best_source(self.out, event), hypothesis=event["hypothesis"])
        if view == "failure" and event and event["decision"] in ("failed", "discard", "blocked", "rejected"):
            data = dict(result=_short(event), hypothesis=event["hypothesis"])
            if "accuracy_trace" in event["metrics"]:
                data["accuracy_trace"] = event["metrics"]["accuracy_trace"]
            return data
        if view not in ("profile", "graph"):
            raise ValueError("No such evidence, check the trial_id and view")
        stage = event["stage"]
        if stage not in ("profile", "profile-pass"):
            raise ValueError("Use the profile trial id or omit trial_id for the current graph")
        extra = {"winner": event["sha256"]} if stage == "profile-pass" else {}
        result = self._rpc("inspect", stage=stage, view=view, offset=args.get("offset", 0), **extra,
                           query=args.get("query", ""))
        if view == "graph" and result.get("items") and key not in state["reads"]:
            state["reads"].append(key)
            save(self.path, state)
        return result

    def _collect(self, state):
        pending = state["pending"]
        if not pending:
            return self._status(state)
        stop = time.monotonic() + 105
        while True:
            data = self._rpc("poll", token=pending["token"])
            if data.get("missing") and time.time() - pending.get("submitted", 0) > 90:
                data = dict(result=dict(decision="blocked", metrics=dict(reason="missing_ticket")))
            if "result" in data:
                event = _receipt(pending, data["result"], self.device["identity"]["resources"][0])
                try:
                    cont.promote(self, state, event)
                except bank.StaleParent:
                    # Preserve the measured result, but never re-submit a
                    # verification or overwrite a newer published lineage.
                    event["decision"] = "blocked"
                    event["metrics"]["reason"] = "stale_parent"
                save(self.out / (event["id"] + ".json"), event)
                state["pending"] = None
                state["events"].append(event)
                save(self.path, state)
                if self.out.name == storage.PRIVATE or event["stage"] in ("preflight", "verify"):
                    rounds.export(self.out, state)
                result = self._status(state)
                if event["stage"] in ("profile", "profile-pass"):
                    result["sampling"] = event["metrics"]
                return result
            if data.get("missing"):
                raise ValueError("No remote receipt for pending token. Do not resubmit automatically.")
            if time.monotonic() >= stop:
                return dict(self._status(state), progress=data.get("progress"))
            time.sleep(8)

    def _finish(self, state, args):
        reason, notes = args["reason"], args["lessons"]
        if not isinstance(reason, str) or not reason.strip() or not isinstance(notes, list) or len(notes) > 33:
            raise ValueError("Need a reason and at most 33 notes")
        self._check_archive(state)
        reflected = state.get("reflected", {})
        status = self._status(state)
        state["stop_reason"] = status["stop_reason"]
        relevant = set(status["lesson_ids_due"])
        if len(notes) != len(relevant):
            raise ValueError("Only provide outstanding lessons")
        if not relevant <= {n.get("trial_id") for n in notes if isinstance(n, dict)}:
            raise ValueError("Include one lesson each for failed/discard preflights and accepted/rejected verify")
        learned = bank.commit(self.memory, self.scope, state["events"], notes)
        citations = [*reflected.values(), *(row["id"] for row in learned)]
        if notes:
            # Ordinary continuous turns checkpoint one reflection immediately.
            # A deadline can race the last result and leave one note for finish.
            state.setdefault("reflected", {})[notes[0]["trial_id"]] = learned[0]["id"]
        state.update(closed=True, reason=reason, learned=citations)
        save(self.path, state)
        return self._summary(state)

    def _check_archive(self, state):
        prof_lead.verify_decisions(self, state)
        for event in state["events"]:
            if load(self.out / (event["id"] + ".json")) != event:
                raise ValueError("Changed receipt")
            if event["stage"] == "preflight":
                read_source(self.out / (event["id"] + ".py"), event["sha256"])
                if self.spec.get("autonomous") and not event.get("restore"):
                    from graph_rsi.tools import research
                    hypothesis = event["hypothesis"]
                    research.verify(self, event["parent"], event["sha256"], cont.best_source(self.out, event)[-1],
                                    hypothesis["overlap_anchor"], hypothesis["authorship"], direction=event["direction"],
                                    report=hypothesis.get("report"))

    def _summary(self, state):
        if not state["closed"] or state["pending"]:
            raise ValueError("Cannot summarize an incomplete campaign")
        status = self._status(state)
        rounds.export(self.out, state)
        save(self.out / "summary.json", status)
        if self.spec.get("candidate_analysis"):
            from graph_rsi.experiment.overlap_report import export
            export(self, state)
        return status

    def call(self, name, args):
        schema = next((item["inputSchema"] for item in self.catalog if item["name"] == name), None)
        if (not schema or not isinstance(args, dict) or set(args) - set(schema["properties"])
                or not set(schema["required"]) <= set(args)):
            raise ValueError("Unknown device operation or invalid arguments")
        with exclusive(self.out):
            state = load(self.path)
            if name == "inspect":
                return self._inspect(state, args)
            if name == "wait":
                return self._collect(state)
            current = self._status(state)
            if name in self.prof_tools:
                return prof_lead.call(self, state, name, args, current)
            action = current["next_action"]
            if current["context_id"] != args["context_id"] or action in ("closed", "wait"):
                raise ValueError("Stale context, closed task or pending job. Inspect status.")
            if action != name:
                raise ValueError(f"Expected {action}")
            if name == "reflect":
                if self.spec.get("candidate_analysis"):
                    prof_lead.verify_decisions(self, state)
                return cont.reflect(self, state, args, current)
            if name == "finish":
                return self._finish(state, args)
            prof_lead.verify_decisions(self, state)
            token = uuid4().hex
            key = f"t{len(state['events']):02d}-{token[:8]}"
            meta, candidate = cont.proposal(self.out, state, args, current, key)
            state["pending"] = dict(token=token, id=key, submitted=time.time(), **meta)
            save(self.path, state)
            request = dict(stage=meta["stage"], candidate=candidate, sha256=meta["sha256"], timeout=600,
                           config_sha256=self.device["identity"]["resources"][0], deadline=self.spec["deadline"],
                           min_gain=meta["min_gain"], parent_sha256=meta["parent"], restore=meta["restore"])
            if name == "trial" and self.spec.get("profile_candidates"):
                request.update(profile_candidate=True, candidate_memory=bool(self.spec.get("profile_memory")))
                if self.spec.get("candidate_analysis"):
                    request["diagnose_memory_veto"] = True
            if name == "profile":
                request["profile_all_ranks"] = True
                if self.spec.get("profile_memory"):
                    request["profile_memory"] = True
            if "wait_devices_s" in self.spec:
                request["wait_devices_s"] = self.spec["wait_devices_s"]
            self._rpc("start", token=token, request=request)
            if name in ("trial", "confirm"):
                rounds.export(self.out, state)
            return self._collect(state)
