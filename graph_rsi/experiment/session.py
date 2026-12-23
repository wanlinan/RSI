"""Agent-facing DSV4.1 actions. There is no Pass generator or policy search here."""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from graph_rsi.experiment import profiling as prof_lead, scheduler as cont
from graph_rsi.memory import experience as npu_memory
from graph_rsi.backends.npu import transport as npu_transport
from graph_rsi.experiment import source
from graph_rsi.tools.instrument import Tools, STR, tool, CONTEXT
from graph_rsi.experiment.records import load, save
from graph_rsi.tools.graph.review import review


def prepare(args, out):
    if args.hp or args.workload_py or args.prof:
        raise ValueError("设备模式使用固定的 DSV4.1 训练任务，不接受本机 HP、负载或采样")
    if not args.recipe or not args.devices or not args.container or out.exists():
        raise ValueError("需要 --container、--recipe、--devices 和未使用过的输出目录")
    config = cont.options(args) if args.continuous else None
    budget = (43200 if config else 3600) if args.budget_s is None else args.budget_s
    trials = (100 if config else 5) if args.max_trials is None else args.max_trials
    limit = 100 if config else 32
    goal = 1.02 if args.target_speedup is None else args.target_speedup
    if not 1 <= trials <= limit or not 1 < goal <= 100 or not 1 <= budget <= 86400:
        raise ValueError(f"预算上限 24 小时，候选数在 1 至 {limit} 之间，加速比大于 1")
    seed = source.read(args.seed_pass) if args.seed_pass else None
    if seed:
        review(seed)
    wait = args.wait_devices_s if args.wait_devices_s is not None else 0
    if not 0 <= wait <= budget:
        raise ValueError("等待设备的时间不得超过总预算")
    if config and args.measured_trials is not None:
        if not 1 <= args.measured_trials <= trials:
            raise ValueError("实测目标须在 1 和最大提交次数之间")
        config["measured_trials"] = args.measured_trials
    binding = dict(defer_idle=bool(wait or args.profile_run))
    if getattr(args, "executor", None) == "local":
        binding["executor"] = "local"
    device = npu_transport.bind(args.recipe, args.devices, args.npu, args.container, **binding)
    memory = args.memory.resolve() if args.memory else out.parent / "device-memory"
    npu_memory.history(memory, device["scope"])
    spec = dict(device=device, deadline=int(time.time()) + budget, trials=trials, target=goal,
                seed=source.sha(seed) if seed else None, memory=str(memory))
    if config:
        inherited = cont.bootstrap(spec, args.inherit_run, config)
        spec["continuous"] = config
        if wait:
            spec["wait_devices_s"] = wait
        if args.profile_memory:
            spec["profile_memory"] = True
        if getattr(args, "profile_candidates", False):
            spec["profile_candidates"] = True
            if getattr(args, "candidate_analysis", False):
                spec["candidate_analysis"] = True
        if getattr(args, "autonomous", False):
            if not spec.get("candidate_analysis") or args.profile_run:
                raise ValueError("自主模式需要当前父版实测及逐轮采样")
            if inherited:
                from graph_rsi.tools.research import check_parent
                check_parent(inherited)
            spec["autonomous"] = True
        if args.profile_run or args.analyze_prof or args.profile_memory or spec.get("profile_candidates"):
            spec["analyze_prof"] = True
        if args.profile_run:
            spec["profile_archive"] = prof_lead.archive(args.profile_run, device, config["inherited"])
    out.mkdir(parents=True)
    if config and inherited:
        (out / "inherited.py").write_bytes(inherited)
    if seed:
        (out / "seed.py").write_bytes(seed)
    save(out / "mission.json", spec)
    save(out / "campaign.json", dict(events=[], pending=None, closed=False, reads=[]))
    return out, spec


FIELDS = ("observation", "mechanism", "falsifier")
TOOLS = [
    tool("inspect", "Status, full rank-zero FX graph (filter by query), kernel CSV stats, pinned DSA model "
         "excerpt, original seed, previous source, failure or verification. Use trial_id to choose a prior trial.",
         dict(view=dict(type="string", enum=["status", "graph", "profile", "model", "seed", "source",
                                             "failure", "verification"]), query=STR, trial_id=STR,
              offset=dict(type="integer", minimum=0))),
    tool("baseline", "Measure the unmodified DSV4.1 graph on the allocated eight NPUs.", CONTEXT, ["context_id"]),
    tool("profile", "Capture a separate 10-step training profile. Omit trial_id for original. "
         "After acceptance pass the successful preflight trial_id to profile the winner once.",
         dict(**CONTEXT, trial_id=STR), ["context_id"]),
    tool("trial", "Submit a complete new rewrite(gm), or try the supplied seed unchanged. "
         "Hypothesis must refer to the current profile, graph, and previous result.",
         dict(**CONTEXT, mode=dict(type="string", enum=["seed", "new"]), source=STR,
              **{k: STR for k in FIELDS}), ["context_id", "mode", *FIELDS]),
    tool("confirm", "Select one keep preflight trial_id for two independent ABBA windows. Slow. "
         "Call wait while pending. Never confirm the same bytes twice.",
         dict(**CONTEXT, trial_id=STR), ["context_id", "trial_id"]),
    tool("wait", "Collect the current job, waiting up to 105 seconds. Repeat while pending. Never relaunch.", {}),
    tool("finish", "Record evidence-backed lessons in Chinese and close. Each entry must have "
         "trial_id, trigger, mechanism, claim, limits. Only failed/discard preflight or accepted/rejected verify IDs.",
         dict(**CONTEXT, reason=STR, lessons=dict(type="array", items=dict(type="object"))),
         ["context_id", "reason", "lessons"]),
]


def _continuous_tools():
    from copy import deepcopy
    tools = deepcopy(TOOLS)
    by_name = {item["name"]: item for item in tools}
    schema = by_name["trial"]["inputSchema"]
    schema["properties"]["mode"]["enum"] = ["new"]
    schema["properties"]["direction"] = STR
    schema["properties"]["overlap_anchor"] = STR
    schema["properties"]["operator_anchor"] = STR
    schema["properties"]["overlap_purpose"] = STR
    schema["required"].extend(["direction", "source"])
    by_name["trial"]["description"] = "Append ONE new layer to current best. Stable direction label [a-z][a-z0-9_]{1,47}."
    by_name["profile"]["description"] = "Capture current best profile and post-transform graph. Omit trial_id."
    by_name["inspect"]["description"] += " Graph and profile default to CURRENT BEST. Source returns layer list."
    tools.append(tool("restore", "Remeasure the historical champion against original.", CONTEXT, ["context_id"]))
    by_name["finish"]["description"] = (
        "Only on next_action finish. Supply reason, lessons=[] unless lesson_ids_due remains. "
        "Each lesson has trial_id, trigger, mechanism, claim, limits. Include failed/discard verification if due.")
    note = by_name["finish"]["inputSchema"]["properties"]["lessons"]
    tools.append(tool("reflect", "Write one lesson for first lesson_ids_due, using the finish format.",
                      dict(**CONTEXT, lessons=note), ["context_id", "lessons"]))
    return tools


def _hash(data):
    return source.sha(json.dumps(data, sort_keys=True, allow_nan=False).encode())


@contextmanager
def _exclusive(out, filename=".npu.lock"):
    # Released by the OS even if the CLI dies in a long poll.
    with (out / filename).open("a+b") as handle:
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise ValueError("Another process is handling this campaign") from exc
        yield


def _receipt(pending, result, config):
    from graph_rsi.backends.npu.verify import WINDOWS, valid_timing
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
            windows = data["windows"]
            valid = (data["status"] == "accepted" and data["config_sha256"] == config
                     and data["pass_sha256"] == pending["sha256"] and data["gate"] >= pending.get("min_gain", 0.02)
                     and ("parent" not in pending or (data["parent_sha256"] == pending["parent"]
                         and data["min_gain"] == pending["min_gain"] and data["cumulative_gain"] > 0))
                     and data["gain"] == min(w["gain"] for w in windows)
                     and len(windows) == len(WINDOWS)
                     and ("performance_metric" not in data or "parent" in pending)
                     and valid_timing(data)
                     and all(tuple(w["runs"]) == names and w["accepted"] is True and not w["reasons"]
                             and data["gate"] < w["gain"] < 1
                             for w, names in zip(windows, WINDOWS)))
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


def _short(event):
    metrics = event["metrics"]
    row = {key: event[key] for key in ("id", "stage", "decision", "sha256")}
    row.update({k: metrics[k] for k in ("step_ms", "total_ms", "tokens_per_s", "gain", "memory", "max_error", "reason",
                                        "hits", "layer_hits", "cumulative_gain", "performance_metric", "mismatch", "errors",
                                        "pass_lines", "peak_allocated_mib", "peak_reserved_mib")
                if k in metrics})
    if "candidate_profile" in metrics:
        sample = metrics["candidate_profile"]
        row["candidate_profile"] = {k: sample[k] for k in ("available", "reason", "profile_memory") if k in sample}
    if "windows" in metrics:
        row["windows"] = [{k: w[k] for k in ("gain", "throughput_gain", "total_gain", "accepted", "reasons")}
                          for w in metrics["windows"]]
    row["failure"] = row.get("reason")
    return row


def _next(state, left, remaining, goal):
    if state["closed"]:
        return "closed"
    if state["pending"]:
        return "wait"
    events = state["events"]
    if left <= 0 or any(e["decision"] == "blocked" for e in events):
        return "finish"
    for name in ("baseline", "profile"):
        found = [e for e in events if e["stage"] == name]
        if not found:
            return name
        if found[0]["decision"] != "ok":
            return "finish"
    if "graph" not in state["reads"]:
        return "inspect_graph"
    confirmed = [e for e in events if e["stage"] == "verify"]
    if any(e["decision"] == "accepted" and 1 / (1 - e["metrics"]["gain"]) >= goal for e in confirmed):
        if not any(e["stage"] == "profile-pass" for e in events):
            return "profile_winner_or_finish"
        return "finish"
    checked = {e["sha256"] for e in confirmed}
    keep = any(e["decision"] == "keep" and e["sha256"] not in checked for e in events)
    if confirmed and not keep and not remaining and any(e["decision"] == "accepted" for e in confirmed):
        return "profile_winner_or_finish" if not any(e["stage"] == "profile-pass" for e in events) else "finish"
    if remaining:
        return "trial_or_confirm" if keep else "trial"
    return "confirm" if keep else "finish"


class DeviceTools(Tools):
    catalog = TOOLS

    def __init__(self, out, *, persistent_lead=False):
        self.persistent_lead = persistent_lead
        self.out = out
        self.spec = load(out / "mission.json")
        self.device = self.spec["device"]
        self.scope = self.device["scope"]
        self.memory = Path(self.spec["memory"])
        self.path = out / "campaign.json"
        self.config = self.spec.get("continuous")
        if self.config:
            self.catalog = _continuous_tools()
        self.prof_tools = set()
        if self.spec.get("analyze_prof"):
            extra = prof_lead.catalog()
            if self.spec.get("candidate_analysis"):
                from graph_rsi.experiment import candidate_review
                extra.extend(candidate_review.catalog())
                trial = next(item for item in self.catalog if item["name"] == "trial")
                trial["inputSchema"]["properties"]["revision_of"] = STR
                if self.spec.get("autonomous"):
                    trial["inputSchema"]["properties"]["authorship"] = STR
                    trial["inputSchema"]["required"].extend(["authorship", "overlap_anchor", "overlap_purpose"])
                    replay = next(t for t in extra if t["name"] == "replay_schedule")
                    replay["inputSchema"]["properties"]["target_node"] = STR
                    replay["inputSchema"]["required"].append("target_node")
            self.catalog.extend(extra)
            self.prof_tools.update(x["name"] for x in extra)

    def _rpc(self, action, **data):
        if action == "start" and self.persistent_lead and self.device.get("executor") == "local":
            from graph_rsi.backends.npu.paired_preflight import eligible
            if eligible(data["request"]):
                data["paired"] = True
        return npu_transport.rpc(self.device, action, **data)

    def _status(self, state):
        history = [_short(e) for e in state["events"]]
        left = int(self.spec["deadline"] - time.time())
        remaining = self.spec["trials"] - sum(e["stage"] == "preflight" for e in history)
        context = [self.spec, state["events"], state["closed"]]
        if self.config:
            context.append(state.get("reflected", {}))
        if self.prof_tools:
            context.extend([state.get("diagnoses"), state.get("draft")])
            if self.spec.get("candidate_analysis"):
                context.append(state.get("candidate_diagnoses", {}))
        result = dict(context_id=_hash(context), autonomous=bool(self.spec.get("autonomous")),
                    seconds_left=left,
                    attempts_left=remaining,
                    history=history, pending=state["pending"]["stage"] if state["pending"] else None,
                    target_speedup=self.spec["target"], seed_sha256=self.spec["seed"],
                    learning_complete=state["closed"], lessons=npu_memory.history(self.memory, self.scope))

        if self.config:
            cont.status(state, self.config, result)
            if self.prof_tools:
                return prof_lead.status(self, state, result)
        else:
            result["next_action"] = _next(state, left, remaining, self.spec["target"])
            result["target_confirmed"] = any(
                e["stage"] == "verify" and e["decision"] == "accepted"
                and 1 / (1 - e["gain"]) >= self.spec["target"] for e in history)
        return result

    def _inspect(self, state, args):
        view = args.get("view", "status")
        if view == "status":
            return self._status(state)
        if self.prof_tools:
            data = prof_lead.inspect(self, state, args)
            if data is not None:
                return data
        key = args.get("trial_id")
        if self.config and view in ("profile", "graph") and not key:
            key = self._status(state)["profile_id"]
            if not key:
                raise ValueError("Capture the incumbent profile first")
        event = _event(state, key) if key else None
        if view == "model":
            return self._rpc("model")
        if view == "seed" and self.spec["seed"]:
            return {"source": source.read(self.out / "seed.py", self.spec["seed"]).decode("utf-8-sig")}
        if view == "verification" and event and event["stage"] == "verify":
            return event["metrics"]
        if view == "source" and event and event["stage"] == "preflight":
            if self.config:
                return dict(layers=cont.best_source(self.out, event), hypothesis=event["hypothesis"])
            return dict(source=source.read(self.out / (key + ".py"), event["sha256"]).decode("utf-8-sig"),
                        hypothesis=event["hypothesis"])
        if view == "failure" and event and event["decision"] in ("failed", "discard", "blocked", "rejected"):
            data = dict(result=_short(event), hypothesis=event["hypothesis"])
            if "accuracy_trace" in event["metrics"]:
                data["accuracy_trace"] = event["metrics"]["accuracy_trace"]
            return data
        if view not in ("profile", "graph"):
            raise ValueError("No such evidence, check the trial_id and view")
        stage = event["stage"] if event else "profile"
        if stage not in ("profile", "profile-pass") or (not self.config and view == "graph" and stage != "profile"):
            raise ValueError("Use the profile trial id or omit trial_id for original graph")
        extra = {"winner": event["sha256"]} if self.config and stage == "profile-pass" else {}
        result = self._rpc("inspect", stage=stage, view=view, offset=args.get("offset", 0), **extra,
                           query=args.get("query", ""))
        read_key = key if self.config else "graph"
        if view == "graph" and result.get("items") and read_key not in state["reads"]:
            state["reads"].append(read_key)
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
                if self.config:
                    from graph_rsi.memory.best import StaleParent
                    try:
                        cont.promote(self, state, event)
                    except StaleParent:
                        # Preserve the measured result, but never re-submit a
                        # verification or overwrite a newer published lineage.
                        event["decision"] = "blocked"
                        event["metrics"]["reason"] = "stale_parent"
                save(self.out / (event["id"] + ".json"), event)
                state["pending"] = None
                state["events"].append(event)
                save(self.path, state)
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
        relevant = self._check_archive(state)
        reflected = state.get("reflected", {})
        if self.config:
            status = self._status(state)
            state["stop_reason"] = status["stop_reason"]
            relevant = set(status["lesson_ids_due"])
            if len(notes) != len(relevant):
                raise ValueError("Only provide outstanding lessons")
        if not relevant <= {n.get("trial_id") for n in notes if isinstance(n, dict)}:
            raise ValueError("Include one lesson each for failed/discard preflights and accepted/rejected verify")
        learned = npu_memory.commit(self.memory, self.scope, state["events"], notes)
        citations = [*reflected.values(), *(row["id"] for row in learned)]
        if self.config and notes:
            # Ordinary continuous turns checkpoint one reflection immediately.
            # A deadline can race the last result and leave one note for finish.
            state.setdefault("reflected", {})[notes[0]["trial_id"]] = learned[0]["id"]
        state.update(closed=True, reason=reason, learned=citations)
        save(self.path, state)
        return self._summary(state)

    def _check_archive(self, state):
        if self.prof_tools:
            prof_lead.verify_decisions(self, state)
        relevant = set()
        for event in state["events"]:
            if load(self.out / (event["id"] + ".json")) != event:
                raise ValueError("Changed receipt")
            if event["stage"] == "preflight":
                source.read(self.out / (event["id"] + ".py"), event["sha256"])
                if self.spec.get("autonomous") and not event.get("restore"):
                    from graph_rsi.tools import research
                    hypothesis = event["hypothesis"]
                    research.verify(self, event["parent"], event["sha256"], cont.best_source(self.out, event)[-1],
                                    hypothesis["overlap_anchor"], hypothesis["authorship"])
                if event["decision"] in ("failed", "discard"):
                    relevant.add(event["id"])
            if event["stage"] == "verify" and event["decision"] in ("accepted", "rejected"):
                relevant.add(event["id"])
        return relevant

    def _summary(self, state):
        if not state["closed"] or state["pending"]:
            raise ValueError("Cannot summarize an incomplete campaign")
        status = self._status(state)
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
        with _exclusive(self.out):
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
            if self.config:
                if action != name:
                    raise ValueError(f"Expected {action}")
                if name == "reflect":
                    if self.spec.get("candidate_analysis"):
                        prof_lead.verify_decisions(self, state)
                    return cont.reflect(self, state, args, current)
                if name != "finish":
                    if self.prof_tools:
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
                    if self.prof_tools and name == "profile":
                        request["profile_all_ranks"] = True
                        if self.spec.get("profile_memory"):
                            request["profile_memory"] = True
                    if "wait_devices_s" in self.spec:
                        request["wait_devices_s"] = self.spec["wait_devices_s"]
                    self._rpc("start", token=token, request=request)
                    return self._collect(state)
            if name == "finish":
                return self._finish(state, args)
            permitted = {"baseline": ["baseline"], "profile": ["profile"], "trial": ["trial"],
                         "trial_or_confirm": ["trial", "confirm"], "confirm": ["confirm"],
                         "profile_winner_or_finish": ["profile"]}
            if name not in permitted.get(action, []):
                raise ValueError(f"Expected {action}")
            digest, candidate, hypothesis = "", "", {}
            stage = name
            if name == "trial":
                if not all(isinstance(args[k], str) and 0 < len(args[k].strip()) <= 1200 for k in FIELDS):
                    raise ValueError("Explain observation, mechanism and falsifier")
                hypothesis = {k: args[k] for k in FIELDS}
                if args["mode"] == "seed" and self.spec["seed"] and not args.get("source"):
                    raw = source.read(self.out / "seed.py", self.spec["seed"])
                elif args["mode"] == "new" and isinstance(args.get("source"), str):
                    raw = args["source"].encode("utf8")
                else:
                    raise ValueError("Use seed without source or new with complete source")
                review(raw)
                candidate, digest, stage = raw.decode("utf8"), source.sha(raw), "preflight"
                if any(e["sha256"] == digest for e in state["events"]):
                    raise ValueError("Duplicate Pass. Change your hypothesis and implementation.")
            elif name == "confirm" or action == "profile_winner_or_finish":
                parent = _event(state, args.get("trial_id"))
                if parent["stage"] != "preflight" or parent["decision"] != "keep":
                    raise ValueError("Need a keep preflight ID")
                digest = parent["sha256"]
                stage = "verify" if name == "confirm" else "profile-pass"
                if stage == "verify" and any(e["stage"] == stage and e["sha256"] == digest for e in state["events"]):
                    raise ValueError("This Pass has already been verified. Submit an improved implementation.")
                if stage == "profile-pass" and not any(
                        e["decision"] == "accepted" and e["sha256"] == digest for e in state["events"]):
                    raise ValueError("Wrong Pass")
            elif args.get("trial_id"):
                raise ValueError("Original profile does not take a trial_id")
            token = uuid4().hex
            key = f"t{len(state['events']):02d}-{token[:8]}"
            if candidate:
                (self.out / (key + ".py")).write_bytes(raw)
            state["pending"] = dict(token=token, id=key, stage=stage, sha256=digest, hypothesis=hypothesis,
                                    submitted=time.time())
            save(self.path, state)
            request = dict(stage=stage, candidate=candidate, sha256=digest, timeout=600, separate_windows=True,
                           config_sha256=self.device["identity"]["resources"][0], deadline=self.spec["deadline"])
            self._rpc("start", token=token, request=request)
            return self._collect(state)


if __name__ == "__main__":
    import sys
    from graph_rsi.tools.instrument import serve
    if len(sys.argv) != 3 or sys.argv[2] != "--trust-python":
        raise SystemExit("Need a bound campaign and --trust-python")
    serve(DeviceTools(Path(sys.argv[1]).resolve(strict=True)))
