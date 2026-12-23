"""Bind read-only profiling views and Agent decisions to a particular parent."""
from pathlib import Path
import re

from graph_rsi.experiment import scheduler as cont
from graph_rsi.tools.profiler import query as prof_query
from graph_rsi.experiment import source
from graph_rsi.tools.instrument import CONTEXT, STR, tool
from graph_rsi.experiment.records import load, save
from graph_rsi.tools.graph.chain import pack, unpack

VIEWS = dict(target_overlap="Per-family FSDP exposure, sites, wait and transfer in ms. Check sequence confidence",
             step_breakdown="Step trace timings, microseconds",
             communication="Communication vs compute unions, per-step and HCCL breakdown",
             timeline="Idle gaps and longest exposed intervals with neighbors",
             kernel_hardware="Hot shapes, durations, observed hardware counters and per-rank operator signals",
             rank_imbalance="Aligned per-rank step durations or an explicit evidence gap",
             fx_dependency="FSDP enqueue, wait, first consumer and movable windows",
             critical_path="FX unit-weight dependency proxy, not elapsed time",
             collective_wait="Same step and collective group matched by HCCL identity. Wait spread and recurrent slots",
             communication_path="Slowest rank on each step. Exposed HCCL during dominant-stream wait, neighbors and skew",
             allocation_pressure="FX live ranges and measured PTA allocations if available. Different units and coverage",
             memory_lifetime="FX alias, storage release and logical byte estimates")
READ = {"inspect_" + key: key for key in VIEWS}
NOTES = ("findings", "opportunities", "risks", "falsifier")
PLAN = ("direction", "source", "observation", "mechanism", "falsifier")


def catalog():
    return [
        *(tool(name, VIEWS[key], {}) for name, key in READ.items()),
        tool("inspect_wait_causes", "Rank-local evidence for delayed collectives, competing explanations and tests.", {}),
        tool("inspect_communication_windows", "Full graph opportunities for bucket, asynchronous and prefetch passes. "
             "Use query=example for a bounded exact subgraph.", dict(query=STR)),
        tool("compare_candidate_profiles", "Independent candidate sample minus its actual parent on common ranks and steps. "
             "Use the preflight or verification ID. Diagnostic only.", dict(trial_id=STR), ["trial_id"]),
        tool("inspect_upstream", "Per-member work since the preceding same-group collective, clipped device "
             "times, dominant shapes and any uniquely attributed optimizer launches.", {}),
        tool("inspect_trial_pressure", "Measured per-rank peaks, first increases vs both controls and slowest rank counts."
             " Use preflight id, or its related verification id.", dict(trial_id=STR), ["trial_id"]),
        tool("inspect_experience", "Page older same-scope Agent lessons, newest first. Treat as observations only.",
             dict(offset={"type": "integer", "minimum": 0}, query=STR)),
        tool("run_profile_analysis", "Read-only JSON query on visible rows. path, where, sort, select, limit "
             "or group_by, agg, field. No Python.", dict(script=STR), ["script"]),
        tool("compare_profiles", "Current minus preceding capture on matching steps. Not a speed verdict.", {}),
        tool("diagnose", "Record quantified diagnosis, ranked opportunities, risks and falsifier before editing.",
             dict(**CONTEXT, **{k: STR for k in NOTES}), ["context_id", *NOTES]),
        tool("draft", "Propose a new schedule layer before allocation. Replays dependencies only, no NPU.",
             dict(**CONTEXT, **{k: STR for k in PLAN}), ["context_id", *PLAN]),
        tool("inspect_draft", "Read the Agent's saved draft and dependency replay.", {}),
        tool("replay_schedule", "Test a reviewed reorder-only Pass on the active FX dependency skeleton. "
             "No tensors, no device training.", dict(**CONTEXT, source=STR), ["context_id", "source"])
    ]


def archive(path, device, digest):
    path = Path(path).resolve(strict=True)
    spec, history = load(path / "mission.json"), load(path / "campaign.json")
    old = spec["device"]
    event = cont.profile(history["events"], digest)
    if (not spec.get("continuous") or not history["closed"] or history["pending"]
            or any(old[k] != device[k] for k in ("scope", "recipe", "identity", "devices", "host", "container"))
            or not re.fullmatch("[0-9a-f]{32}", old["run"])
            or not event or event["decision"] != "ok" or not re.fullmatch(r"t\d+-[0-9a-f]{8}", event["id"])
            or load(path / (event["id"] + ".json")) != event):
        raise ValueError("需要同环境、同最优 Pass 的完整持续任务和采样回执")
    return dict(run=old["run"], event=event)


def _profiles(spec, state):
    old = spec.get("profile_archive")
    if old:
        yield "archive", old["event"], dict(archive=old["run"])
    for event in state["events"]:
        if event["stage"] in ("profile", "profile-pass") and event["decision"] == "ok":
            yield event["id"], event, {}


def _target(entry):
    _, event, extra = entry
    return dict(**extra, stage=event["stage"], winner=event["sha256"])


def status(tools, state, result):
    profiles = list(_profiles(tools.spec, state))
    if not profiles:
        return result
    key, event, _ = profiles[-1]
    reads = state.get("views", {}).get(key, [])
    diagnosis = state.get("diagnoses", {}).get(key)
    due = [name for name in (*VIEWS, "graph", "profile") if name not in reads]
    if len(profiles) > 1 and "compare" not in reads:
        due.append("compare")
    # A persistent Lead can use raw traces or Python instead of summary views.
    # _report still verifies the parent receipt and hash when a note is saved.
    # Keep the actual reads in the archive; never manufacture a read to pass a checklist.
    if getattr(tools, "persistent_lead", False):
        due = []
    result.update(analysis_id=key, analysis_parent=event["sha256"], views_due=due,
                  diagnosis=diagnosis, draft_sha256=state.get("draft", {}).get("sha256"))
    if tools.spec.get("profile_candidates"):
        result["profile_candidates"] = True
    if tools.spec.get("candidate_analysis"):
        from graph_rsi.experiment import candidate_review
        candidate_review.status(state, result)
    if key in state.get("window_sha256", {}):
        result["window_sha256"] = state["window_sha256"][key]
    if result["next_action"] in ("baseline", "trial", "inspect_graph"):
        if not diagnosis:
            result["next_action"] = "diagnose"
        elif key == "archive" and "draft" not in state:
            result["next_action"] = "draft"
    return result


def _read(tools, state, key, view):
    reads = state.setdefault("views", {}).setdefault(key, [])
    if view not in reads:
        reads.append(view)
        save(tools.path, state)


def inspect(tools, state, args):
    view = args.get("view")
    entries = list(_profiles(tools.spec, state))
    if not entries or args.get("trial_id") or view not in ("graph", "profile", "source"):
        return None
    key, event, _ = entries[-1]
    # Before the first measurement an archive can seed a draft. Once a
    # candidate advances, a default query must never expose its parent's FX.
    best = cont.winner(state["events"])
    if best and event["sha256"] != best["sha256"]:
        raise ValueError("Capture the incumbent profile first")
    if view == "source":
        if key != "archive":
            return None
        raw = source.read(tools.out / "inherited.py", event["sha256"]) if event["sha256"] else None
        return dict(layers=[x.decode() for x in unpack(raw)] if raw else [])
    result = tools._rpc("inspect", **_target(entries[-1]), view=view,
                        query=args.get("query", ""), offset=args.get("offset", 0))
    if not state["closed"] and (view == "profile" or result.get("items")):
        if view == "graph" and key not in state["reads"]:
            state["reads"].append(key)
        _read(tools, state, key, view)
    return dict(analysis_id=key, **result)


def _report(tools, state, entry):
    key, event, _ = entry
    path = tools.out / ("prof-" + key + ".json")
    hashes = state.setdefault("report_sha256", {})
    if key not in hashes:
        if state["closed"]:
            raise ValueError("No archived report")
        data = tools._rpc("analyze", **_target(entry))
        if data["metrics"] != event["metrics"] or set(data["report"]) not in (set(VIEWS), set(VIEWS) - {"target_overlap"}):
            raise ValueError("Profile and receipt differ")
        save(path, data["report"])
        hashes[key] = source.sha(path.read_bytes())
        save(tools.path, state)
    if source.sha(path.read_bytes()) != hashes[key]:
        raise ValueError("Profile summary changed")
    return load(path)


def verify_decisions(tools, state):
    """Recheck the frozen evidence behind every decision before training or sealing."""
    if tools.spec.get("candidate_analysis"):
        from graph_rsi.experiment import candidate_review
        candidate_review.verify(tools, state)
    entries = {item[0]: item for item in _profiles(tools.spec, state)}
    if "draft" in state:
        source.read(tools.out / "draft.py", state["draft"]["sha256"])
    for key, digest in state.get("window_sha256", {}).items():
        path = tools.out / ("index-" + key + ".json")
        if key not in entries or path.is_symlink() or source.sha(path.read_bytes()) != digest:
            raise ValueError("Changed window index")
    for event in state["events"]:
        label = "candidate-" + event["id"]
        if label in state.get("report_sha256", {}):
            path = tools.out / ("prof-" + label + ".json")
            if path.is_symlink() or source.sha(path.read_bytes()) != state["report_sha256"][label]:
                raise ValueError("Changed candidate profile")
    for key, note in state.get("diagnoses", {}).items():
        if (key not in entries or note["parent"] != entries[key][1]["sha256"]
                or note["report_sha256"] != state.get("report_sha256", {}).get(key)
                or load(tools.out / ("diagnosis-" + key + ".json")) != note):
            raise ValueError("Changed diagnosis")
        _report(tools, state, entries[key])


def _preflight(tools, state, key):
    def get(stage, match):
        event = next((e for e in state["events"] if e["stage"] == stage and match(e)), None)
        if event and load(tools.out / (event["id"] + ".json")) != event:
            raise ValueError("Changed trial receipt")
        return event
    event = get("verify", lambda e: e["id"] == key)
    trial = get("preflight", lambda e: e["sha256"] == event["sha256"] if event else e["id"] == key)
    if not trial or trial.get("restore"):
        raise ValueError("Expected a candidate preflight or verification ID")
    return trial


def compare_candidate(tools, state, key):
    """Pair with the actual in-run parent, even after that parent has changed."""
    from graph_rsi.tools.profiler.cause import compare, explain
    trial = _preflight(tools, state, key)
    sample = trial["metrics"].get("candidate_profile", {})
    ids = dict(trial_id=trial["id"], candidate=trial["sha256"], parent=trial["parent"])
    if not sample.get("available"):
        return dict(**ids, available=False, reason=sample.get("reason", "candidate_not_sampled"))
    if (not tools.spec.get("profile_candidates") or sample["sha256"] != ids["candidate"]
            or sample["parent_sha256"] != ids["parent"]
            or sample["profile_memory"] is not bool(tools.spec.get("profile_memory"))):
        raise ValueError("Mismatched candidate profile binding")
    reference = next((it for it in _profiles(tools.spec, state)
                      if it[0] != "archive" and it[1]["sha256"] == ids["parent"]), None)
    if not reference or state["events"].index(reference[1]) >= state["events"].index(trial):
        raise ValueError("Missing in-run parent profile")
    if load(tools.out / (reference[0] + ".json")) != reference[1]:
        raise ValueError("Parent receipt changed")
    before = _report(tools, state, reference)
    label = "candidate-" + trial["id"]
    event = dict(stage="profile-pass", sha256=trial["sha256"], metrics=sample["metrics"])
    after = _report(tools, state, (label, event, dict(candidate_profile=True)))
    cross = compare(before, after)
    return dict(**ids, reference_id=reference[0], current_id=label,
                available=cross["available"], diagnostic_only=True, profile_memory=sample["profile_memory"],
                cross_rank=cross, causes=explain(after), rank_zero=prof_query.compare(after, before),
                fx_before=before.get("fx_dependency", {}).get("by_type"),
                fx_after=after.get("fx_dependency", {}).get("by_type"))


def _windows(tools, state, entry, report, query):
    from graph_rsi.tools.graph import window_index
    key = entry[0]
    if key == "archive":
        return dict(available=False, reason="need_live_parent_profile")
    hashes = state.setdefault("window_sha256", {})
    path = tools.out / ("index-" + key + ".json")
    digest = state["report_sha256"][key]
    if key not in hashes:
        if state["closed"]:
            return dict(available=False, reason="index_not_archived")
        data = tools._rpc("window_index", **_target(entry), **({"autonomous": True} if tools.spec.get("autonomous") else {}))
        if data.get("available") is not True:
            return data
        fx = report["fx_dependency"]
        if (len(data["rows"]) != fx.get("nodes") or any(
                data["rows"][x["launch"]]["name"] != x["name"] for x in fx.get("examples", []))):
            raise ValueError("Window index and current FX dump differ")
        save(path, dict(**data, profile=key, parent=entry[1]["sha256"], report=digest))
        hashes[key] = source.sha(path.read_bytes())
        save(tools.path, state)
    index = window_index.fetch(tools.out, dict(analysis_id=key, analysis_parent=entry[1]["sha256"],
                                               diagnosis=dict(report_sha256=digest), window_sha256=hashes[key]))
    if not index:
        raise ValueError("Missing previously indexed graph")
    result = dict(available=True, analysis_id=key, report_sha256=digest, window_sha256=hashes[key],
                  nodes=len(index["rows"]), sites=len(index["sites"]),
                  groups=index["summary"][:64], total_groups=len(index["summary"]),
                  collective_windows=window_index.collective_windows(index),
                  capabilities=index["capabilities"])
    from graph_rsi.tools.graph import opportunities
    from graph_rsi.tools import research
    free = tools.spec.get("autonomous", False)
    result["overlap_opportunities"] = research.overview(index) if free else opportunities.build(index)
    if query:
        result["window"] = (window_index.neighborhood(index, query, any_node=free)
                            or window_index.operator_window(index, query))
    return result


def _validate(args, keys):
    if not all(isinstance(args[k], str) and 0 < len(args[k].strip()) <= 2400 for k in keys):
        raise ValueError("Write a short, nonempty explanation for each field")


def call(tools, state, name, args, current):
    if not state["pending"] and name in ("inspect_candidate_evidence", "diagnose_candidate",
                                         "inspect_candidate_diagnosis") and tools.spec.get("candidate_analysis"):
        from graph_rsi.experiment import candidate_review
        return candidate_review.call(tools, state, name, args, current)
    if not state["pending"] and name == "compare_candidate_profiles":
        return compare_candidate(tools, state, args["trial_id"])
    if not state["pending"] and name == "inspect_experience":
        from graph_rsi.memory.experience import search
        return search(tools.memory, tools.scope, args.get("query", ""), args.get("offset", 0))
    if not state["pending"] and name == "inspect_trial_pressure":
        event = next((e for e in state["events"] if e["id"] == args["trial_id"]), None)
        if event and event["stage"] == "verify":
            event = next((e for e in state["events"] if e["stage"] == "preflight"
                          and e["sha256"] == event["sha256"]), None)
        if not event or event["stage"] != "preflight" or load(tools.out / (event["id"] + ".json")) != event:
            raise ValueError("Need an intact preflight receipt")
        return dict(trial_id=event["id"], parent=event["parent"], sha256=event["sha256"],
                    **event["metrics"].get("pressure", dict(available=False, reason="no_measured_steps")))
    entries = list(_profiles(tools.spec, state))
    if not entries or state["pending"]:
        raise ValueError("Capture a profile first. Only wait while pending.")
    entry = entries[-1]
    key = entry[0]
    if name == "inspect_draft":
        plan = state.get("draft")
        if not plan:
            raise ValueError("No draft yet")
        return dict(**plan, source=source.read(tools.out / "draft.py", plan["sha256"]).decode())
    report = _report(tools, state, entry)
    if name == "inspect_wait_causes":
        from graph_rsi.tools.profiler.cause import explain
        return dict(analysis_id=key, **explain(report))
    if name == "inspect_communication_windows":
        return _windows(tools, state, entry, report, args.get("query"))
    if name == "inspect_upstream":
        data = report.get("communication_path", {}).get("upstream")
        return dict(analysis_id=key, **(data or dict(available=False, reason="no_upstream_evidence")))
    if name in READ:
        if not state["closed"]:
            _read(tools, state, key, READ[name])
        data = report.get(READ[name], dict(available=False, reason="legacy_capture"))
        if name == "inspect_communication_path" and "upstream" in data:
            data = dict(data, upstream=dict(available=data["upstream"]["available"], tool="inspect_upstream"))
        return dict(analysis_id=key, **data)
    if name == "run_profile_analysis":
        return prof_query.run(report, args["script"])
    if name == "compare_profiles":
        if len(entries) < 2:
            return dict(available=False, reason="no_reference")
        from graph_rsi.tools.profiler.cause import compare
        reference = _report(tools, state, entries[-2])
        result = dict(prof_query.compare(report, reference), cross_rank=compare(reference, report))
        result["available"] = result["available"] or result["cross_rank"]["available"]
        if not state["closed"]:
            _read(tools, state, key, "compare")
        return dict(current_id=key, reference_id=entries[-2][0], **result)
    action = current["next_action"]
    if args["context_id"] != current["context_id"] or (
            name != action and not (name == "replay_schedule" and action in ("trial", "draft"))):
        raise ValueError("Check next_action and context_id")
    if name == "diagnose":
        if current["views_due"]:
            raise ValueError("Read the outstanding views first: " + ", ".join(current["views_due"]))
        _validate(args, NOTES)
        note = dict(parent=current["analysis_parent"], report_sha256=state["report_sha256"][key],
                    **{k: args[k] for k in NOTES})
        state.setdefault("diagnoses", {})[key] = note
        save(tools.out / ("diagnosis-" + key + ".json"), note)
    else:
        raw = pack([args["source"]])
        if name == "draft":
            _validate(args, set(PLAN) - {"source"})
            if not re.fullmatch("[a-z][a-z0-9_]{1,47}", args["direction"]):
                raise ValueError("Use a short lower-case direction")
        extra = {}
        if tools.spec.get("autonomous"):
            from graph_rsi.tools.graph.review import review_authored
            review_authored(raw)
            extra["target_node"] = args["target_node"]
        replay = tools._rpc("replay", **_target(entry), source=raw.decode(), **extra)
        if (name == "replay_schedule" or replay.get("available") is not True
                or replay.get("valid") is not True):
            return dict(next_action=action, replay=replay, context_id=current["context_id"])
        (tools.out / "draft.py").write_bytes(raw)
        state["draft"] = dict(sha256=source.sha(raw), replay=replay,
                              **{k: args[k] for k in PLAN if k != "source"})
    save(tools.path, state)
    return tools._status(state)
