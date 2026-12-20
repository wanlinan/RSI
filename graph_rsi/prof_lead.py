"""Bind read-only profiling views and Agent decisions to a particular parent."""
from pathlib import Path
import re

from . import npu_continuous as cont, prof_query
from .infra import source
from .instrument import CONTEXT, STR, tool
from .loop import load, save
from .npu_chain import pack, unpack

VIEWS = dict(step_breakdown="Step trace timings, microseconds",
             communication="Communication vs compute unions, per-step and HCCL breakdown",
             timeline="Idle gaps and longest exposed intervals with neighbors",
             kernel_hardware="Hot shapes, durations and observed hardware counters",
             rank_imbalance="Aligned per-rank step durations or an explicit evidence gap",
             fx_dependency="FSDP enqueue, wait, first consumer and movable windows",
             critical_path="FX unit-weight dependency proxy, not elapsed time",
             memory_lifetime="FX alias, storage release and logical byte estimates")
READ = {"inspect_" + key: key for key in VIEWS}
NOTES = ("findings", "opportunities", "risks", "falsifier")
PLAN = ("direction", "source", "observation", "mechanism", "falsifier")


def catalog():
    return [
        *(tool(name, VIEWS[key], {}) for name, key in READ.items()),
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
    result.update(analysis_id=key, analysis_parent=event["sha256"], views_due=due,
                  diagnosis=diagnosis, draft_sha256=state.get("draft", {}).get("sha256"))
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
        if data["metrics"] != event["metrics"] or set(data["report"]) != set(VIEWS):
            raise ValueError("Profile and receipt differ")
        save(path, data["report"])
        hashes[key] = source.sha(path.read_bytes())
        save(tools.path, state)
    if source.sha(path.read_bytes()) != hashes[key]:
        raise ValueError("Profile summary changed")
    return load(path)


def verify_decisions(tools, state):
    """Recheck the frozen evidence behind every decision before training or sealing."""
    entries = {item[0]: item for item in _profiles(tools.spec, state)}
    if "draft" in state:
        source.read(tools.out / "draft.py", state["draft"]["sha256"])
    for key, note in state.get("diagnoses", {}).items():
        if (key not in entries or note["parent"] != entries[key][1]["sha256"]
                or note["report_sha256"] != state.get("report_sha256", {}).get(key)
                or load(tools.out / ("diagnosis-" + key + ".json")) != note):
            raise ValueError("Changed diagnosis")
        _report(tools, state, entries[key])


def _validate(args, keys):
    if not all(isinstance(args[k], str) and 0 < len(args[k].strip()) <= 2400 for k in keys):
        raise ValueError("Write a short, nonempty explanation for each field")


def call(tools, state, name, args, current):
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
    if name in READ:
        if not state["closed"]:
            _read(tools, state, key, READ[name])
        return dict(analysis_id=key, **report[READ[name]])
    if name == "run_profile_analysis":
        return prof_query.run(report, args["script"])
    if name == "compare_profiles":
        if len(entries) < 2:
            return dict(available=False, reason="no_reference")
        result = prof_query.compare(report, _report(tools, state, entries[-2]))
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
        replay = tools._rpc("replay", **_target(entry), source=raw.decode())
        if (name == "replay_schedule" or replay.get("available") is not True
                or replay.get("valid") is not True):
            return dict(next_action=action, replay=replay, context_id=current["context_id"])
        (tools.out / "draft.py").write_bytes(raw)
        state["draft"] = dict(sha256=source.sha(raw), replay=replay,
                              **{k: args[k] for k in PLAN if k != "source"})
    save(tools.path, state)
    return tools._status(state)
