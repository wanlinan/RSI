"""Durable, per-preflight profiler decisions. Never changes the acceptance gate."""
from graph_rsi.experiment import source
from graph_rsi.tools.instrument import CONTEXT, STR, tool
from graph_rsi.experiment.records import load, save
from graph_rsi.experiment import profiling as prof_lead
from graph_rsi.experiment import candidate_evidence
from graph_rsi.tools.graph import overlap

FIELDS = ("findings", "bottleneck_shift", "degradation", "counterevidence", "next_test", "falsifier")
OPTIONS = ("refine", "pivot", "promote", "insufficient")


def catalog():
    fields = dict(**CONTEXT, trial_id=STR, recommendation=dict(type="string", enum=list(OPTIONS)),
                  **dict.fromkeys(FIELDS, STR))
    return [
        tool("inspect_candidate_evidence", "Read paired profiles and unprofiled timing before diagnosis.",
             dict(trial_id=STR), ["trial_id"]),
        tool("diagnose_candidate", "Explain bottleneck migration, costs, alternatives and the next experiment.",
             fields, list(fields)),
        tool("inspect_candidate_diagnosis", "Read the recorded, evidence-bound Profiler decision.",
             dict(trial_id=STR), ["trial_id"]),
    ]


def status(state, result):
    notes = state.get("candidate_diagnoses", {})
    trials = [e["id"] for e in state["events"] if e["stage"] == "preflight" and not e.get("restore")]
    result.update(candidate_analysis=True, candidate_analyses=[notes[k] for k in trials if k in notes])
    if result["next_action"] not in ("wait", "finish", "closed"):
        due = next((k for k in trials if k not in notes), None)
        if due:
            result.update(next_action="diagnose_candidate", candidate_due=due)


def options(doc):
    if not doc["available"]:
        return ("insufficient",)
    if (doc.get("timed", {}).get("candidate", {}).get("reason") == "memory_limit"
            or (doc.get("decision") != "keep" and overlap.saturated_only(doc.get("target_comparison", {})))):
        return ("pivot", "insufficient")
    return (("promote", "pivot", "insufficient") if doc["decision"] == "keep"
            else ("refine", "pivot", "insufficient"))


def _path(tools, key, name="evidence"):
    return tools.out / f"candidate-{name}-{key}.json"


def _document(tools, state, trial):
    key = trial["id"]
    path = _path(tools, key)
    digest = state.get("candidate_reads", {}).get(key)
    if not digest or path.is_symlink() or source.sha(path.read_bytes()) != digest:
        raise ValueError("Read intact candidate evidence first")
    doc = load(path)
    if (doc["trial_id"] != key or doc["candidate"] != trial["sha256"] or doc["parent"] != trial["parent"]
            or doc["decision"] != trial["decision"]):
        raise ValueError("Wrong candidate evidence")
    for label, expected in doc["report_hashes"].items():
        if label not in (doc["reference_id"], doc["current_id"]) or expected != state["report_sha256"][label]:
            raise ValueError("Wrong profile binding")
        path = tools.out / ("prof-" + label + ".json")
        if path.is_symlink() or source.sha(path.read_bytes()) != expected:
            raise ValueError("Changed candidate or parent profile")
    return doc


def _note(tools, state, trial):
    key = trial["id"]
    note = state.get("candidate_diagnoses", {}).get(key)
    path = _path(tools, key, "diagnosis")
    if (not note or note["evidence_sha256"] != state["candidate_reads"][key]
            or note["candidate"] != trial["sha256"] or note["parent"] != trial["parent"]
            or note["trial_id"] != key or path.is_symlink() or load(path) != note):
        raise ValueError("Missing or changed candidate diagnosis")
    return note


def verify(tools, state):
    for key in set(state.get("candidate_reads", {})) | set(state.get("candidate_diagnoses", {})):
        trial = prof_lead._preflight(tools, state, key)
        _document(tools, state, trial)
        if key in state.get("candidate_diagnoses", {}):
            _note(tools, state, trial)


def call(tools, state, name, args, current):
    trial = prof_lead._preflight(tools, state, args["trial_id"])
    key = trial["id"]
    if name == "inspect_candidate_evidence" and key not in state.get("candidate_reads", {}):
        if state["closed"] or current.get("candidate_due") != key:
            raise ValueError("No pending candidate diagnosis")
        pair = prof_lead.compare_candidate(tools, state, key)
        doc = candidate_evidence.build(tools, state, key, pair)
        doc.update(decision=trial["decision"], report_hashes={
            pair[k]: state["report_sha256"][pair[k]] for k in ("reference_id", "current_id") if k in pair})
        path = _path(tools, key)
        save(path, doc)
        state.setdefault("candidate_reads", {})[key] = source.sha(path.read_bytes())
        save(tools.path, state)
    doc = _document(tools, state, trial)
    if name == "inspect_candidate_evidence":
        return doc
    if name == "inspect_candidate_diagnosis":
        return _note(tools, state, trial)
    if (current["next_action"] != "diagnose_candidate" or current["context_id"] != args["context_id"]
            or args["trial_id"] != key or current["candidate_due"] != key
            or args["recommendation"] not in options(doc)):
        raise ValueError("Wrong candidate, context or recommendation")
    if any(not isinstance(args[k], str) or not args[k].strip() or not args[k].isprintable()
           or len(args[k]) > 600 for k in FIELDS):
        raise ValueError("Expected a concise single line per finding")
    note = dict(trial_id=key, parent=trial["parent"], candidate=trial["sha256"], direction=trial["direction"],
                gain=trial["metrics"].get("gain"), revision_of=trial["hypothesis"].get("revision_of", ""),
                evidence_sha256=state["candidate_reads"][key], available=doc["available"],
                recommendation=args["recommendation"], **{k: args[k] for k in FIELDS})
    if doc.get("target_comparison"):
        note["target_comparison"] = doc["target_comparison"]
    save(_path(tools, key, "diagnosis"), note)
    state.setdefault("candidate_diagnoses", {})[key] = note
    save(tools.path, state)
    return tools._status(state)
