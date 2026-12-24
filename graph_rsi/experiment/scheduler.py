"""Continuous orchestration. Only paired verification can advance the parent."""
from __future__ import annotations

import re
from pathlib import Path

from graph_rsi.experiment.records import load, read_source, save, sha
from graph_rsi.memory import bank
from graph_rsi.tools.graph.review import pack, unpack

DEFAULT_MIN_GAIN = 0.003


def options(args):
    def setting(value, default):
        return default if value is None else value
    patience = setting(args.patience, 10)
    directions = setting(args.direction_limit, 3)
    minimum = setting(args.min_gain, DEFAULT_MIN_GAIN)
    if not 0 < minimum < 1 or not 1 <= patience <= 100 or not 1 <= directions <= 100:
        raise ValueError("增益在 0 和 1 之间，耐心和方向上限为 1 到 100")
    return dict(min_gain=minimum, patience=patience, direction_limit=directions)


def bootstrap(spec, config):
    memory, scope = Path(spec["memory"]), spec["device"]["scope"]
    best = bank.load_best(memory, scope)
    if best and best["evidence"]["config_sha256"] != spec["device"]["identity"]["resources"][0]:
        raise ValueError("历史最优版本与当前训练配置不匹配")
    config.update(inherited=best["sha256"] if best else "", origin_id=best["trial_id"] if best else None)
    return pack(best["chain"]) if best else None


def winner(events):
    accepted = {e["sha256"] for e in events if e["stage"] == "verify" and e["decision"] == "accepted"}
    return next((e for e in reversed(events) if e["stage"] == "preflight" and e["decision"] == "keep"
                 and (e.get("restore") or e["sha256"] in accepted)), None)


def best_source(out, event):
    if not event:
        return []
    raw = read_source(out / (event["id"] + ".py"), event["sha256"])
    return [part.decode() for part in unpack(raw)]


def profile(events, digest):
    return next((e for e in events if e["stage"] in ("profile", "profile-pass") and e["sha256"] == digest), None)


def _loss(e):
    return (e["stage"] in ("preflight", "verify") and not e.get("restore")
            and e["decision"] in ("failed", "discard", "rejected"))


def lesson_due(e):
    return _loss(e) or e["stage"] == "verify" and e["decision"] == "accepted"


def status(state, config, result):
    events = state["events"]
    current = winner(events)
    digest = current["sha256"] if current else ""
    fresh = profile(events, digest)
    promoted = [e for e in events if e["stage"] == "verify" and e["decision"] == "accepted"]
    losses = [e for e in events if _loss(e) and e["parent"] == digest]
    missed = sorted({e["direction"] for e in losses})
    restores = [e for e in events if e.get("restore")]
    result["attempts_left"] += len(restores)
    measured = sum(e["stage"] == "preflight" and not e.get("restore") and e["decision"] in ("discard", "keep")
                   and type(e["metrics"].get("step_ms")) in (int, float) and 0 < e["metrics"]["step_ms"] < 1e12
                   and e["metrics"].get("reason") != "no_effect" for e in events)
    result["measured"] = measured
    if "measured_trials" in config:
        result["measured_left"] = max(0, config["measured_trials"] - measured)
    for row, event in zip(result["history"], events, strict=True):
        row.update({k: event[k] for k in ("parent", "restore", "direction")})
        row["rolled_back"] = _loss(event)
    verified = promoted[-1]["metrics"]["cumulative_gain"] if promoted else None
    result.update(continuous=True, **config, best_sha256=digest, best_id=current["id"] if current else None,
                  profile_id=fresh["id"] if fresh else None, promotions=len(promoted),
                  cumulative_verified_gain=verified, consecutive_misses=len(losses), missed_directions=missed,
                  target_confirmed=verified is not None and 1 / (1 - verified) >= result["target_speedup"],
                  stop_reason=None)
    checked = {e["sha256"] for e in events if e["stage"] == "verify"}
    pending = next((e for e in events if e["stage"] == "preflight" and e["decision"] == "keep"
                    and e["parent"] == digest and not e["restore"] and e["sha256"] not in checked), None)
    due = [e["id"] for e in events if lesson_due(e) and e["id"] not in state.get("reflected", {})]
    result.update(lesson_ids_due=due, confirm_id=pending["id"] if pending else None)

    time_only = config.get("until_deadline", False)

    def decide():
        if state["closed"]:
            result["stop_reason"] = state["stop_reason"]
            return "closed"
        if state["pending"]:
            return "wait"
        if any(e["decision"] == "blocked" for e in events):
            result["stop_reason"] = "blocked"
        elif result["seconds_left"] <= 0:
            result["stop_reason"] = "deadline"
        elif not events:
            return "baseline"
        elif events[0]["decision"] != "ok":
            result["stop_reason"] = "baseline_failed"
        elif config["inherited"] and not restores:
            return "restore"
        elif restores and restores[0]["decision"] != "keep":
            result["stop_reason"] = "restore_failed"
        elif due:
            return "reflect"
        elif not fresh:
            return "profile"
        elif fresh["decision"] != "ok":
            result["stop_reason"] = "profile_failed"
        elif pending:
            if result["seconds_left"] >= 1200:
                return "confirm"
            result["stop_reason"] = "insufficient_verification_time"
        elif not time_only and result.get("measured_left") == 0:
            result["stop_reason"] = "measured_trials"
        elif not time_only and len(losses) >= config["patience"]:
            result["stop_reason"] = "patience"
        elif not time_only and len(missed) >= config["direction_limit"]:
            result["stop_reason"] = "directions"
        elif not time_only and result["attempts_left"] <= 0:
            result["stop_reason"] = "trials"
        elif result["seconds_left"] < 150:
            result["stop_reason"] = "insufficient_trial_time"
        elif fresh["id"] not in state["reads"]:
            return "inspect_graph"
        else:
            return "trial"
        return "finish"

    result["next_action"] = decide()
    if time_only:
        result["attempts_left"] = None
        result.pop("measured_left", None)
    return result


def reflect(tools, state, args, current):
    notes = args["lessons"]
    if not isinstance(notes, list) or len(notes) != 1 or notes[0]["trial_id"] != current["lesson_ids_due"][0]:
        raise ValueError("Reflect on the first outstanding experiment")
    event = next(e for e in state["events"] if e["id"] == notes[0]["trial_id"])
    if load(tools.out / (event["id"] + ".json")) != event:
        raise ValueError("Changed experiment receipt")
    entry, = bank.commit(tools.memory, tools.scope, state["events"], notes)
    state.setdefault("reflected", {})[event["id"]] = entry["id"]
    save(tools.path, state)
    return tools._status(state)


def proposal(out, state, args, current, key):
    stage, digest, raw, direction, hypothesis = current["next_action"], "", b"", "", {}
    parent = winner(state["events"])
    parent_sha = ""
    restore = stage == "restore"
    if restore:
        stage = "preflight"
        raw = read_source(out / "inherited.py", current["inherited"])
        digest = sha(raw)
    elif stage == "profile":
        if args.get("trial_id") not in (None, current["best_id"]):
            raise ValueError("Only profile the incumbent")
        if parent:
            stage, digest = "profile-pass", parent["sha256"]
    elif stage == "confirm":
        if args["trial_id"] != current["confirm_id"]:
            raise ValueError("Confirm the current challenger only")
        event = next(e for e in state["events"] if e["id"] == args["trial_id"])
        stage, digest, direction = "verify", event["sha256"], event["direction"]
        parent_sha = event["parent"]
        read_source(out / (event["id"] + ".py"), digest)
    elif stage == "trial":
        from graph_rsi.experiment.session import FIELDS
        stage, direction = "preflight", args["direction"]
        if args.get("mode") != "new" or not re.fullmatch("[a-z][a-z0-9_]{1,47}", direction):
            raise ValueError("Submit one new layer and a stable lower-case direction")
        if not all(isinstance(args[k], str) and args[k].strip() and "\0" not in args[k] for k in FIELDS):
            raise ValueError("Expected a nonempty optimization report")
        hypothesis = {k: args[k] for k in FIELDS}
        if "operator_anchor" in args:
            import ast

            from graph_rsi.comm_pass import request
            from graph_rsi.tools.graph import window_index
            anchor = args["operator_anchor"]
            if (current.get("autonomous") or not current.get("candidate_analysis")
                    or "overlap_anchor" in args or "overlap_purpose" in args
                    or not isinstance(anchor, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]{0,99}", anchor)
                    or request(ast.parse(args["source"].removeprefix("\ufeff")))):
                raise ValueError("Invalid operator anchor")
            index = window_index.fetch(out, current)
            if not index or not window_index.operator_window(index, anchor):
                raise ValueError("Operator is not in the current parent")
            hypothesis.update(operator_anchor=anchor, reference_id=current["analysis_id"],
                              index_sha256=current["window_sha256"])
        elif "overlap_anchor" in args or "overlap_purpose" in args:
            anchor, purpose = args.get("overlap_anchor"), args.get("overlap_purpose")
            if (not current.get("candidate_analysis") or purpose not in ("improve", "probe")
                    or not isinstance(anchor, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]{0,99}", anchor)):
                raise ValueError("Invalid target anchor or experiment purpose")
            if anchor == "__whole_model__" and current.get("autonomous"):
                hypothesis.update(overlap_anchor=anchor, overlap_purpose=purpose,
                                  reference_id=current["analysis_id"],
                                  report_sha256=current["diagnosis"]["report_sha256"])
            else:
                from graph_rsi.tools.graph import window_index
                index = window_index.fetch(out, current)
                if not index or not window_index.neighborhood(index, anchor, any_node=current.get("autonomous", False)):
                    raise ValueError("Target is not in the current parent")
                hypothesis.update(overlap_anchor=anchor, overlap_purpose=purpose,
                                  reference_id=current["analysis_id"], index_sha256=current["window_sha256"])
        if "revision_of" in args:
            from graph_rsi.memory import refinement
            analyses = current.get("candidate_analyses", [])
            reference = (refinement.select(out, current, analyses) if analyses else refinement.seed(out, current))
            if (not current.get("candidate_analysis") or not reference
                    or args["revision_of"] != reference["trial_id"]
                    or args["source"].strip() == reference["source"].strip()):
                raise ValueError("Invalid, stale or unchanged refinement reference")
            hypothesis.update(revision_of=reference["trial_id"], revision_depth=reference["depth"] + 1,
                              revision_sha256=reference["candidate"])
        parent_sha = current["best_sha256"]
        layers = best_source(out, parent)
        if args["source"] in layers:
            raise ValueError("Submit only a new layer")
        raw = pack([*layers, args["source"]])
        digest = sha(raw)
        if current.get("autonomous"):
            from graph_rsi.experiment.session import DeviceTools
            from graph_rsi.tools import research
            research.check_parent(raw)
            doc = research.verify(DeviceTools(out), parent_sha, digest, args["source"],
                                  hypothesis.get("overlap_anchor"), args.get("authorship"), direction=direction,
                                  report=hypothesis["report"])
            if hypothesis.get("overlap_anchor") == "__whole_model__" and doc["kind"] not in ("hp_patch", "rewrite"):
                raise ValueError("Schedules and runtime kernels must identify their affected nodes")
            hypothesis.update(authorship=args["authorship"], citations=doc["citations"], origin=doc["origin"])
        if any(e["sha256"] == digest for e in state["events"]):
            raise ValueError("Already tested on this parent")
    if raw:
        (out / (key + ".py")).write_bytes(raw)
    return dict(stage=stage, sha256=digest, parent=parent_sha, hypothesis=hypothesis,
                direction=direction, restore=restore, min_gain=current["min_gain"]), raw.decode()


def promote(tools, state, event):
    if event["stage"] != "verify" or event["decision"] != "accepted":
        return
    challenger = next(e for e in state["events"] if e["stage"] == "preflight" and e["sha256"] == event["sha256"])
    layers = best_source(tools.out, challenger)
    bank.save_best(tools.memory, tools.scope, layers, event, event["parent"])
