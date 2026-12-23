"""Bind a candidate diagnosis to the two frozen profiles and unprofiled measurements.

Read the two local snapshots frozen by compare_candidate_profiles. Do not
fetch a newer incumbent, run a device job or send raw profiler data to a role.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter

from graph_rsi.experiment import profiling as prof_lead
from graph_rsi.experiment.records import load, save, sha
from graph_rsi.tools.graph import overlap
from graph_rsi.tools.instrument import CONTEXT, STR, tool
from graph_rsi.tools.profiler import cause as prof_cause
from graph_rsi.tools.profiler import time as prof_time

MAX_BYTES = 48 * 1024
_TIMED = "step_ms total_ms compile_ms tokens_per_s peak_allocated_mib peak_reserved_mib"
_FSDP = ("fsdp_all_gather", "fsdp_all_gather_backward", "fsdp_reduce_scatter")


def _pick(row, fields):
    return {key: row[key] for key in fields.split() if key in row and not isinstance(row[key], (dict, list))}


def _rows(rows, fields, count):
    return [_pick(r, fields) for r in rows[:count]]


def _clean(value):
    """Only export compact symbols, numeric shapes and finite measurements."""
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items() if isinstance(k, str) and len(k) <= 68}
    if isinstance(value, list):
        return [_clean(v) for v in value[:16]]
    if isinstance(value, str):
        if not value:  # The unmodified baseline has an empty parent digest.
            return value
        if value.lower().startswith(("sk-", "ghp_", "github_pat_", "bearer", "akia", "xoxb-")):
            return "?"
        if re.fullmatch(r"[a-zA-Z0-9_.:#?-]{1,80}|[0-9,; ?\[\]-]{1,80}|[A-Z0-9_; ]{1,48}", value):
            return value
        return "?"
    if type(value) is float:
        return round(value, 6) if math.isfinite(value) else None
    if type(value) is int and abs(value) > 2**64:
        return None
    return value


def _archive(tools, state, key):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,96}", key):
        raise ValueError("Invalid captured profile ID")
    path = tools.out / ("prof-" + key + ".json")
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or indirect candidate evidence")
    raw = path.read_bytes()
    if state.get("report_sha256", {}).get(key) != sha(raw):
        raise ValueError("Changed candidate evidence")
    return json.loads(raw)


def _timed(state, trial):
    metrics = trial["metrics"]
    parent = next((v["metrics"] for v in state["events"] if
                   v["stage"] == ("preflight" if trial["parent"] else "baseline")
                   and v["sha256"] == trial["parent"] and v["decision"] in ("ok", "keep")), {})
    pressure = metrics.get("pressure", {})
    control = "parent" if trial["parent"] else "original"
    peaks = []
    for r in pressure.get("by_rank", [])[:8]:
        delta = r.get("vs_" + control) or {}
        peaks.append(dict(**_pick(r, "rank median_ms slowest_steps allocated_mib reserved_mib"),
                          **_pick(delta, "allocated_delta_mib reserved_delta_mib first_above_ref_peak_step "
                                         "above_ref_peak_steps slowest_steps_delta")))
    return dict(parent=_pick(parent, _TIMED), candidate=_pick(metrics, _TIMED + " gain cumulative_gain reason"),
                decision=trial["decision"], max_error=_pick(metrics.get("max_error", {}), "loss grad_norm sample"),
                by_rank=peaks, timing={k: _pick(pressure["timing"][k], "first_step_ms warmup_ms steady_total_ms")
                                      for k in (control, "candidate") if k in pressure.get("timing", {})})


def _per_step(records, steps, count):
    # Preserve minority steps even if the globally longest windows all come from one step.
    return [r for step in steps[:2] for r in [r for r in records if r.get("step") == step][:count]]


def _ranks(values):
    return [v for v in (values or [])[:16] if type(v) is int]


def _slow_path(report, steps):
    path, wait = report.get("communication_path", {}), report.get("collective_wait", {})
    timings, windows = [], []
    ranks = {(item["step"], member["rank"]): member for item in report["rank_imbalance"]["steps"]
             for member in item["by_rank"]}
    for r in _per_step(path.get("steps", []), steps, 1):
        row = _pick(r, "step rank stage_us runner_up_gap_us dominant_stream exposed_us overlap_us wait_exposed_us")
        rank = ranks.get((r["step"], r["rank"]), {})
        row.update(_pick(rank, "compute_us free_us"))
        streams = r.get("async_streams") or {}
        if streams:
            row["async_streams"] = _pick(streams, "compute_stream stream_count work_us with_compute_us "
                                                 "copy_us kernel_us notify_wait_us unknown_us")
            row["async_streams"]["streams"] = _rows(streams.get("streams", []), "stream work_us with_compute_us", 4)
        timings.append(row)
    for r in _per_step(path.get("windows", []), steps, 3):
        row = _pick(r, "step rank op element_count wait_exposed_us prev_compute next_compute next_gap_us")
        coll = r.get("collective") or {}
        if coll:
            row.update(_pick(coll, "sequence min_wait_rank max_wait_rank spread_ms wait_ms transit_ms group"),
                       ranks=_ranks(coll.get("ranks")))
        windows.append(row)
    recurring = [dict(**_pick(r, "op group slot size_verified min_spread_ms"),
                      min_wait_ranks=_ranks(r.get("min_wait_ranks")))
                 for r in wait.get("recurring", [])[:3]]
    return dict(steps=timings, windows=windows, recurring=recurring,
                by_op=_rows(_per_step(path.get("by_op", []), steps, 6),
                            "step rank op calls exposed_us wait_exposed_us", 12))


def _causes(report, steps):
    rows = prof_cause.explain(report)["rows"]
    # Give each observed step one slot before including extra high-spread cases.
    chosen = _per_step(rows, steps, 1)
    chosen.extend(r for r in rows if r["step"] in steps and r not in chosen)
    result = []
    for row in chosen[:4]:
        item = {k: v for k, v in row.items() if k != "group_signature" and v is not None and not isinstance(v, dict)}
        if row.get("repeat"):
            item["repeat"] = dict(_pick(row["repeat"], "slot observations same_short_rank min_spread_us"),
                                  min_wait_ranks=_ranks(row["repeat"].get("min_wait_ranks")))
        for k in ("leading_short", "leading_long", "family_short", "family_long"):
            link = row.get(k)
            if isinstance(link, dict):
                item[k] = dict(_pick(link, "op group sequence same_group outside_compute_us clipped rank_wait_us "
                                           "optimizer_scope spread_us short_wait_rank long_wait_rank calls"),
                               ranks=_ranks(link.get("ranks")))
        result.append(item)
    return result


def _side(report, steps):
    fx = report.get("fx_dependency", {})
    static = report.get("critical_path", {})
    life = report.get("memory_lifetime", {})
    pressure = report.get("allocation_pressure", {})
    logical, measured = pressure.get("fx", {}), pressure.get("measured", {})
    family = {k: _pick(fx["by_type"][k], "launches paired immediate_wait advance_launch delay_wait "
                                        "on_longest_path scheduled_compute")
              for k in _FSDP if k in fx.get("by_type", {})}
    allocation = dict(logical=_pick(logical, "peak_known_bytes peak_position unknown_sizes ambiguous_aliases "
                                            "potential_read_after_free"),
                      at_peak=_rows(logical.get("at_peak", []), "op start last size aliases", 3),
                      by_rank=_rows(measured.get("by_rank", []), "rank allocated_peak_mb reserved_peak_mb", 8),
                      blocks=_rows(measured.get("largest_blocks", []), "rank size_kb duration_us op", 2))
    lifetime = dict(**_pick(life, "paired_with_free unknown_output_sizes potential_read_after_free"),
                    examples=_rows(life.get("examples", []), "launch wait last_read free output_bytes", 3))
    kernels = []
    for hot in report.get("kernel_hardware", {}).get("hot", [])[:8]:
        row = _pick(hot, "op shape dtype calls summed_us")
        row["counters"] = _pick(hot.get("counters", {}), " ".join(prof_time._COUNTERS))
        kernels.append(row)
    return dict(slow_path=_slow_path(report, steps), wait_causes=_causes(report, steps), kernel_hot=kernels,
                fx=dict(**_pick(fx, "nodes all_launches all_waits"), by_type=family,
                        **_pick(static, "longest_nodes waits_on_longest_path"),
                        path_examples=_rows(static.get("examples", []), "kind launch wait depth_slack first_read", 3)),
                lifetime=lifetime, allocation=allocation)


def _same_capture(report, steps):
    trace = report.get("step_breakdown", {})
    kernel = report.get("kernel_hardware", {})
    return (trace.get("available") and trace.get("rank") == kernel.get("rank") == 0
            and trace.get("step_count") == len(steps)
            and sorted(row["step"] for row in trace.get("steps", [])) == steps)


def _kernel_changes(before, after):
    """Only compare visible matched rank-zero signatures. Missing top-k rows are not zeros."""
    def index(report):
        rows = report.get("kernel_hardware", {}).get("hot", [])
        fields = ("op", "shape", "dtype")
        items = [(tuple(row.get(k) for k in fields), row) for row in rows[:12]]
        seen = Counter(key for key, _ in items)
        return {key: row for key, row in items if seen[key] == 1 and all(
            isinstance(v, str) and v and "?" not in v for v in key)}
    left, right = index(before), index(after)
    changes = []
    for key in sorted(left.keys() & right.keys()):
        a, b = left[key], right[key]
        delta = prof_cause._diff(b.get("summed_us"), a.get("summed_us"))
        if delta is not None:
            changes.append(dict(**_pick(b, "op shape dtype"), summed_delta_us=delta,
                                calls=[a.get("calls"), b.get("calls")]))
    return sorted(changes, key=lambda r: -abs(r["summed_delta_us"]))[:6]


def _bounded(view):
    """Trim lower-priority details first, retaining the paired steps and adverse signals."""
    view = _clean(view)

    def fits():
        return len(json.dumps(view, allow_nan=False).encode()) <= MAX_BYTES

    if not fits():
        view["gaps"].append("details_truncated")
        for side in (view["before"], view["after"]):
            side["kernel_hot"] = side["kernel_hot"][:4]
            side["wait_causes"] = side["wait_causes"][:2]
            side["slow_path"]["windows"] = _per_step(side["slow_path"]["windows"], view["cross_rank"]["steps"], 1)
    if not fits():
        for side in (view["before"], view["after"]):
            side.pop("kernel_hot", None)
            side.pop("allocation", None)
            side["slow_path"].pop("by_op", None)
    if not fits():
        raise ValueError("Candidate evidence exceeds the role input budget")
    return view


def build(tools, state, trial_id, pair):
    """Expand a controller-generated comparison. Supports preflight and verification IDs."""
    trial = prof_lead._preflight(tools, state, trial_id)
    ids = dict(trial_id=trial["id"], parent=trial["parent"], candidate=trial["sha256"])
    if any(pair.get(k) != value for k, value in ids.items()):
        raise ValueError("Wrong candidate evidence binding")
    view = dict(**ids, diagnostic_only=True, timed=_timed(state, trial), gaps=[])
    sample = trial["metrics"].get("candidate_profile", {})
    if not sample.get("available"):
        if pair.get("available"):
            raise ValueError("Missing candidate sample")
        reason = sample.get("reason") or "candidate_not_sampled"
        return _clean(dict(view, available=False, reason=reason, gaps=[reason]))
    ref, label = pair.get("reference_id"), "candidate-" + trial["id"]
    prior = state["events"][:state["events"].index(trial)]
    if (pair.get("current_id") != label or sample.get("sha256") != ids["candidate"]
            or sample.get("parent_sha256") != ids["parent"]
            or sample.get("profile_memory") is not pair.get("profile_memory")
            or sample.get("profile_memory") is not bool(tools.spec.get("profile_memory"))
            or not any(e["id"] == ref and e["stage"] in ("profile", "profile-pass")
                       and e["decision"] == "ok" and e["sha256"] == ids["parent"] for e in prior)):
        raise ValueError("Wrong reference profile")
    before, after = (_archive(tools, state, key) for key in (ref, label))
    cross = prof_cause.compare(before, after)
    cross.pop("basis", None)
    view.update(reference_id=ref, current_id=label, profile_memory=sample.get("profile_memory"),
                cross_rank=cross, available=cross["available"])
    if not cross["available"]:
        return _clean(dict(view, reason=cross["reason"], gaps=[cross["reason"]]))
    steps = cross["steps"]
    gaps = view["gaps"]
    hypothesis = trial.get("hypothesis", {})
    if hypothesis.get("overlap_anchor") == "__whole_model__" and hypothesis.get("report_sha256"):
        if hypothesis.get("reference_id") != ref or hypothesis["report_sha256"] != state["report_sha256"][ref]:
            raise ValueError("Changed parent profile")
    elif hypothesis.get("overlap_anchor") or hypothesis.get("operator_anchor"):
        if (hypothesis.get("reference_id") != ref or not hypothesis.get("index_sha256")
                or hypothesis["index_sha256"] != state.get("window_sha256", {}).get(ref)):
            raise ValueError("Changed target binding")
    if hypothesis.get("operator_anchor"):
        view["operator_anchor"] = hypothesis["operator_anchor"]
    if hypothesis.get("overlap_anchor") == "__whole_model__":
        view["scope"] = "whole_model"
    elif hypothesis.get("overlap_anchor"):
        view["target_comparison"] = overlap.compare(before, after, hypothesis, steps)
        if not view["target_comparison"]["available"]:
            gaps.append("target_attribution_unavailable")
    if not cross["complete"]:
        gaps.append("partial_rank_steps")
    if not cross["path_complete"]:
        gaps.append("incomplete_slow_path")
    if len(steps) > 2:
        gaps.append("side_details_first_two_common_steps_only")
    if len(steps) < 2:
        gaps.append("only_one_step")
    for k, report in (("before", before), ("after", after)):
        side = view[k] = _side(report, steps)
        if not side["wait_causes"]:
            gaps.append(k + "_no_wait_causes")
        if not side["allocation"]["by_rank"]:
            gaps.append(k + "_no_profiler_memory")
        if not any(hot.get("counters") for hot in side["kernel_hot"]):
            gaps.append(k + "_no_kernel_counters")
        if not side["fx"].get("by_type"):
            gaps.append(k + "_no_fx_families")
        if not side["slow_path"]["steps"] or any(not r.get("async_streams") for r in side["slow_path"]["steps"]):
            gaps.append(k + "_no_async_streams")
    if cross["complete"] and all(_same_capture(report, steps) for report in (before, after)):
        view["kernel_changes"] = _kernel_changes(before, after)
    else:
        gaps.append("whole_capture_kernels_not_comparable")
    return _bounded(view)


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
    if not digest or path.is_symlink() or sha(path.read_bytes()) != digest:
        raise ValueError("Read intact candidate evidence first")
    doc = load(path)
    if (doc["trial_id"] != key or doc["candidate"] != trial["sha256"] or doc["parent"] != trial["parent"]
            or doc["decision"] != trial["decision"]):
        raise ValueError("Wrong candidate evidence")
    for label, expected in doc["report_hashes"].items():
        if label not in (doc["reference_id"], doc["current_id"]) or expected != state["report_sha256"][label]:
            raise ValueError("Wrong profile binding")
        path = tools.out / ("prof-" + label + ".json")
        if path.is_symlink() or sha(path.read_bytes()) != expected:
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
        doc = build(tools, state, key, pair)
        doc.update(decision=trial["decision"], report_hashes={
            pair[k]: state["report_sha256"][pair[k]] for k in ("reference_id", "current_id") if k in pair})
        path = _path(tools, key)
        save(path, doc)
        state.setdefault("candidate_reads", {})[key] = sha(path.read_bytes())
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
