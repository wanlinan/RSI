"""Read-only, campaign-bound profiler tools for the optimizing Codex session."""
from __future__ import annotations

from graph_rsi.experiment import profiling
from graph_rsi.tools.instrument import tool
from graph_rsi.tools.profiler import query as prof_query


_VIEWS = (*profiling.VIEWS, "wait_causes", "upstream")
_PAGES = {"prof_graph": "graph", "prof_profile": "profile"}
_TRIAL = {"prof_candidate": "compare_candidate_profiles", "prof_pressure": "inspect_trial_pressure"}


def catalog(*, trial_id=None):
    """Only advertise candidate evidence when the controller has bound a trial."""
    search = dict(type="string", maxLength=128)
    page = dict(query=search, offset=dict(type="integer", minimum=0))
    tools = [
        tool("prof_view", "Inspect one current profile summary. Critical path is an FX proxy. "
             "Use wait_causes for delayed collectives and upstream for work by rank before them.",
             dict(view=dict(type="string", enum=list(_VIEWS))), ["view"]),
        tool("prof_graph", "Rank-zero FX nodes and dependencies. Start with query='' and offset=0, "
             "or filter by substring. Follow next_offset within the same query.", page, page),
        tool("prof_profile", "Rank-zero op summary and kernel shapes, counts and durations in us. "
             "Filter kernels by substring or ''. Start at offset=0 and follow next_offset.", page, page),
        tool("prof_windows", "Use query='' for communication windows or an exact compute/launch FX node name for its neighborhood.",
             dict(query=search), ["query"]),
        tool("prof_query", "JSON query on visible summary rows. Use path, where (equality or gt/ge/lt/le), "
             "sort, select, limit (1..20) or group_by, agg (sum/mean/min/max/count), field. "
             'Example: {"path":"communication.by_op","sort":"-exposed_us","limit":5}. No code.',
             dict(script=dict(type="string", maxLength=2048)), ["script"]),
        tool("prof_compare", "Current minus preceding profile on matched steps. Diagnostic only.", {}),
    ]
    if trial_id:
        tools.extend([
            tool("prof_candidate", "Bound candidate minus its actual parent on common ranks and steps. Diagnostic only.", {}),
            tool("prof_pressure", "Bound preflight's per-rank memory peaks and slowest rank counts.", {}),
        ])
    return tools


def query(call, name, args, *, trial_id=None):
    """Dispatch one observation. The controller owns the call budget and trial ID."""
    item = next((t for t in catalog(trial_id=trial_id) if t["name"] == name), None)
    if not item or not isinstance(args, dict) or set(args) != set(item["inputSchema"]["required"]):
        raise ValueError("Unknown or unavailable profile tool, or invalid arguments")
    if name == "prof_view":
        if args["view"] not in _VIEWS:
            raise ValueError("Unknown profile view")
        return call("inspect_" + args["view"], {})
    if name in _PAGES or name == "prof_windows":
        if not isinstance(args["query"], str) or len(args["query"]) > 128:
            raise ValueError("Expected a search string of at most 128 characters")
        if name == "prof_windows":
            return call("inspect_communication_windows", args)
        if type(args["offset"]) is not int or args["offset"] < 0:
            raise ValueError("Expected a nonnegative integer offset")
        return call("inspect", dict(view=_PAGES[name], **args))
    if name == "prof_query":
        # Validate with the device's data-only DSL before crossing the transport.
        prof_query._query(args["script"])
        return call("run_profile_analysis", args)
    if name == "prof_compare":
        return call("compare_profiles", {})
    return call(_TRIAL[name], dict(trial_id=trial_id))
