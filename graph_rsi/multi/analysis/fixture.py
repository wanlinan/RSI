"""Offline policy exercising the same observable, typed turns as an API model."""
import json


def decide(view):
    trace = view["trace"]
    seen = {event["action"]: event["result"] for event in trace}
    def request(action, **kwargs):
        return dict(action=action, payload=json.dumps(kwargs))

    for action in ("list_prof_files", "inspect_schema", "query_prof"):
        if action not in seen:
            return request(action)
    schema = seen["inspect_schema"]
    top = seen["query_prof"]["items"][0]["name"]
    if schema["steps"] and not any(event["action"] == "query_timeline" and
                                   '"steps"' in event["payload"] for event in trace):
        return request("query_timeline", table="steps")
    for action, needed in (("compare_ranks", schema["ranks"] > 1), ("query_timeline", schema["events"])):
        if needed and not any(event["action"] == action and '"name"' in event["payload"] for event in trace):
            return request(action, name=top)
    checked = view["validated"]
    if checked:
        if not view["inspected_target"]:
            return request("query_fx_graph", name=checked["hotspot"])
        if not view["requested_save"]:
            return request("save_analysis_skill")
        return request("finish")
    attempts = [event for event in trace if event["action"] == "run_analysis_script"]
    previous = view["previous"] or {}
    eligible = [name for name in view["skills"] if previous.get("corroborated") or name != previous.get("reused")]
    if eligible and not attempts:
        return request("run_analysis_script", skill=eligible[0])
    if not attempts and not view["previous"]:
        # Probe whether simple time ranking is a usable diagnostic on this profile.
        return dict(action="run_analysis_script", payload='def score(row, events):\n    return row["us"]')
    if len(attempts) > 1:
        return request("finish")
    if "query_fx_graph" not in seen:
        return request("query_fx_graph", name=top)
    # Revise raw time ranking using observed structural evidence and optional device data.
    lines = ["def score(row, events):",
             '    cost = row["us"] / max(1, row["count"])',
             '    repeat = row["duplicates"]',
             '    edges = row["chains"]']
    if schema["events"]:
        lines.extend(["    peak = 0", "    for event in events:",
                      '        peak = max(peak, event["us"])', "    cost = (cost + peak) / 2"])
    if schema["ranks"] > 1:
        lines.append('    cost = cost * (1 + (row["max_rank_us"] - row["min_rank_us"]) / max(1, row["max_rank_us"]))')
    if (view["previous"] or {}).get("failure") == "numerical_mismatch":
        lines.append("    edges = min(edges, 1)")
    lines.append('    return cost * (repeat + edges) if row["fx_count"] > 1 else 0')
    return dict(action="run_analysis_script", payload="\n".join(lines))
