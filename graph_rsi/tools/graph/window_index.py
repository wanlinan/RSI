"""Optional, parent-bound read-only views of all rank-zero communication sites."""
from collections import defaultdict
import json
from pathlib import Path

from graph_rsi.experiment.records import load
from graph_rsi.experiment.source import sha
from graph_rsi.tools.graph import opportunities


def _argument(value):
    if isinstance(value, dict) and "node" in value:
        return "$"
    if type(value) in (int, bool) and abs(value) <= 1000000:
        return value
    if isinstance(value, list) and len(value) <= 8:
        return [_argument(x) for x in value]
    return None if value is None else "?"


def build(folder, *, include_capabilities=True):
    """Device-side projection. No tensor values, arbitrary kwargs or free-form strings."""
    from graph_rsi.backends.npu.evidence import _node
    from graph_rsi.tools.profiler.fx import _edges, _opportunity, _payload, _barrier, _alias, _FSDP
    from graph_rsi.tools.graph.comm_pass import inspect_windows
    path = Path(folder) / "rank-0-graph.json"
    if not path.is_file() or path.is_symlink():
        return dict(available=False, reason="missing_graph")
    rows = load(path)
    inputs, users = _edges(rows)
    barriers = list(map(_barrier, rows))
    clean, sites = [], []
    for i, row in enumerate(rows):
        row.setdefault("comm_type", None)
        item = _node(row)
        if barriers[i] == "collective" and len(users[i]) == 1:
            w = users[i][0]
            if barriers[w] == "wait" and inputs[w] == [i]:
                site = _opportunity(rows, inputs, users, barriers, i, w)
                size = _payload(rows, inputs, i, w) if row["comm_type"] in _FSDP else None
                site.update(output_bytes=size, phase=item.get("phase"), kind=item.get("comm_type"),
                            target=item["target"])
                sites.append(site)
        item.update(position=i, barrier=barriers[i], alias=bool(_alias(row)))
        if item.get("target", "").startswith(("aten.", "prims.", "operator.", "_operator.")):
            item["args_summary"] = [_argument(v) for v in row.get("args", [])[:7]]
        clean.append(item)
    result = dict(available=True, rows=clean, sites=sites,
                  capabilities=inspect_windows(folder) if include_capabilities else {})
    if include_capabilities:
        from graph_rsi.tools.graph.gradient_audit import projections
        audits = projections(rows, result["capabilities"].get("options", []))
        if audits:
            result["gradient_audits"] = audits
    return result


def fetch(root, status):
    key = status["analysis_id"]
    if not key or key == "archive":
        return None
    path = root / ("index-" + key + ".json")
    if not path.is_file():
        return None
    raw = path.read_bytes()
    obj = json.loads(raw)
    expected = status.get("window_sha256")
    if expected and sha(raw) != expected:
        raise ValueError("通信图索引已变化")
    report = root / ("prof-" + key + ".json")
    if (path.is_symlink() or obj["profile"] != key or obj["parent"] != status["analysis_parent"]
            or obj["report"] != status["diagnosis"]["report_sha256"]
            or report.is_symlink()):
        raise ValueError("通信图索引与本次采样或父版不匹配")
    measured = report.read_bytes()
    if sha(measured) != obj["report"]:
        raise ValueError("通信图索引与本次采样或父版不匹配")
    rows = obj["rows"]
    groups = defaultdict(list)
    for site in obj["sites"]:
        i = site["launch"]
        if rows[i]["name"] != site["name"] or rows[i]["position"] != i:
            raise ValueError("通信图定位错误")
        # Keep zero-window families. Group them by the stopping condition rather
        # than generating a separate entry for each blocked tensor shape.
        blocked = not (site["advance_compute"] or site["delay_compute"])
        stops = (site.get("advance_stop"), site.get("delay_stop")) if blocked else None
        tag = (opportunities.kind(site), site.get("phase"), site["advance_compute"], site["delay_compute"],
               None if blocked else site["output_bytes"], site["private_prepare"], stops)
        groups[tag].append(site)
    summaries = []
    for key, values in groups.items():
        kind, phase, earlier, later, size, private, stops = key
        item = max(values, key=lambda x: x["output_bytes"] or 0)
        summary = dict(kind=kind, phase=phase, move_earlier=earlier, delay=later,
                       private=private, count=len(values), example=item["name"], blocked=bool(stops))
        if stops:
            summary.update(advance_stop=stops[0], delay_stop=stops[1],
                           max_output_bytes=item["output_bytes"])
        else:
            summary.update(bytes_estimate=size, ops=item["extra_window_ops"])
        summaries.append(summary)
    capabilities = obj.get("capabilities", {})
    for option in capabilities.get("options", []):
        position = option.get("launch")
        if type(position) is int and 0 <= position < len(rows):
            option["example"] = rows[position]["name"]
    return dict(rows=rows, sites=obj["sites"], summary=summaries, capabilities=capabilities,
                gradient_audits=obj.get("gradient_audits", {}),
                target_overlap=json.loads(measured).get("target_overlap"))


def collective_windows(index):
    """Rank-zero static bounds across all indexed families, including non-FSDP collectives."""
    families = defaultdict(list)
    for site in index["sites"]:
        families[opportunities.kind(site)].append(site)
    result = []
    for family, sites in sorted(families.items()):
        earlier = [s for s in sites if s["advance_compute"] > 0]
        later = [s for s in sites if s["delay_compute"] > 0]
        result.append(dict(family=family, pairs=len(sites),
                           immediate_wait=sum(s["wait"] == s["launch"] + 1 for s in sites),
                           can_advance_across_compute=len(earlier), can_delay_past_compute=len(later),
                           advance_example=max(earlier, key=lambda s: s["advance_compute"])["name"] if earlier else None,
                           delay_example=max(later, key=lambda s: s["delay_compute"])["name"] if later else None,
                           example=sites[0]["name"]))
    return dict(rank=0, basis="Static launch/wait pairs only. Check group, runtime and other ranks.",
                families=result)


def operator_window(index, query):
    """Bind a paired graph rewrite to a concrete compute node, never a communication barrier."""
    region = neighborhood(index, query, any_node=True)
    node = (region or {}).get("node", {})
    # The bounded FX projection represents an absent comm_type as "?".
    if (node.get("op") == "call_function" and node.get("comm_type") in (None, "?")
            and node.get("barrier") not in ("collective", "wait", "other_comm", "storage_free")
            and not node.get("target", "").startswith(("_c10d_functional.", "_c10d_functional_autograd.", "c10d."))):
        return region
    return None


def neighborhood(index, query, *, any_node=False):
    rows = index["rows"]
    match = next((s for s in index["sites"] if s["name"] == query), None)
    if not match:
        if any_node:
            for pos, row in enumerate(rows):
                if row["name"] == query:
                    return dict(node=row, rows=rows[max(0,pos-12):pos+13],
                                input_nodes=[r for r in rows if r["name"] in row["inputs"]][:8])
        return None
    left = max(0, match["earliest_start"]-1)
    right = min(len(rows), max(match["latest_wait"],match["wait"])+5)
    if right-left > 48:
        # Include launch/wait even when the movable region is much larger than the response.
        positions = set(range(left, left + 6)) | set(range(right - 8, right))
        for mid in (match["launch"], match["wait"]):
            positions.update(range(max(left, mid - 9), min(right, mid + 8)))
        region = [rows[i] for i in sorted(positions)]
    else:
        region = rows[left:right]
    # A release outside a legal launch interval can hide input producers
    # from both author and reviewer. Add bounded read-only context without
    # extending the legal scheduling bounds in site.
    if len(region) == right - left:
        lookback = min(16, 48 - len(region), left)
        region = rows[left-lookback:left] + region
    inputs = rows[match["launch"]]["inputs"]
    tags = ("position", "name", "target", "inputs", "users", "shape", "stride", "dtype", "cast_options", "extra_options", "phase", "recomputed",
            "mutable","barrier", "alias", "comm_type","fsdp_bucket_id","args_summary","inputs_count","users_count")
    result = dict(site=match, rows=[{k:v for k,v in r.items() if k in tags} for r in region],
                  input_nodes=[r for r in rows if r["name"] in inputs][:5],
                  context_start=region[0]["position"], window_start=left,
                  truncated=len(region)<right-left)
    if not any_node and match.get("kind") == "fsdp_reduce_scatter":
        result["grad_trace"] = opportunities.trace(rows, match)
    return result
