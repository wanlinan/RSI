"""Optional, parent-bound read-only views of all rank-zero communication sites."""
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from graph_rsi.experiment.records import load, sha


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
    from graph_rsi.comm_pass import inspect_windows
    from graph_rsi.tools.profiler.fx import _FSDP, _alias, _barrier, _edges, _opportunity, _payload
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
        from graph_rsi.tools.graph.fsdp_strategy import projections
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
        tag = (site_kind(site), site.get("phase"), site["advance_compute"], site["delay_compute"],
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
        families[site_kind(site)].append(site)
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
        result["grad_trace"] = trace(rows, match)
    return result


_RS = "fsdp_reduce_scatter"
_OPS = {_RS: "reducescatter", "fsdp_all_gather": "allgather",
        "fsdp_all_gather_backward": "allgather"}
_LIMIT = 12


def site_kind(site):
    """A missing comm_type is redacted as '?'. Don't group unrelated ops."""
    tag = site.get("kind")
    return site.get("target", "?").removesuffix(".default") if tag in (None, "", "?") else tag


def _lookup(rows):
    names, counts = {}, [0]
    for row in rows:
        name = row["name"]
        names[name] = row if name not in names and name != "?" else None
        counts.append(counts[-1] + (row.get("target") == "aten.matmul_backward.default"))
    return names, counts


def trace(rows, site, lookup=None):
    """Follow actual edges, never positional adjacency. Reject partial input lists."""
    names, counts = lookup or _lookup(rows)
    node = rows[site["launch"]]
    chain = []
    for op in ("aten.contiguous.default", "aten.constant_pad_nd.default", "aten.mul.Tensor", None):
        inputs = node.get("inputs", ())
        if len(inputs) != 1 or node.get("inputs_count") != 1:
            return None
        upstream = names.get(inputs[0])
        if not upstream or upstream["position"] >= node["position"]:
            return None
        if op is None:
            break
        if upstream.get("target") != op:
            if op == "aten.constant_pad_nd.default":
                continue
            return None
        chain.append(upstream)
        node = upstream
    source = upstream["position"]
    start = node["position"]
    return dict(source=source, source_phase=upstream.get("phase"), source_op=upstream.get("target"),
                source_shape=upstream.get("shape"), start=start, launch=site["launch"], wait=site["wait"],
                first_use=site.get("first_use"), with_padding=len(chain) == 3,
                single_user_prep=all(r.get("users_count") == 1 for r in chain),
                prep_phases=[r.get("phase") for r in reversed(chain)],
                intervening_matmul_backward=counts[start] - counts[source + 1])


def _direct(site):
    return bool(site["advance_compute"] or site["delay_compute"])


def _grad_summary(rows, sites, traces, anchor, names):
    reductions = [s for s in sites if site_kind(s) == _RS]

    def feeds_all_reduce(site):
        pos = site.get("first_use")
        if pos is None or rows[pos].get("target") != "aten.contiguous.default":
            return False
        users = rows[pos].get("users", [])
        return isinstance(users, list) and any(
            (names.get(user) or {}).get("target", "").removesuffix(".default") == "_c10d_functional.all_reduce"
            for user in users)

    return dict(count=len(reductions), recognized=len(traces), example=anchor,
                tail_nodes=len(rows) - min((s["launch"] for s in reductions), default=len(rows)),
                single_user_prep=sum(t["single_user_prep"] for t in traces.values()),
                with_padding=sum(t["with_padding"] for t in traces.values()),
                intervening_matmul_backward=sum(t["intervening_matmul_backward"] > 0 for t in traces.values()),
                direct_windows=sum(map(_direct, reductions)),
                downstream_all_reduce=sum(map(feeds_all_reduce, reductions)),
                delay_stop=dict(Counter(s.get("delay_stop", "unknown") for s in reductions)))


def _measurement_groups(target, sites):
    """A family measurement cannot be attributed to a subset or to two families."""
    records = target.get("records", target.get("rows", [])) if target.get("available") else []
    counts = Counter(x for record in records for x in record.get("sites", []))
    for record in records:
        names = record.get("sites", [])
        if not names or not all(name in sites and name != "?" and counts[name] == 1 for name in names):
            continue
        group = [sites[name] for name in names]
        if all(_OPS.get(site_kind(s)) == record.get("op") and site_kind(s) in _OPS
               and s.get("phase") == record.get("phase") for s in group):
            yield group, record


def _number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _record(group, measurement, traces, anchors):
    def priority(s):
        t = traces.get(s["name"], {})
        return (s["launch"] in anchors, t.get("single_user_prep", False),
                t.get("intervening_matmul_backward", 0), _direct(s), s.get("output_bytes") or 0)

    site = max(group, key=priority)
    count = sum(map(_direct, group))
    row = dict(example=site["name"], kind=site_kind(site), phase=site.get("phase"),
               sites=len(group), blocked=count == 0, direct_sites=count,
               max_output_bytes=max((s["output_bytes"] for s in group if s.get("output_bytes") is not None),
                                    default=None),
               advance=site["advance_compute"], delay=site["delay_compute"],
               advance_stop=site.get("advance_stop"), delay_stop=site.get("delay_stop"),
               family=measurement.get("family"), exposed_ms=_number(measurement.get("exposed_ms")))
    if measurement:
        for field in ("total_ms", "transit_ms", "wait_ms", "slowest_exposed_ms"):
            row[field] = _number(measurement.get(field))
        row["ambiguous_size"] = measurement.get("ambiguous_size")
        individual = measurement.get("site_exposed_ms")
        if isinstance(individual, list) and len(individual) == len(group):
            row["example_exposed_ms"] = _number(individual[group.index(site)])
    if site["name"] in traces:
        row["grad_trace"] = traces[site["name"]]
    return row


def opportunities(index, target_overlap=None):
    """Offer both measured families and blocked structural leads, never double count."""
    if not index or not index.get("sites"):
        return {}
    target = (index.get("target_overlap") if target_overlap is None else target_overlap) or {}
    rows, sites = index["rows"], index["sites"]
    lookup = _lookup(rows)
    unique = {s["name"]: s for s in sites if lookup[0].get(s["name"])}
    traces = {name: t for name, s in unique.items()
              if site_kind(s) == _RS and (t := trace(rows, s, lookup))}
    capabilities = index.get("capabilities", {})
    anchors = {r["launch"] for r in capabilities.get("examples", [])
               if r.get("mode") == "grad_ready" and "launch" in r}
    records, assigned = [], set()
    for group, measurement in _measurement_groups(target, unique):
        records.append(_record(group, measurement, traces, anchors))
        assigned.update(s["name"] for s in group)
    remaining = defaultdict(list)
    for name, s in unique.items():
        if name not in assigned:
            remaining[(site_kind(s), s.get("phase"), _direct(s), s.get("output_bytes"))].append(s)
    records.extend(_record(group, {}, traces, anchors) for group in remaining.values())

    def order(row):
        return (row["exposed_ms"] is not None, row["exposed_ms"] or 0,
                row["max_output_bytes"] or 0, row["sites"])

    records.sort(key=order, reverse=True)
    # Protect a blocked gradient chain, a blocked hotspot and a directly
    # schedulable group even if one class dominates the measured top list.
    grad = next((r for r in records if unique[r["example"]]["launch"] in anchors), None)
    if not grad:
        grad = max((r for r in records if r.get("grad_trace", {}).get("intervening_matmul_backward")),
                   key=lambda r: (r["grad_trace"]["single_user_prep"], r["exposed_ms"] is not None,
                                  r["exposed_ms"] or 0, r["grad_trace"]["intervening_matmul_backward"]),
                   default=None)
    selected = [grad] if grad else []
    for blocked in (True, False):
        item = next((r for r in records if r["blocked"] == blocked), None)
        if item and item not in selected:
            selected.append(item)
    for row in records:
        if len(selected) >= _LIMIT:
            break
        if row not in selected:
            selected.append(row)
    return dict(records=selected, grad_ready=_grad_summary(rows, sites, traces, grad and grad["example"], lookup[0]),
                coverage=dict(rank=0, sites=len(sites), blocked=sum(not _direct(s) for s in sites),
                              groups=len(records), measured_sites=len(assigned),
                              confidence=target.get("confidence", "unknown") if assigned else "unknown",
                              rank_steps=target.get("rank_steps"), truncated=len(records) > len(selected)),
                limits="Times cover the whole family except example_exposed_ms. "
                       "Blocked means no direct schedule window. A matmul gap proves neither safety nor gain.")
