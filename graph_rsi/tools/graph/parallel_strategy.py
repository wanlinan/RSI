"""Joint strategies for the two-role NPU controller. No training or scoring here."""
from __future__ import annotations

import ast
import re
from collections import Counter, defaultdict

from graph_rsi.tools.graph import ep_strategy, fsdp_strategy, opportunities


def _families(index):
    """Propose similar intervals, never infer a common communicator from a shape."""
    rows = index["rows"]
    groups = defaultdict(list)
    for s in index["sites"]:
        a, b = s["launch"], s["wait"]
        if not (0 <= a < b < len(rows)):
            continue
        if s.get("advance_compute", 0):
            start, end, move = s["earliest_start"], a, "advance"
        elif s.get("delay_compute", 0):
            start, end, move = b + 1, s["latest_wait"] + 1, "delay"
        else:
            continue
        kind = opportunities.kind(s)
        if "all_to_all" in kind or not 0 <= start < end <= len(rows):
            continue  # EP needs routing, split and inverse evidence.
        window = rows[start:end]
        if any(n.get("barrier") or n.get("mutable") or n.get("impure")
               or "_assert" in n.get("target", "") for n in window):
            continue
        key = (kind, s.get("phase"), s.get("output_bytes"), move,
               tuple(n.get("target") for n in window))
        groups[key].append(s["name"])
    for (kind, phase, size, move, ops), names in groups.items():
        if len(names) > 1:
            yield names, dict(family=kind, phase=phase, output_bytes=size, move=move,
                              window_nodes=len(ops))


def _native_options(index, fsdp):
    # Old indexes have a budget, count and representative but no member list.
    # Bind only when the independent dependency analysis can account for them.
    sites = {s["launch"]: s for s in index["sites"] if s.get("kind") == "fsdp_reduce_scatter"}
    choices = [o for o in index.get("capabilities", {}).get("options", [])
               if o.get("mode") == "grad_ready" and o.get("sites", 0) >= 2]
    for opt in sorted(choices, key=lambda o: (-o["budget_mib"], o["depth"])):
        depth, budget = opt["depth"], opt["budget_mib"]
        launches = opt.get("launches")
        if launches is None:
            launches = [w[2] for g in fsdp["readiness"]["groups"] for w in g["windows"]
                        if w[-1] <= budget * (1 << 20)]
        if (depth in (1, 2, 3, 4) and len(launches) == len(set(launches)) == opt["sites"] and opt["launch"] in launches
                and all(i in sites for i in launches)):
            args = dict(mode="grad_ready", budget_mib=budget, depth=depth)
            yield [sites[i]["name"] for i in sorted(launches)], sites[opt["launch"]]["name"], args


def inventory(index, family=""):
    """Describe the whole parent graph, including unpaired and blocked collectives.

    A family describes source semantics, not communicator membership. In particular,
    an AllToAll or AllReduce alone is insufficient evidence of EP or TP.
    """
    if not isinstance(family, str):
        raise ValueError("Expected a family from the current strategy map")
    sites = {s["launch"]: s for s in index["sites"]}
    families, members = {}, []
    for position, row in enumerate(index["rows"]):
        site = sites.get(position)
        if site is None and row.get("barrier") != "collective":
            continue
        s = site or {}
        kind = next((k for k in (row.get("comm_type"), s.get("kind")) if k and k != "?"), None)
        key = kind or "unclassified:" + row["target"]
        phase = row.get("phase") or s.get("phase") or "?"
        info = families.setdefault(key, dict(total=0, indexed=0, advance=0, delay=0, phases={}))
        info["total"] += 1
        info["indexed"] += site is not None
        info["advance"] += bool(s.get("advance_compute"))
        info["delay"] += bool(s.get("delay_compute"))
        info["phases"][phase] = info["phases"].get(phase, 0) + 1
        if key == family:
            # Keep FX positions, not predicted timings. Neighbouring nodes can be
            # inspected by name, even for unpaired sites without a legal move.
            window = {k: s.get(k) for k in (
                "wait", "first_use", "earliest_start", "latest_wait", "output_bytes",
                "advance_compute", "delay_compute", "advance_stop", "delay_stop")}
            members.append(dict(name=row["name"], launch=position, phase=phase,
                                inputs=row.get("inputs", []), indexed=site is not None, **window))
    if family:
        if family not in families:
            raise ValueError("Unknown family on this parent")
        return dict(family=family, members=members)
    return dict(total=sum(v["total"] for v in families.values()), indexed=len(sites), families=families,
                basis="Rank 0 FX only. Indexed = paired launch/wait. Advance/delay count static windows. "
                      "No proof of shared communicator, legal joint movement or measured overlap.")


def catalog(index, autonomous):
    """Return small role data plus controller-only exact membership."""
    sites = {s["name"]: s for s in index["sites"]}
    fsdp = fsdp_strategy.analyze(index)
    ep = ep_strategy.analyze(index)
    choices, bindings = {}, {}

    def add(key, names, primary=None, **extra):
        if len(names) < 2 or len(set(names)) != len(names) or not all(n in sites for n in names):
            return
        choices[key] = dict(anchor=primary or names[0], count=len(names), **extra)
        bindings[key] = list(names)

    if not autonomous:
        for names, primary, args in _native_options(index, fsdp):
            depth, budget = args["depth"], args["budget_mib"]
            label = f"grad_ready_{budget}_{depth}"
            if not index.get("gradient_audits", {}).get(label, {}).get("blocked"):
                add(label, names, primary, native=args, max_window_nodes=(8, 24, 64, 128)[depth-1])
    add("fsdp_grad_early", fsdp["targets"])
    if not ep["gaps"] and not ep["requires_new_protocol"]:
        add("ep_chunk_overlap", ep["targets"])
    for j, part in enumerate(ep["expert_weight_prefetch"]):
        add(f"fsdp_expert_weight_{j}", part["targets"], output_bytes=part["bytes_per_weight"])
    for names, desc in _families(index):
        if names not in bindings.values():
            add("family_" + str(sites[names[0]]["launch"]), names, **desc)

    strategy = dict(priority=["fsdp_grad_early", "ep_chunk_overlap"], choices=choices,
                    fsdp=dict(total=fsdp["total"], recognized=fsdp["recognized"],
                              ordinary_schedule=len(fsdp["targets"]), blocked=fsdp["blocked"],
                              prepared=len(fsdp["readiness"]["targets"]),
                              requires_group_verification=True), ep=ep,
                    scope="Rank-zero candidates. Exact group coverage required. No inference of speedup.")
    if len(fsdp["targets"]) >= 2:
        strategy["fsdp"]["local_groups"] = fsdp["groups"]
        strategy["fsdp"]["window_columns"] = fsdp["window_columns"]
    if not autonomous and any("native" in o for o in choices.values()):
        strategy["gradient_api"] = (
            "Only the literal reviewed grad_ready request, kind=rewrite. Private scale, optional pad, "
            "layout and ReduceScatter move together. Live group validation is mandatory.")
    return strategy, bindings


def bind(index, autonomous, scope):
    """Resolve the Lead's declared scope against the current parent at submission.

    An FX name alone identifies either a computation or a single launch. Explicit
    launch lists can span layers and families. Only named strategies need a catalog.
    """
    from graph_rsi.tools.graph.window_index import operator_window

    if not index or not isinstance(scope, dict) or set(scope) - {"anchor", "strategy_group", "member_names"}:
        raise ValueError("Expected a scope on the current FX index")
    anchor = scope.get("anchor")
    key = scope.get("strategy_group", "")
    names = scope.get("member_names", [])
    if (not isinstance(key, str) or not isinstance(names, list)
            or any(not isinstance(n, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]{0,99}", n)
                   for n in [anchor, *names])):
        raise ValueError("Use exact FX names and an optional list of launch names")
    if names and key not in ("", "custom"):
        raise ValueError("Named strategies and operator anchors do not take member_names")

    rows = index["rows"]
    sites = {s["name"]: s for s in index["sites"]}
    row_counts = Counter(r["name"] for r in rows)
    launch_counts = Counter(s["launch"] for s in index["sites"])
    if key == "operator" or (not key and not names and anchor not in sites):
        region = operator_window(index, anchor) if anchor not in sites and row_counts[anchor] == 1 else None
        i = region["node"].get("position") if region else None
        if (type(i) is not int or not 0 <= i < len(rows) or launch_counts[i]
                or rows[i]["name"] != anchor):
            raise ValueError("Expected an unambiguous computation in the current FX graph")
        return None

    option, ep = {}, None
    if key in ("", "custom"):
        key, names = "custom", names or [anchor]
    else:
        menu, bindings = catalog(index, autonomous)
        if key not in bindings:
            raise ValueError("Named strategy unavailable on the current parent")
        names, option, ep = bindings[key], menu["choices"][key], menu["ep"]
    site_counts = Counter(s["name"] for s in index["sites"])
    if (anchor not in names or len(set(names)) != len(names)
            or any(site_counts[n] != 1 or row_counts[n] != 1 for n in names)):
        raise ValueError("Declare distinct indexed launches including the anchor")
    members = [sites[n] for n in names]
    for site in members:
        i = site["launch"]
        if (type(i) is not int or not 0 <= i < len(rows) or launch_counts[i] != 1
                or type(rows[i].get("position")) is not int or rows[i]["position"] != i
                or rows[i]["name"] != site["name"]):
            raise ValueError("Ambiguous or stale launch position")
    group = _group(index, key, anchor, members, option, ep)
    if not autonomous and group["kind"] == "schedule":
        group["allow_native_schedule"] = True
    return group


def select(index, strategy, bindings, plan):
    """One anchor for the frozen device API, one whole strategy for the reviewers."""
    key = plan.get("strategy_group")
    query = plan["query"]
    sites = {s["name"]: s for s in index["sites"]}
    explicit = plan.get("member_names", "-")
    if key != "custom" and explicit != "-":
        raise ValueError("member_names is only for custom groups")
    if key == "operator":
        from graph_rsi.tools.graph.window_index import operator_window
        if query in sites or not operator_window(index, query):
            raise ValueError("operator requires a computation, not a collective")
        return None
    if key == "custom":
        names = [n.strip() for n in explicit.split(",")]
    elif key in bindings:
        names = bindings[key]
    else:
        raise ValueError("Select a strategy_group in parallel_strategies.choices")
    if (len(names) < 2 or len(set(names)) != len(names) or query not in names
            or any(n not in sites for n in names)):
        raise ValueError("Joint strategies require two or more distinct indexed launches including query")
    if plan.get("focus", "comm") != "comm":
        raise ValueError("A joint communication strategy needs focus=comm")
    return _group(index, key, query, [sites[n] for n in names], strategy["choices"].get(key, {}), strategy.get("ep"))


def _group(index, key, query, members, option, ep):
    """Bind the same EP and gradient evidence for named and Lead-selected groups."""
    members = sorted(members, key=lambda m: m["launch"])
    positions = [m["launch"] for m in members]
    if len(set(positions)) != len(members):
        raise ValueError("Ambiguous launch aliases")
    # Older site projections may omit the target. Check the FX row as well.
    exchanges = set()
    for site in members:
        row = index["rows"][site["launch"]]
        tags = site.get("target"), site.get("kind"), row.get("target"), row.get("comm_type")
        if any("alltoall" in str(tag).lower().replace("_", "") for tag in tags):
            exchanges.add(site["name"])
    if exchanges:
        if ep is None:
            ep = ep_strategy.analyze(index)
        if ep["gaps"] or ep["requires_new_protocol"] or not exchanges <= set(ep["targets"]):
            raise ValueError("EP chunks require existing independent exchanges and inverse-routing evidence")
    group = dict(id=key, anchor=query, targets=[index["rows"][i]["name"] for i in positions], positions=positions)
    if "native" in option:
        group["native"] = option["native"]
        group["kind"] = "rewrite"
        audit = index.get("gradient_audits", {}).get(key)
        if audit is not None:
            entries = audit.get("members", [])
            if (audit.get("blocked") or not isinstance(entries, list)
                    or any(not isinstance(row, list) or not row or type(row[0]) is not int for row in entries)
                    or sorted(row[0] for row in entries) != positions
                    or any(len(row) > 1 and row[1] != index["rows"][row[0]]["name"] for row in entries)):
                raise ValueError("Incomplete gradient producer and consumer evidence")
            group["rank_zero_audit"] = audit
        group["request_form"] = ("from graph_rsi.comm_pass import optimize_communication\n"
                                 "def rewrite(gm):\n    optimize_communication(gm, "
                                 + ", ".join(f"{k}={v!r}" for k, v in group["native"].items()) + ")")
    else:
        group["kind"] = "schedule"
        group["windows"] = [{k: m.get(k) for k in ("name", "launch", "wait", "first_use",
                              "earliest_start", "latest_wait", "phase", "output_bytes")} for m in members]
    return group


def check_source(group, author):
    from graph_rsi.tools.graph.comm_pass import request
    if author["kind"] != group["kind"]:
        raise ValueError("Candidate kind and selected strategy disagree")
    native = request(ast.parse(author["source"].removeprefix("\ufeff")))
    if (native and group.get("allow_native_schedule") and group["kind"] == "schedule"
            and native["mode"] in ("prefetch", "cross_layer", "async_wait")):
        return  # These reorder existing launches and must still pass exact replay coverage.
    if native != group.get("native"):
        raise ValueError("Native mode, depth and budget must match the reviewed strategy")


def check_hits(group, replay):
    """Reject partial success, unplanned effects and repeated sites before submission."""
    field = "planned_launches" if group.get("native") else "affected_launches"
    actual = replay.get(field)
    wanted = group["positions"]
    if (not isinstance(actual, list) or any(type(i) is not int for i in actual)
            or ("planned_launches" in replay and "affected_launches" in replay)
            or not actual or len(set(actual)) != len(actual) or sorted(actual) != wanted):
        return dict(reason="strategy_coverage_mismatch", strategy=group["id"], expected=len(wanted),
                    got=len(actual) if isinstance(actual, list) else 0)
    return None
