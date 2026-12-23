"""Joint strategies for the two-role NPU controller. No training or scoring here."""
from __future__ import annotations

import ast
from collections import defaultdict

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
    members = [sites[n] for n in names]
    exchanges = {s["name"] for s in members if "all_to_all" in s.get("target", "")}
    if exchanges and (strategy["ep"]["gaps"] or strategy["ep"]["requires_new_protocol"]
                      or not exchanges <= set(strategy["ep"]["targets"])):
        raise ValueError("EP chunks require existing independent exchanges and inverse-routing evidence")
    if plan.get("focus", "comm") != "comm":
        raise ValueError("A joint communication strategy needs focus=comm")
    positions = sorted(m["launch"] for m in members)
    if len(set(positions)) != len(names):
        raise ValueError("Ambiguous launch aliases")
    option = strategy["choices"].get(key, {})
    group = dict(id=key, anchor=query, targets=[index["rows"][i]["name"] for i in positions], positions=positions)
    if "native" in option:
        group["native"] = option["native"]
        group["kind"] = "rewrite"
        audit = index.get("gradient_audits", {}).get(key)
        if audit is not None:
            if audit.get("blocked") or sorted(row[0] for row in audit["members"]) != positions:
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
    from graph_rsi.legacy.comm_pass import request
    if author["kind"] != group["kind"]:
        raise ValueError("Candidate kind and selected strategy disagree")
    native = request(ast.parse(author["source"].removeprefix("\ufeff")))
    if native != group.get("native"):
        raise ValueError("Native mode, depth and budget must match the reviewed strategy")


def check_hits(group, replay):
    """Reject partial success, unplanned effects and repeated sites before submission."""
    field = "planned_launches" if group.get("native") else "affected_launches"
    actual = replay.get(field)
    wanted = group["positions"]
    if (not isinstance(actual, list) or any(type(i) is not int for i in actual)
            or sorted(actual) != wanted):
        return dict(reason="strategy_coverage_mismatch", strategy=group["id"], expected=len(wanted),
                    got=len(actual) if isinstance(actual, list) else 0)
    return None
