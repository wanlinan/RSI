"""Read-only evidence for jointly scheduling FSDP gradient reductions.

A ready gradient is not permission to move its reduction across another
collective or phase. Keep local schedule windows separate from opportunities
that require a verified distributed pass and all-rank protocol checks.
"""
from collections import Counter, defaultdict

from graph_rsi.tools.profiler import fx, liveness

_RS = "fsdp_reduce_scatter"
_LAYOUT = "aten.contiguous.default"
_PAD = "aten.constant_pad_nd.default"
_SCALE = "aten.mul.Tensor"


def _single_input(row, names):
    inputs = row.get("inputs")
    if row.get("inputs_count") == 1 and isinstance(inputs, list) and len(inputs) == 1:
        upstream = names.get(inputs[0])
        if upstream and upstream["position"] < row["position"]:
            return upstream
    return None


def _chain(rows, site, names):
    """Follow actual edges. A positional match or a truncated user list is insufficient."""
    i, w = site.get("launch"), site.get("wait")
    if type(i) is not int or type(w) is not int or not 0 <= i < w < len(rows):
        return None
    launch, wait = rows[i], rows[w]
    first_use = site.get("first_use")
    if (type(first_use) is not int or not w < first_use < len(rows)
            or not isinstance(wait.get("users"), list) or rows[first_use].get("name") not in wait["users"]):
        return None
    if (launch.get("name") != site.get("name") or launch.get("comm_type") != _RS
            or launch.get("target", "").removesuffix(".default") != "_c10d_functional.reduce_scatter_tensor"
            or wait.get("target", "").removesuffix(".default") != "_c10d_functional.wait_tensor"
            or launch.get("barrier") != "collective" or wait.get("barrier") != "wait"
            or _single_input(wait, names) is not launch):
        return None
    layout = _single_input(launch, names)
    if not layout or layout.get("target") != _LAYOUT:
        return None
    prep = [layout]
    node = _single_input(layout, names)
    if node and node.get("target") == _PAD:
        prep.insert(0, node)
        node = _single_input(node, names)
    if not node or node.get("target") != _SCALE:
        return None
    source = _single_input(node, names)
    if not source:
        return None
    chain = [source, node, *prep, launch, wait]
    if any(names.get(r.get("name")) is not r for r in chain):
        return None
    return chain


def _private(chain):
    for node, user in zip(chain[1:-1], chain[2:]):
        if node.get("users_count") != 1 or node.get("users") != [user["name"]]:
            return False
    return True


def _pure(row):
    # Index barrier classification also covers random ops, frees and opaque calls.
    return (row.get("op") == "call_function" and row.get("barrier", "?") is None
            and row.get("phase") == "backward" and row.get("recomputed") is False
            and row.get("comm_type") in (None, "?") and not row.get("writes") and "alias" in row
            and (row.get("mutable") is False or row.get("target") in ("operator.getitem", "_operator.getitem")))


def _verified_chain(chain):
    if not _pure(chain[0]):
        return False
    for row in chain[1:]:
        if (row.get("op") != "call_function" or row.get("recomputed") is not False
                or row.get("writes") or row.get("mutable") or row.get("fsdp_bucket_id") is not None):
            return False
    for row in chain[1:-2]:
        if row.get("mutable") is not False or row.get("phase") not in ("forward", "backward"):
            return False
        # Padding with a comm_type marker is an effect barrier in ordinary scheduling.
        if row.get("barrier", "?") is not None and not (
                row["target"] == _PAD and row.get("barrier") == "other_comm"
                and row.get("comm_type") == "fsdp_grad_pad"):
            return False
    return all(row.get("phase") == "backward" for row in chain[-2:])


def _local(rows, chain, depth):
    """Earliest motion of a private contiguous suffix, with every wait fixed."""
    at = len(chain) - 2
    while (at > 1 and chain[at - 1]["position"] + 1 == chain[at]["position"]
           and _pure(chain[at - 1])):
        at -= 1
    start = chain[at]["position"]
    dependency = chain[at - 1]
    left = start
    while left > max(dependency["position"] + 1, start - depth) and _pure(rows[left - 1]):
        left -= 1
    return left, start


def _ready(rows, chain, depth):
    """Compute immediately after gradient production, not permission to relocate."""
    left = chain[0]["position"] + 1
    end = left
    while end < min(chain[1]["position"], left + depth) and _pure(rows[end]):
        end += 1
    return left, end


def _window(groups, rows, chain, bounds, size, first_use):
    left, end = bounds
    work = [r for r in rows[left:end] if not r["alias"]]
    if not work:
        return False
    source, scale, *_, launch, wait = chain
    signature = tuple((r["target"], r["phase"], r.get("barrier")) for r in chain[1:-2])
    key = launch["fsdp_degree"], signature
    if key not in groups:
        groups[key] = dict(fsdp_degree=key[0], preparation=[list(x) for x in signature],
                           example_chain=[r["name"] for r in chain], targets=[], windows=[])
    group = groups[key]
    group["targets"].append(launch["name"])
    group["windows"].append([source["position"], scale["position"], launch["position"], wait["position"],
                             first_use, left, end, len(work), size])
    return True


def analyze(index, *, depth=8, budget_mib=256):
    """Group private reductions by preparation signature, never by guessed communicator.

    Depth is a node bound and budget_mib limits an estimated input + shard per
    reduction. Neither is a runtime prediction or a change to the acceptance gate.
    """
    if type(depth) is not int or depth < 1 or type(budget_mib) is not int or budget_mib < 1:
        raise ValueError("Positive integer depth and budget_mib required")
    rows = (index or {}).get("rows", [])
    sites = [s for s in (index or {}).get("sites", []) if s.get("kind") == _RS]
    counts = Counter(row.get("name") for row in rows)
    names = {r["name"]: r for i, r in enumerate(rows)
             if r.get("position") == i and r.get("name") not in (None, "", "?") and counts[r["name"]] == 1}
    indexed = Counter(s.get("name") for s in sites)
    local, special = {}, {}
    targets, ready = [], []
    blocked, gaps = Counter(), Counter()
    recognized = 0
    for site in sites:
        chain = _chain(rows, site, names)
        if not chain or indexed[site["name"]] != 1:
            blocked["incomplete_chain"] += 1
            continue
        recognized += 1
        source, *prep, launch, wait = chain
        degree = launch.get("fsdp_degree")
        if not _private(chain):
            blocked["shared_or_unverified_prepare"] += 1
            continue
        if wait["position"] != launch["position"] + 1:
            blocked["already_separated"] += 1
            continue
        if not _verified_chain(chain):
            blocked["effect_or_phase"] += 1
            continue
        if type(degree) is not int or not 1 < degree <= 65536:
            blocked["unknown_degree"] += 1
            continue
        full = fx._bytes(source, pad_to=degree)
        shard = site.get("output_bytes")
        if (not full or len(source["shape"]) >= 12 or (full != fx._bytes(source) and len(prep) != 3)
                or (shard is not None and shard != full // degree)):
            blocked["missing_or_inconsistent_shape"] += 1
            continue
        size = full + full // degree
        if size > (budget_mib << 20):
            blocked["over_probe_budget"] += 1
            continue
        if _window(local, rows, chain, _local(rows, chain, depth), size, site.get("first_use")):
            targets.append(launch["name"])
            continue
        reason = "preparation_phase" if any(r["phase"] != "backward" for r in prep) else "no_local_work"
        blocked[reason] += 1
        if _window(special, rows, chain, _ready(rows, chain, depth), size, site.get("first_use")):
            ready.append(launch["name"])
            gaps[reason] += 1
    return dict(strategy="fsdp_grad_early", rank=0, total=len(sites), recognized=recognized,
                depth=depth, budget_mib=budget_mib, targets=targets, groups=list(local.values()),
                blocked=dict(blocked), readiness=dict(targets=ready, groups=list(special.values()),
                    reasons=dict(gaps), requires_group_verification=True,
                    scope="After source only. Not valid for ordinary schedule. Verify an upstream distributed "
                          "pass, alias lifetimes, downstream reductions and the full all-rank protocol."),
                preparation_columns=["target", "phase", "barrier"],
                window_columns=["source", "scale", "launch", "wait", "first_use",
                                "compute_start", "compute_end_exclusive", "non_alias_ops", "input_plus_shard_bytes"],
                limitations="Rank-zero FX positions only. Local windows move the contiguous private suffix "
                            "[compute_end_exclusive,launch] before compute_start, keeping waits in place. "
                            "Groups describe topology, not communicator membership. Size uses gradient dtype, "
                            "not peak HBM. Verify arguments, group identity, exact hits, order and liveness on every rank.")


def inspect_plan(rows, picks):
    """Trace every producer and first consumer, then check the full planned permutation."""
    inputs, users = fx._edges(rows)
    insertion, moved, detail = defaultdict(list), set(), []
    for pick in picks:
        i, first, dest, fence = (pick[k] for k in ("launch", "start", "end", "stop"))
        chain = list(range(first, i+2))
        if (not 0 < dest < fence <= first < i or moved.intersection(chain)
                or inputs[first] != [dest-1] or any(users[j] != [j+1] for j in chain[:-1])):
            raise ValueError("Broken gradient chain or preparation interval")
        insertion[dest].extend(chain[:-1])
        insertion[fence].append(i+1)
        moved.update(chain)
        root = dest-1
        path = []
        while len(path) < 16:
            link = rows[root]
            path.append([root, fx._symbol(link["target"]), link.get("aliases")])
            if (link.get("mutable") or link.get("writes") or link.get("impure")
                    or link.get("recomputed") or link["phase"] != "backward"):
                raise ValueError("Unsafe gradient source")
            if link.get("aliases") is False and link["target"] not in (
                    "operator.getitem", "_operator.getitem", "aten._unsafe_view.default", "aten.view.default",
                    "aten.t.default", "aten.transpose.int", "aten.detach.default"):
                break
            if len(inputs[root]) != 1 or len(users[root]) != 1:
                raise ValueError("Ambiguous gradient provenance")
            root = inputs[root][0]
        else:
            raise ValueError("Unresolved alias chain")
        follow = []
        cursor = i+1
        for _ in range(8):
            if len(users[cursor]) != 1:
                break
            cursor = users[cursor][0]
            node = rows[cursor]
            follow.append([cursor, fx._symbol(node["name"]), fx._symbol(node["target"])])
            if node["op"] == "output":
                break
        shape = rows[dest-1].get("shape")
        if not isinstance(shape, list) or not all(type(n) is int for n in shape):
            raise ValueError("Unknown gradient shape")
        detail.append([i, fx._symbol(rows[i]["name"]), path, shape[:12], fx._symbol(rows[dest-1]["dtype"]),
                       first, rows[first]["args"][1], rows[i-2]["args"][1]["tuple"] if i-first == 3 else [],
                       rows[i-1].get("aliases"), ["sum", rows[i]["fsdp_degree"], fx._symbol(rows[i]["comm_group"])], i+1, dest, fence, follow])
    # The launch's private chain and wait are moved intact. Preserve the order
    # of every stationary node, including post-reduction AllReduce consumers.
    order = []
    for pos in range(len(rows)):
        order.extend(insertion[pos])
        if pos not in moved:
            order.append(pos)
    if len(order) != len(rows) or len(set(order)) != len(order):
        raise ValueError("Duplicated or missing node")
    new_pos = {v: k for k, v in enumerate(order)}
    if any(new_pos[j] >= new_pos[i] for i, deps in enumerate(inputs) for j in deps):
        raise ValueError("Gradient plan reverses an edge")
    for pick in picks:
        i = pick["launch"]
        if (order[new_pos[i]+1:new_pos[i+1]] != list(range(pick["end"], pick["stop"]))
                or new_pos[i+1] >= min(new_pos[j] for j in users[i+1])):
            raise ValueError("Gradient wait crosses its consumer or another chain")
    risk = liveness.compare(rows, [rows[i] for i in order])
    if risk["potential_read_after_free"]:
        raise ValueError("Possible read after free")
    return dict(columns=["launch", "name", "source_to_allocation_index_target_alias", "source_shape",
                         "source_dtype", "scale_at", "factor", "zero_pad", "contiguous_may_alias",
                         "reduce_degree_group", "old_wait", "insert_before", "wait_before", "consumers"],
                members=detail, topological_edges=sum(map(len, inputs)), all_nodes=len(order),
                possible_read_after_free=risk["potential_read_after_free"],
                scope="Projected order only. Unchanged scaling, zero padding, layout and reduction arguments. "
                      "Exclusive preparation, first use and dependencies checked on the supplied dump. "
                      "Actual wire order, aliasing, idempotence, memory and numerical behavior need live checks.")


def projections(rows, options):
    """Produce rank-zero audits only for the native plans advertised by this graph."""
    from graph_rsi.tools.graph.grad_overlap import plan
    plans, result = {}, {}
    for opt in options:
        if opt.get("mode") != "grad_ready" or opt["sites"] < 2:
            continue
        depth, budget = opt["depth"], opt["budget_mib"]
        if depth not in plans:
            plans[depth] = plan(rows, 256 << 20, depth)
        picks = [s for s in plans[depth] if s["size"] <= budget << 20]
        if sorted(s["launch"] for s in picks) != sorted(opt["launches"]):
            raise ValueError("Inconsistent native gradient plan")
        try:
            result[f"grad_ready_{budget}_{depth}"] = inspect_plan(rows, picks)
        except ValueError as exc:
            result[f"grad_ready_{budget}_{depth}"] = dict(blocked=str(exc))
    return result
