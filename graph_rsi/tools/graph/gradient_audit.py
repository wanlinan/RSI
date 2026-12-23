"""Project the approved FSDP primitive on recorded FX rows without calling an agent layer."""
from collections import defaultdict

from graph_rsi.tools.profiler import fx, liveness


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
