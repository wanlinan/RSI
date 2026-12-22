"""Move private terminal FSDP gradient chains, with a world-checked wire order.

Only for the static HP graph. Each eligible gradient comes from fresh storage,
not an input, a shared alias or a recomputed value. Its private scaling and
packing are preserved verbatim. The new wait always precedes the next effect.
"""
import hashlib
import json
import math

from graph_rsi.tools.profiler import fx

_RS = "_c10d_functional.reduce_scatter_tensor"
_CONTIG = "aten.contiguous.default"
_GET = ("operator.getitem", "_operator.getitem")
_WINDOWS = (8, 24, 64, 128)


def _fresh(rows, inputs, users, i):
    # Prove exclusive ownership back to a fresh tensor. getitem is accepted
    # only for one distinct output of an allocating matmul.
    for _ in range(16):
        r = rows[i]
        op = r["target"]
        if (len(users[i]) != 1 or fx._phase(r) != ("backward", False)
                or r.get("comm_type") or r.get("impure") or r.get("writes")):
            return False
        if op in _GET:
            args = r.get("args", [])
            if len(inputs[i]) != 1 or len(args) != 2 or type(args[1]) is not int or args[1] < 0:
                return False
            root = inputs[i][0]
            parent = rows[root]
            if (parent["target"] not in ("aten.matmul_backward.default", "npu.npu_grouped_matmul.default")
                    or parent.get("mutable") is not False or parent.get("aliases") is not False
                    or fx._phase(parent) != ("backward", False)):
                return False
            indices = []
            for j in users[root]:
                args = rows[j].get("args", [])
                if rows[j]["target"] not in _GET or len(args) != 2 or type(args[1]) is not int or args[1] < 0:
                    return False
                indices.append(args[1])
            return len(indices) == len(set(indices))
        if fx._barrier(r):
            return False
        if op in ("aten.view.default", "aten._unsafe_view.default", "aten.t.default",
                  "aten.transpose.int", "aten.detach.default") and len(inputs[i]) == 1:
            i = inputs[i][0]
            continue
        return r.get("aliases") is False and op in (
            "aten.clone.default", "aten._to_copy.default", "aten.sum.dim_IntList",
            "aten.cat.default", "aten.stack.default", "aten.embedding_dense_backward.default",
            "aten.mm.default", "aten.bmm.default", "aten.add.Tensor", "aten.mul.Tensor")
    return False


def _chain(rows, inputs, users, i):
    r = rows[i]
    if i < 3 or i + 1 >= len(rows):
        return None
    wait = rows[i+1]
    degree = r.get("fsdp_degree")
    args = r.get("args", [])
    if (r["target"].removesuffix(".default") != _RS or len(args) != 4 or args[1] != "sum"
            or type(degree) is not int or degree < 2 or args[2] != degree
            or not isinstance(args[3], str) or args[3] != r.get("comm_group")
            or type(r.get("state_idx")) is not int or not isinstance(r.get("param_name"), str)
            or wait["target"].removesuffix(".default") != fx._WAIT
            or any(fx._phase(n) != ("backward", False) for n in (r, wait, rows[i-1]))
            or rows[i-1]["target"] != _CONTIG or len(rows[i-1].get("args", [])) != 1
            or not users[i+1]):
        return None
    pad = rows[i-2].get("comm_type") == "fsdp_grad_pad"
    start = i - (3 if pad else 2)
    mul = rows[start]
    factors = mul.get("args", [])
    if (mul["target"] != "aten.mul.Tensor" or len(factors) != 2 or type(factors[1]) not in (float, int)
            or not math.isfinite(factors[1]) or mul.get("comm_type") or len(inputs[start]) != 1):
        return None
    for j in range(start, i+2):
        n = rows[j]
        if (n.get("fsdp_bucket_id") is not None or n.get("recomputed") or n.get("kwargs")
                or n.get("op") != "call_function" or n.get("impure") or n.get("mutable")
                or n.get("writes") or (j < i+1 and users[j] != [j+1])
                or (j > start and inputs[j] != [j-1])):
            return None
    src = inputs[start][0]
    data = rows[src]
    if not _fresh(rows, inputs, users, src):
        return None
    shape = data.get("shape")
    if not shape or data.get("dtype") not in ("torch.bfloat16", "torch.float16", "torch.float32"):
        return None
    size = fx._bytes(data, pad_to=degree)
    if not size:
        return None
    extra = -shape[0] % degree
    if bool(extra) != pad:
        return None
    if pad:
        padding = rows[i-2]
        expected = {"tuple": [0, 0] * (len(shape)-1) + [0, extra]}
        if (padding["target"] != "aten.constant_pad_nd.default"
                or padding.get("args", [])[1:] != [expected]):
            return None
    # One communication input + output at a time. The allocator may keep
    # previous results live. Count all packed inputs and layout temporaries
    # separately from outputs so the planning view can show both costs.
    return dict(launch=i, start=start, end=src+1, size=size + size//degree,
                output=size//degree, transient=size * (2 + int(pad)))


def plan(rows, cap, depth):
    """Return a data-only plan. end is the insertion point, stop the wait fence."""
    inputs, users = fx._edges(rows)
    launches = [i for i, r in enumerate(rows) if r.get("comm_type") == "fsdp_reduce_scatter"]
    if not launches:
        return []
    # Restrict the old sites to the terminal reduction suffix. Never move a
    # gradient across its consumers or across the forward/backward transition.
    first = launches[0]
    tail = first - (3 if first >= 3 and rows[first-2].get("comm_type") == "fsdp_grad_pad" else 2)
    last_forward = max((i for i, r in enumerate(rows[:tail]) if r.get("phase") != "backward"), default=-1)
    candidates = []
    for i in launches:
        site = _chain(rows, inputs, users, i)
        if site and last_forward < site["end"]-1 < tail-1:
            candidates.append(site)
    candidates.sort(key=lambda item: item["end"])
    result = []
    for j, s in enumerate(candidates):
        start = s["end"]
        limit = candidates[j+1]["end"] if j+1 < len(candidates) else tail
        stop = start
        work = 0
        for k in range(start, min(start + _WINDOWS[depth-1], limit)):
            r = rows[k]
            if fx._phase(r) != ("backward", False) or fx._barrier(r):
                break
            stop = k+1
            work += int(not fx._alias(r))
        if work and s["size"] <= cap:
            result.append(dict(s, stop=stop))
    return result


def _local_report(rows, selected):
    """Describe both collective interleaving and each concrete group assignment."""
    import torch.distributed as dist
    from torch.distributed.distributed_c10d import _resolve_process_group
    groups = {}
    projection = []
    advances = {s["launch"]: s for s in selected}
    waits = {s["launch"]+1: s["stop"] for s in selected}
    # Collectives wholly preceding the new and original chains never cross
    # them. In particular the forward graph contains legacy c10d operations
    # with opaque process-group objects, not functional string group names.
    left = min((s["end"] for s in selected), default=len(rows))
    for i in range(left, len(rows)):
        r = rows[i]
        if not r["target"].startswith(fx._COMM):
            continue
        move = advances.get(i)
        group = None
        if r["target"].removesuffix(".default") != fx._WAIT:
            group = r["args"][-1]
            if not isinstance(group, str) or group != r.get("comm_group", group):
                raise ValueError("Unknown process group")
            if group not in groups:
                groups[group] = tuple(dist.get_process_group_ranks(_resolve_process_group(group)))
            if r.get("comm_type") in fx._FSDP and len(groups[group]) != r["fsdp_degree"]:
                raise ValueError("Gradient group degree mismatch")
        # Positions can differ. Compare projected wire ordinals, including
        # waits. At a shared anchor insert the previous wait before the launch.
        position = move["end"] if move else waits.get(i, i)
        record = (len(projection), r["target"], r.get("comm_type"), r.get("state_idx"),
                  r.get("param_name"), move["size"] if move else None)
        projection.append((position, 0 if i in waits else 1, record, group))
    projection.sort()
    wire = [r for _, _, r, _ in projection]
    signature = hashlib.sha256(json.dumps(wire).encode()).hexdigest()
    sites = [g for _, _, _, g in projection if g is not None]
    return dict(signature=signature, groups=groups, sites=sites)


def _check_reports(reports):
    if any(report.get("failed") for report in reports):
        raise ValueError("Gradient schedule local planning or group resolution failed")
    for report in reports:
        if (report["signature"] != reports[0]["signature"]
                or len(report["sites"]) != len(reports[0]["sites"])):
            raise ValueError("Gradient schedule disagreement")
    # Logical names may repeat on disjoint TP slices. Check the actual group
    # at every wire position, not just an unordered roster of all local groups.
    for rank, report in enumerate(reports):
        for index, name in enumerate(report["sites"]):
            members = report["groups"].get(name, ())
            if (rank not in members or len(set(members)) != len(members)
                    or any(not 0 <= m < len(reports) or reports[m]["sites"][index] != name
                           or reports[m]["groups"].get(name) != members for m in members)):
                raise ValueError("Gradient communication group membership mismatch")


def _validated_plan(gm, cap, depth):
    """Every rank votes, even if local planning or group lookup failed."""
    import torch.distributed as dist
    from graph_rsi.tools.graph.codepass import _graph
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        raise ValueError("Gradient overlap requires distributed validation")
    reports = [None] * dist.get_world_size()
    try:
        rows = _graph(gm)
        selected = plan(rows, cap, depth)
        local = _local_report(rows, selected)
    except Exception:
        local = dict(failed=True)
        selected = []
    dist.all_gather_object(reports, local)
    _check_reports(reports)
    return selected


def apply(gm, cap, depth):
    if gm.meta.get("graph_rsi_grad_ready"):
        return
    selected = _validated_plan(gm, cap, depth)
    if not selected:
        return
    nodes = list(gm.graph.nodes)
    insert = {}
    moved = set()
    for site in selected:
        launch = site["launch"]
        chain = nodes[site["start"]:launch+1]
        wait = nodes[launch+1]
        insert.setdefault(site["end"], []).extend(chain)
        insert.setdefault(site["stop"], []).append(wait)
        moved.update([*chain, wait])
    expected = []
    pending = []
    for i, node in enumerate(nodes):
        # The original first preparation can itself be selected. Resolve
        # insertion points against the next stationary node in that case.
        pending.extend(insert.get(i, []))
        if node in moved:
            continue
        for new in pending:
            node.prepend(new)
            expected.append(new)
        pending.clear()
        expected.append(node)
    gm.graph.lint()
    if list(gm.graph.nodes) != expected:
        raise ValueError("Unexpected gradient rewrite order")
    gm.meta["graph_rsi_grad_ready"] = True
