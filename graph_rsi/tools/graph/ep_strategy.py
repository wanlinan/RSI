"""Dataflow evidence for expert dispatch, grouped compute and return on rank zero.

Changing a collective's split vector or number of launches is *not* scheduling.
Only expose existing, separately dispatched chunks for a schedule proposal.
"""
from collections import Counter, defaultdict


_A2A = {"_c10d_functional.all_to_all_single", "_c10d_functional_autograd.all_to_all_single"}
_WAIT = "_c10d_functional.wait_tensor"
_GMM = "npu.npu_grouped_matmul"


def plan_chunks(send_counts, recv_counts, chunks=2):
    """Validate peer counts and plan consecutive slices in each peer's packed buffer.

    Inputs are observations in process-group rank order. Return one list per
    launch, including empty slices. Combine exchanges send and receive offsets.
    This arithmetic cannot establish runtime support for zero-sized exchanges.
    """
    n = len(send_counts)
    if type(chunks) is not int or chunks < 2 or n < 2:
        raise ValueError("Expected multiple peers and chunks")
    for matrix in (send_counts, recv_counts):
        if len(matrix) != n or any(len(row) != n or any(type(x) is not int or x < 0 for x in row)
                                   for row in matrix):
            raise ValueError("Expected a square matrix of nonnegative token counts")
    result = [[] for _ in range(chunks)]
    dst_offsets = [0] * n
    for src, row in enumerate(send_counts):
        src_offset = 0
        for dst, total in enumerate(row):
            if recv_counts[dst][src] != total:
                raise ValueError("Inconsistent peer split sizes")
            base, tail = divmod(total, chunks)
            for i, calls in enumerate(result):
                size = base + (i < tail)
                calls.append(dict(src=src, dst=dst, count=size, send_offset=src_offset,
                                  recv_offset=dst_offsets[dst]))
                src_offset += size
                dst_offsets[dst] += size
    return result


def _op(row):
    return row.get("target", "").removesuffix(".default")


def _inputs(row):
    edges = row.get("inputs")
    if isinstance(edges, list) and len(edges) == row.get("inputs_count", len(edges)) and "?" not in edges:
        return edges
    return []


def _trace(nodes, name):
    """Walk the local compute DAG; stop at every communication boundary."""
    stack, seen = [name], set()
    while stack:
        key = stack.pop()
        if key in seen or key not in nodes:
            continue
        seen.add(key)
        row = nodes[key]
        args = _inputs(row)
        if _op(row) == _WAIT:
            # Some EP count exchanges have a second explicit wait on
            # the already waited tensor. Never recurse into the send.
            if len(args) == 1 and _op(nodes.get(args[0], {})) == _WAIT:
                stack.extend(args)
        elif row.get("barrier") not in ("collective", "other_comm", "storage_free"):
            stack.extend(args)
    return seen


def _branch(nodes, waits, combine):
    # The same permutation indexes dispatched tokens and restores the GMM
    # results before the return exchange. An embedding A2A lacks this path.
    inputs = _inputs(combine)
    if not inputs:
        return None
    inverse = nodes.get(inputs[0], {})
    undo = _inputs(inverse)
    if _op(inverse) not in ("aten.index_put_", "aten.index_put") or len(undo) < 3:
        return None
    output = _trace(nodes, undo[2])
    routes = [k for k in output if _op(nodes[k]) == "aten.index.Tensor"
              and not nodes[k].get("recomputed") and _inputs(nodes[k])[1:] == [undo[1]]]
    if len(routes) != 1 or _inputs(nodes[routes[0]])[0] not in waits:
        return None
    dispatch = waits[_inputs(nodes[routes[0]])[0]]
    phase = dispatch.get("phase")
    args = _inputs(dispatch)
    if not args or phase not in ("forward", "backward") or phase != combine.get("phase"):
        return None
    gmms = sorted((k for k in output if _op(nodes[k]) == _GMM and nodes[k].get("phase") == phase
                   and routes[0] in _trace(nodes, k)), key=lambda k: nodes[k]["position"])
    if not gmms:
        return None
    splits = args[1:]
    middle = len(splits) // 2
    inverse_splits = bool(middle and len(splits) % 2 == 0 and inputs[1:] == splits[middle:] + splits[:middle])
    # FX inputs are unique node edges, not the original split list. Literal
    # counts, repetitions and process-group IDs can be missing in this view.
    labels = [waits[w]["name"] for w in _trace(nodes, undo[1]) if w in waits
              and _inputs(waits[w])[1:] == splits]
    counts = {waits[w]["name"] for key in splits[:middle] for w in _trace(nodes, key) if w in waits}
    return dict(phase=phase, dispatch=dispatch["name"], combine=combine["name"], grouped_matmul=gmms,
                permutation=undo[1], inverse=inverse["name"], split_nodes=splits,
                reversed_split_edges=inverse_splits, expert_ids=labels[0] if len(labels) == 1 else None,
                count_exchange=next(iter(counts)) if len(counts) == 1 else None)


def _span(rows, site, last=False, work=None):
    """Do not count a shape check as work, or advance sends before its validation."""
    if last:
        start, end = site["wait"] + 1, site.get("latest_wait", site["wait"]) + 1
    else:
        start, end = site.get("earliest_start", site["launch"]), site["launch"]
    if not 0 <= start < end <= len(rows) or site.get("private_prepare"):
        return False
    anchor = rows[site["launch"]]
    for row in rows[start:end]:
        if (row.get("barrier") or row.get("mutable") or row.get("phase") != anchor.get("phase")
                or row.get("recomputed") != anchor.get("recomputed")
                or _op(row).startswith(("aten._assert", "aten._check", "aten._local_scalar_dense"))):
            return False
    return any(not r.get("alias") and _op(r).startswith(("aten.", "prims."))
               and (work is None or r.get("name") in work) for r in rows[start:end])


def _dim_zero(row):
    args = row.get("args_summary", [])
    expected = 1 if _op(row) == "aten.cat" else 2
    return len(args) == expected or (len(args) == expected + 1 and args[-1] == 0)


def _existing(rows, nodes, sites, groups):
    """Require separate communication branches from one token split to one ordered join."""
    parts = defaultdict(list)
    for g in groups:
        data = nodes.get(_inputs(nodes[g["dispatch"]])[0], {})
        args = data.get("args_summary", [])
        if (_op(data) not in ("operator.getitem", "_operator.getitem") or len(_inputs(data)) != 1
                or len(args) != 2 or type(args[1]) is not int or not g["reversed_split_edges"]):
            continue
        split = _inputs(data)[0]
        parent = nodes.get(split, {})
        if _op(parent) in ("aten.split.Tensor", "aten.split_with_sizes", "aten.chunk") and _dim_zero(parent):
            parts[split].append((args[1], g))
    joins = {tuple(_inputs(n)): n["name"] for n in rows if _op(n) == "aten.cat" and _dim_zero(n)}
    chunks = []
    for split, members in parts.items():
        if (len(members) < 2 or sorted(i for i, _ in members) != list(range(len(members)))
                or nodes[split].get("users_count", len(members)) != len(members)):
            continue
        ordered = [g for _, g in sorted(members)]
        waits = tuple(rows[sites[g["combine"]]["wait"]]["name"] for g in ordered)
        if waits not in joins or len(set(waits)) != len(waits):
            continue
        # Only a subsequent dispatch over previous chunk work or a previous
        # combine over following chunk work is an inter-chunk overlap lead.
        moves = []
        for prev, nxt in zip(ordered, ordered[1:]):
            dispatch, combine = sites[nxt["dispatch"]], sites[prev["combine"]]
            if not all(g["count_exchange"] and g["expert_ids"] and g["backward"]
                       and g["backward"]["reversed_split_edges"] for g in (prev, nxt)):
                continue
            if _span(rows, dispatch, work=_trace(nodes, prev["inverse"])):
                moves.append(dispatch["name"])
            if _span(rows, combine, last=True, work=_trace(nodes, nxt["inverse"])):
                moves.append(combine["name"])
        chunks.append(dict(split=split, join=joins[waits], count=len(ordered), movable=moves))
    return chunks


def _prefetch(rows, nodes, sites, groups):
    """Separate FSDP fallback: expert weights can have independent compute windows."""
    families = defaultdict(list)
    pairs = {rows[s["wait"]]["name"]: s for s in sites.values() if s.get("kind") == "fsdp_all_gather"
             and s.get("output_bytes") and _op(rows[s["launch"]]) == "_c10d_functional.all_gather_into_tensor"}
    for g in groups:
        for call in g["grouped_matmul"]:
            args = _inputs(nodes[call])
            if len(args) < 2:
                continue
            weights = [pairs[w] for w in _trace(nodes, args[1]) if w in pairs]
            if len(weights) == 1 and _span(rows, weights[0]):
                site = weights[0]
                families[site.get("output_bytes")].append(site["name"])
    return [dict(bytes_per_weight=size, targets=list(dict.fromkeys(names)))
            for size, names in families.items() if len(set(names)) > 1]


def analyze(index):
    """Describe distinct EP dispatch/return groups in a verified rank-zero FX index."""
    rows = (index or {}).get("rows", [])
    names = Counter(r.get("name") for r in rows)
    nodes = {r["name"]: r for i, r in enumerate(rows) if r.get("name") not in (None, "?")
             and names[r["name"]] == 1 and r.get("position") == i}
    sites = {s["name"]: s for s in (index or {}).get("sites", []) if s.get("name") in nodes
             and s.get("launch") == nodes[s["name"]]["position"] and type(s.get("wait")) is int
             and s["launch"] < s["wait"] < len(rows) and _op(rows[s["wait"]]) == _WAIT
             and _inputs(rows[s["wait"]]) == [s["name"]]}
    waits = {rows[s["wait"]]["name"]: nodes[key] for key, s in sites.items()
             if _op(nodes[key]) in _A2A and rows[s["wait"]].get("name") in nodes}
    paths = [g for launch in waits.values() if (g := _branch(nodes, waits, launch))]
    groups = [g for g in paths if g["phase"] == "forward"]
    for g in groups:
        matches = [b for b in paths if b["phase"] == "backward" and g["split_nodes"]
                   and g["split_nodes"] == b["split_nodes"] and g["expert_ids"] == b["expert_ids"]]
        g["backward"] = matches[0] if len(matches) == 1 else None
    chunks = _existing(rows, nodes, sites, groups)
    targets = [name for c in chunks for name in c["movable"]]
    gaps = []
    if not groups:
        gaps.append("unverified_dispatch_expert_combine_path")
    elif not chunks:
        gaps.append("no_existing_independent_token_chunks")
    elif len(targets) < 2:
        gaps.append("no_joint_compute_windows")
    if any(not g["backward"] or not g["reversed_split_edges"] or not g["backward"]["reversed_split_edges"]
           or not g["expert_ids"] or not g["count_exchange"] for g in groups):
        gaps.append("incomplete_split_or_backward_evidence")
    return dict(strategy="ep_chunk_overlap", rank=0, all_to_all_pairs=len(waits), groups=groups,
                existing_chunks=chunks, targets=targets if len(targets) >= 2 else [],
                requires_new_protocol=bool(groups and not chunks), gaps=gaps,
                expert_weight_prefetch=_prefetch(rows, nodes, sites, groups),
                limits="Rank-zero structure only. Validate group membership and order, per-peer splits, "
                       "token and expert-ID alignment, inverse routing, empty/tail chunks, backward/recompute, "
                       "buffers, event waits and skew on all ranks. A new exchange requires protocol support. "
                       "Expert weight prefetch is FSDP, not token chunking.")
