"""Read-only rank-zero FX scheduling evidence and a live FX reorder guard.

All positions are zero-based indices in the graph dump. No kernel durations
or execution order on device can be inferred from those indices.
"""
from __future__ import annotations

from collections import Counter
from itertools import chain
import json
import math
from pathlib import Path
import re


_FSDP = {"fsdp_all_gather": "all_gather_into_tensor",
         "fsdp_all_gather_backward": "all_gather_into_tensor",
         "fsdp_reduce_scatter": "reduce_scatter_tensor"}
_FREE = ("fsdp_reshard_free", "fsdp_reshard_free_backward")
_COMM = ("_c10d_functional.", "_c10d_functional_autograd.", "c10d.")
_WAIT = "_c10d_functional.wait_tensor"
_RANDOM = re.compile(r"random|rand|dropout|bernoulli|multinomial|poisson|normal\.|uniform|rrelu")
_WIDTH = {"bool": 1, "int8": 1, "uint8": 1, "int16": 2, "bfloat16": 2, "float16": 2,
          "float32": 4, "int32": 4, "float64": 8, "int64": 8}


def _symbol(name):
    return name if re.fullmatch(r"[\w.:-]{1,80}", name, re.ASCII) else "?"


def _phase(row):
    return row.get("phase", "forward"), bool(row.get("recomputed"))


def _barrier(row):
    """Conservative effect classification shared with the live check."""
    target = row["target"]
    if row.get("comm_type") in _FREE or target.endswith("_free_tensor_storage"):
        return "storage_free"
    if target.removesuffix(".default") == _WAIT:
        return "wait"
    if target.startswith(_COMM):
        return "collective"
    if row.get("comm_type"):
        return "other_comm"
    if row.get("op", "call_function") != "call_function":
        return "boundary"
    if row.get("mutable") or row.get("writes"):
        return "mutation"
    if _RANDOM.search(target) or row.get("impure") or row.get("fsdp_bucket_id") is not None:
        return "effect"
    if target not in ("operator.getitem", "_operator.getitem") and (
            not target.startswith(("aten.", "prims.")) or row.get("mutable") is not False):
        return "unknown"
    return None


def _alias(row):
    return row.get("aliases") or row["target"] in ("operator.getitem", "_operator.getitem",
                                                   "aten._unsafe_view.default")


def _bytes(row, *, pad_to=1):
    shape = row.get("shape")
    dtype = row.get("dtype")
    if isinstance(dtype, dict):  # codepass._argument encodes torch.dtype as a typed option.
        dtype = dtype.get("dtype")
    width = _WIDTH.get(str(dtype).removeprefix("torch."))
    if (width and isinstance(shape, list) and len(shape) <= 32
            and all(type(dim) is int and 0 <= dim < 2**63 for dim in shape)):
        if pad_to > 1:
            if not shape:
                return None
            shape = [((shape[0] + pad_to - 1) // pad_to) * pad_to, *shape[1:]]
        size = math.prod(shape) * width
        if size < 2**63:
            return size
    return None


def _parameter_gather_bytes(row, param, degree, cast):
    # HyperParallel keeps the TP-local shape *before* FSDP slicing on the
    # parameter placeholder. AllGather restores it, including dim-0 padding.
    if (param.get("op") != "placeholder" or param.get("is_param") is not True
            or type(param.get("fsdp_degree")) is not int or param["fsdp_degree"] != degree
            or any(row[key] != param[key] for key in ("state_idx", "param_name")
                   if key in row and key in param)):
        return None
    dtype = cast.get("dtype") if cast is not None else param.get("dtype")
    dtype = row.get("fsdp_compute_dtype", param.get("fsdp_compute_dtype", dtype))
    return _bytes(dict(shape=param.get("shape"), dtype=dtype), pad_to=degree)


def _bucket_bytes(spec, degree, scatter):
    """Validate the post-shard collective spec before trusting either shape."""
    if (not isinstance(spec, dict) or not isinstance(spec.get("dtype"), str)
            or type(degree) is not int or not 0 < degree <= 65536):
        return None
    src, dst = spec.get("input_shape"), spec.get("output_shape")
    for shape in (src, dst):
        if (not isinstance(shape, list) or not 1 <= len(shape) <= 32
                or any(type(dim) is not int or not 0 < dim < 2**63 for dim in shape)):
            return None
    shard, full = (dst, src) if scatter else (src, dst)
    if full != [shard[0] * degree, *shard[1:]]:
        return None
    return _bytes(dict(shape=dst, dtype=spec["dtype"]))


def _payload(rows, inputs, launch, wait):
    row = rows[launch]
    degree = row.get("fsdp_degree")
    scatter = row["comm_type"] == "fsdp_reduce_scatter"
    if "fsdp_bucket_spec" in row:
        return _bucket_bytes(row["fsdp_bucket_spec"], degree, scatter)
    for index in (launch, wait):
        size = _bytes(rows[index])
        if size is not None:
            return size
    if len(inputs[launch]) != 1 or type(degree) is not int or not 0 < degree <= 65536:
        return None
    source = inputs[launch][0]
    if not scatter:
        param = rows[source]
        cast = None
        if param["target"] in ("prims.convert_element_type.default", "aten.contiguous.default"):
            if len(inputs[source]) != 1:
                return None
            if param["target"] == "prims.convert_element_type.default":
                cast = param
            param = rows[inputs[source][0]]
        if param.get("is_param") or "fsdp_degree" in param or "param_name" in param:
            return _parameter_gather_bytes(row, param, degree, cast)
    size = _bytes(rows[source])
    if size is None and rows[source]["target"] == "aten.contiguous.default" and len(inputs[source]) == 1:
        size = _bytes(rows[inputs[source][0]])
    if size is None:
        return None
    if scatter:
        return size // degree if size % degree == 0 else None
    return size * degree if size * degree < 2**63 else None


def _edges(rows):
    positions, inputs, users = {}, [], [[] for _ in rows]
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or not isinstance(row.get("target"), str)
                or not isinstance(row.get("name"), str) or row["name"] in positions
                or not isinstance(row.get("inputs"), list)
                or (row.get("comm_type") is not None and not isinstance(row["comm_type"], str))
                or any(not isinstance(name, str) or name not in positions for name in row["inputs"])):
            raise ValueError("Invalid or non-topological FX dump")
        inputs.append([positions[name] for name in row["inputs"]])
        for node in inputs[-1]:
            users[node].append(i)
        positions[row["name"]] = i
    return inputs, users


def _depth(edges, order):
    depth = [0] * len(edges)
    for index in order:
        depth[index] = 1 + max((depth[i] for i in edges[index]), default=0)
    return depth


def _readers(wait, rows, users, barriers):
    """Follow immutable aliases (including tuple projections) to storage users."""
    stack, seen, readers, frees = [wait], set(), [], []
    while stack:
        for node in users[stack.pop()]:
            if node in seen:
                continue
            seen.add(node)
            if barriers[node] == "storage_free":
                frees.append(node)
            elif _alias(rows[node]) and not rows[node].get("mutable"):
                stack.append(node)
            else:
                readers.append(node)
    return dict(first_read=min(readers, default=None), last_read=max(readers, default=None),
                free=min(frees, default=None), aliases=len(seen) - len(readers) - len(frees))


def _window(rows, barriers, anchor, step, dependencies, *, phase=None):
    pos = anchor
    compute = 0
    while 0 <= pos + step < len(rows):
        nxt = pos + step
        if nxt in dependencies:
            return pos, compute, "dependency"
        if barriers[nxt]:
            return pos, compute, barriers[nxt]
        if _phase(rows[nxt]) != (phase or _phase(rows[anchor])):
            return pos, compute, "phase"
        if not _alias(rows[nxt]):
            compute += 1
        pos = nxt
    return pos, compute, "boundary"


def _opportunity(rows, inputs, users, barriers, launch, wait):
    # Include the private local FSDP dtype conversion only when it can travel
    # with its single launch. Never move a shared input producer with it.
    start = launch
    if inputs[launch] == [launch - 1]:
        prev = rows[launch - 1]
        if (prev["target"] == "prims.convert_element_type.default" and not barriers[launch - 1]
                and users[launch - 1] == [launch] and _phase(prev) == _phase(rows[launch])):
            start -= 1
    phase = None
    if (start == launch and launch > 0 and wait == launch + 1
            and rows[launch].get("comm_type") == "fsdp_all_gather_backward"
            and rows[launch]["target"].removesuffix(".default") == "_c10d_functional.all_gather_into_tensor"
            and _phase(rows[launch]) == _phase(rows[wait]) == ("backward", False)
            and _phase(rows[launch - 1]) == ("backward", True) and len(inputs[launch]) == 1
            and rows[inputs[launch][0]].get("op") == "placeholder"
            and rows[inputs[launch][0]].get("is_param") is True):
        phase = ("backward", True)
    earliest, advance, left = _window(rows, barriers, start, -1, set(inputs[start]), phase=phase)
    latest, delay, right = _window(rows, barriers, wait, 1, set(users[wait]))
    windows = chain(range(earliest, start), range(wait + 1, latest + 1))
    operators = Counter(_symbol(rows[j]["target"]) for j in windows if not _alias(rows[j]))
    scheduled = sum(not barriers[j] and not _alias(rows[j]) for j in range(launch + 1, wait))
    return dict(launch=launch, wait=wait, first_use=min(users[wait], default=None),
                name=_symbol(rows[launch]["name"]), kind=rows[launch]["comm_type"],
                private_prepare=start != launch, earliest_start=earliest, latest_wait=latest,
                advance_compute=advance, delay_compute=delay, advance_stop=left, delay_stop=right,
                scheduled_compute=scheduled, extra_window_ops=dict(operators.most_common(3)))


def build(folder: Path) -> dict:
    """Summarize only recognized, unambiguous launch→wait pairs."""
    path = folder / "rank-0-graph.json"
    if not path.is_file():
        return {key: dict(available=False, rank=0, reason="missing_rank_zero_graph")
                for key in ("fx_dependency", "critical_path", "memory_lifetime")}
    rows = json.loads(path.read_bytes())
    if not isinstance(rows, list) or not rows:
        raise ValueError("Empty or invalid FX dump")
    inputs, users = _edges(rows)
    barriers = [_barrier(row) for row in rows]
    launches = [i for i, barrier in enumerate(barriers) if barrier == "collective"]
    waits = [i for i, barrier in enumerate(barriers) if barrier == "wait"]
    packets = Counter(_symbol(rows[i]["target"].removesuffix(".default")) for i in launches)
    no_wait = [i for i in launches if not any(barriers[j] == "wait" for j in users[i])]
    no_launch = [i for i in waits if not any(barriers[j] == "collective" for j in inputs[i])]
    prefix = _depth(inputs, range(len(rows)))
    suffix = _depth(users, reversed(range(len(rows))))
    longest = max(prefix)
    by_type = {tag: Counter(launches=0, paired=0, immediate_wait=0, advance_launch=0, delay_wait=0,
                            on_longest_path=0, scheduled_compute=0) for tag in _FSDP}
    examples, lifetimes, stops = [], [], Counter()
    for i, row in enumerate(rows):
        tag = row.get("comm_type")
        if tag not in _FSDP or row["target"].removesuffix(".default") != "_c10d_functional." + _FSDP[tag]:
            continue
        counts = by_type[tag]
        counts["launches"] += 1
        if len(users[i]) != 1 or barriers[users[i][0]] != "wait" or inputs[users[i][0]] != [i]:
            continue
        wait = users[i][0]
        counts["paired"] += 1
        counts["immediate_wait"] += int(wait == i + 1)
        site = _opportunity(rows, inputs, users, barriers, i, wait)
        site["depth_slack"] = longest - (prefix[wait] + suffix[wait] - 1)
        counts["on_longest_path"] += int(site["depth_slack"] == 0)
        counts["scheduled_compute"] += site["scheduled_compute"]
        counts["advance_launch"] += int(site["advance_compute"] > 0)
        counts["delay_wait"] += int(site["delay_compute"] > 0)
        stops.update([site["advance_stop"], site["delay_stop"]])
        life = _readers(wait, rows, users, barriers)
        size = _payload(rows, inputs, i, wait)
        lifetimes.append(dict(launch=i, wait=wait, output_bytes=size, **life))
        examples.append(dict(**site, first_read=life["first_read"], free=life["free"], output_bytes=size))

    # Show at least one site per observed kind, then the largest compute windows.
    examples.sort(key=lambda s: (-max(s["advance_compute"], s["delay_compute"]), s["depth_slack"]))
    first = {}
    for site in examples:
        first.setdefault(site["kind"], site)
    selected = list(first.values()) + [s for s in examples if s != first[s["kind"]]]
    frees = [life for life in lifetimes if life["free"] is not None]
    hazards = [life for life in frees if (life["last_read"] or 0) > life["free"]]
    lifetimes.sort(key=lambda life: -(life["output_bytes"] or 0))
    base = dict(available=True, rank=0)
    return dict(
        fx_dependency=dict(**base, nodes=len(rows), all_launches=len(launches), all_waits=len(waits),
                           launch_targets=dict(packets.most_common(12)), without_direct_wait=len(no_wait),
                           without_direct_launch=len(no_launch), unmatched_launch_indices=no_wait[:4],
                           unmatched_wait_indices=no_launch[:4], by_type=by_type,
                           window_stops=stops, examples=selected[:8],
                           method="FX indices, exclusive FSDP launch/wait pairs. scheduled_compute counts "
                                  "compute nodes between launch and wait. Other windows count independent "
                                  "math nodes excluding views. No HCCL timing or guaranteed speedup."),
        critical_path=dict(**base, longest_nodes=longest, paired_waits=len(examples),
                           waits_on_longest_path=sum(s["depth_slack"] == 0 for s in examples),
                           examples=[{k: s[k] for k in ("launch", "wait", "kind", "depth_slack", "first_read")}
                                     for s in sorted(examples, key=lambda s: s["depth_slack"])[:3]],
                           method="Unit-weight FX data edges only. Zero depth_slack means on a longest "
                                  "dependency chain. Excludes stream order, effects and kernel duration."),
        memory_lifetime=dict(**base, tagged_frees=barriers.count("storage_free"), paired_with_free=len(frees),
                             unknown_output_sizes=sum(s["output_bytes"] is None for s in lifetimes),
                             potential_read_after_free=len(hazards), hazards=hazards[:4], examples=lifetimes[:6],
                             method="Trace view aliases from waits to readers and explicit frees. Logical output "
                                    "bytes account for dim-0 padding of pre-shard FSDP parameters. Earlier launch may "
                                    "increase live bytes. Missing free is not a leak. No peak HBM estimate."))


def snapshot(gm):
    """Capture identities, operation values and ordering boundaries before rewrite."""
    from graph_rsi.tools.graph.codepass import _operation

    result = {}
    for node in gm.graph.nodes:
        op = _operation(node)
        schema = getattr(node.target, "_schema", None)
        row = dict(op, mutable=getattr(schema, "is_mutable", None), impure=node.is_impure(),
                   phase=bool(node.meta.get("autograd_backward")), recomputed=bool(node.meta.get("ac_recomputed")),
                   fsdp_bucket_id=node.meta.get("fsdp_bucket_id"),
                   comm_type=node.meta.get("comm_type"))
        barrier = _barrier(row)
        # Legacy collectives may update their input in place. A reader of
        # that tensor has no explicit FX edge to the write.
        if barrier == "collective" and (op["target"].startswith("c10d.") or row["mutable"]
                                        or op["target"].removesuffix(".default").endswith("_")):
            barrier = "other_comm"
        result[node] = (barrier, _phase(row), json.dumps(op, separators=(",", ":")), row["comm_type"])
    return result


def needs_check(gm, before):
    """Detect changed communication/free fences or retained nodes crossing one.

    Purely local structural rewrites may add/replace ordinary math nodes.
    """
    fences = {"collective", "wait", "storage_free", "other_comm"}
    after = snapshot(gm)

    if before.keys() == after.keys() and list(before) != list(after):
        return True

    def regions(records, other):
        region, ordinal = {}, 0
        for node, record in records.items():
            if record[0] in fences:
                ordinal += 1
                region[node] = (ordinal, record)
            elif node in other:
                region[node] = ordinal
        return region

    return regions(before, after) != regions(after, before)


def _backward_prefetch(before, after):
    """Recognize disjoint parameter launches advanced into pure backward recomputation.

    Activation checkpointing marks the replayed math, not the FSDP fetch inserted
    into it. Keep the wait, every other operation and all phase markers in place.
    """
    old, new = list(before), list(after)
    pos = {n: i for i, n in enumerate(old)}
    i = 0
    while i < len(old):
        launch = new[i]
        j = pos[launch]
        if i == j:
            i += 1
            continue
        if (j < i or j + 1 >= len(old) or before[launch][0:2] != ("collective", (True, False))
                or before[launch][3] != "fsdp_all_gather_backward"
                or str(launch.target).removesuffix(".default") != "_c10d_functional.all_gather_into_tensor"):
            return False
        wait = old[j + 1]
        inputs = launch.all_input_nodes
        if (len(inputs) != 1 or inputs[0].op != "placeholder" or inputs[0].meta.get("is_param") is not True
                or before[wait][:2] != ("wait", (True, False)) or new[j + 1] is not wait
                or list(launch.users) != [wait] or list(wait.all_input_nodes) != [launch]
                or new[i + 1:j + 1] != old[i:j]
                or any(before[n][:2] != (None, (True, True)) for n in old[i:j])):
            return False
        i = j + 2
    return True


def check_schedule(gm, before):
    """Reject changes in data flow or relative effect order in a scheduling pass.

    Graph lint, numerical comparisons and measured memory limits remain mandatory.
    """
    after = snapshot(gm)
    if before != after:
        raise ValueError("Schedule changed FX operations, metadata or dependencies")

    def boundaries(records):
        result, epoch, previous = {}, 0, None
        for node, (barrier, phase, _, _) in records.items():
            fixed = barrier and barrier not in ("collective", "wait")
            if phase != previous or fixed:
                epoch += 1
            result[node] = epoch
            if fixed:
                epoch += 1
            previous = phase
        return result

    # Communication can pass independent math, never another launch or wait.
    def effects(records):
        return [node for node, record in records.items() if record[0] in ("collective", "wait")]

    if effects(before) != effects(after):
        raise ValueError("Schedule changed collective launch or wait order")
    if boundaries(before) != boundaries(after) and not _backward_prefetch(before, after):
        raise ValueError("Schedule crossed storage lifetime, phase, mutation or effect boundary")
