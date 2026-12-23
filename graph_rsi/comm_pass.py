"""Restricted FSDP rewrites and data-only estimates for the active joint graph.

Native buckets change the collective count. They are accepted only as one
literal call with no surrounding agent code. Other schedules still pass the
normal FX order and barrier audit, including during rank-zero replay.
"""
import ast
import json
import re
from pathlib import Path

from graph_rsi.tools.profiler import fx

__all__ = ["optimize_communication"]

_MODES = ("prefetch", "cross_layer", "async_wait", "bucket_ag", "bucket_rs", "grad_ready")
_MIB = 1 << 20


def _check(mode, budget_mib, depth):
    if (mode not in _MODES or type(budget_mib) is not int or not 1 <= budget_mib <= 256
            or type(depth) is not int or not 1 <= depth <= 4):
        raise ValueError("Unknown communication mode, budget_mib (1..256) or depth (1..4)")


def request(tree):
    """Recognize the entire AST, not an import embedded in arbitrary Python."""
    if not any(isinstance(n, ast.ImportFrom) and n.module == "graph_rsi.comm_pass"
               for n in ast.walk(tree)):
        return None
    fail = ValueError("Expected only optimize_communication(gm, mode=..., budget_mib=..., depth=...)")
    if len(tree.body) != 2 or not isinstance(tree.body[1], ast.FunctionDef):
        raise fail
    body = tree.body[1].body
    if len(body) != 1 or not isinstance(body[0], ast.Expr) or not isinstance(body[0].value, ast.Call):
        raise fail
    call = body[0].value
    args = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)}
    if set(args) != {"mode", "budget_mib", "depth"} or len(call.keywords) != 3:
        raise fail
    _check(**args)
    expected = ast.parse("from graph_rsi.comm_pass import optimize_communication\n"
                         "def rewrite(gm):\n    optimize_communication(gm, " +
                         ", ".join(f"{k}={v!r}" for k, v in args.items()) + ")")
    if ast.dump(tree) != ast.dump(expected):
        raise fail
    return args


def _layer(row):
    name = row.get("param_name")
    if isinstance(name, str):
        m = re.search(r"(?:^|\.)(?:layers|blocks|layer|block|h)\.(\d+)\.", name)
        if m:
            return int(m[1])
    return None


def _sites(rows):
    # Untagged functional all-reduces and tensor-parallel launches do not
    # carry the FSDP annotation expected by the opportunity extractor.
    rows = [r if "comm_type" in r else dict(r, comm_type=None) for r in rows]
    inputs, users = fx._edges(rows)
    barriers = [fx._barrier(r) for r in rows]
    prev_layer = None
    for i, r in enumerate(rows):
        if barriers[i] != "collective" or r.get("fsdp_bucket_id") is not None:
            continue
        tag = r.get("comm_type")
        target = r["target"].removesuffix(".default")
        ag = tag in ("fsdp_all_gather", "fsdp_all_gather_backward")
        level = _layer(r)
        cross = ag and prev_layer is not None and level is not None and prev_layer != level
        if ag:
            prev_layer = level
        if (users[i] != [i + 1] or barriers[i + 1] != "wait" or inputs[i + 1] != [i]
                or len(inputs[i]) != 1 or fx._phase(r) != fx._phase(rows[i + 1])):
            continue
        if target not in ("_c10d_functional.all_gather_into_tensor",
                          "_c10d_functional.reduce_scatter_tensor", "_c10d_functional.all_reduce"):
            continue
        if tag in fx._FSDP:
            if target != "_c10d_functional." + fx._FSDP[tag]:
                continue
            size = fx._payload(rows, inputs, i, i + 1)
        else:
            size = fx._bytes(r) or fx._bytes(rows[i + 1])
        if not size:
            continue
        site = fx._opportunity(rows, inputs, users, barriers, i, i + 1)
        if ag and site["advance_compute"]:
            yield dict(launch=i, end=site["earliest_start"], count=site["advance_compute"],
                       private=site["private_prepare"], size=size, mode="prefetch", cross=cross)
        if site["delay_compute"] and users[i + 1]:
            yield dict(launch=i, end=site["latest_wait"], count=site["delay_compute"],
                       size=size, mode="async_wait", cross=False)


def _accept(site, mode, cap, depth):
    match = site["cross"] if mode == "cross_layer" else site["mode"] == mode
    return match and site["size"] <= cap and site["count"] >= depth


def _schedule(gm, mode, cap, depth):
    from graph_rsi.tools.graph.codepass import _graph
    original = getattr(gm, "_comm_projection", None)
    nodes = list(gm.graph.nodes)
    rows = [original[n] for n in nodes] if original is not None else _graph(gm)
    # At most one in-flight launch per interval between neighboring effects.
    # Each moved launch still has a unique wait before any other collective.
    for site in _sites(rows):
        if not _accept(site, mode, cap, depth):
            continue
        i, anchor = site["launch"], nodes[site["end"]]
        if mode == "async_wait":
            anchor.append(nodes[i + 1])
        else:
            if site["private"]:
                anchor.prepend(nodes[i - 1])
            anchor.prepend(nodes[i])


def _scope(param, depth):
    parts = param.split(".")
    return ".".join(parts[:max(1, len(parts) - depth)]) if len(parts) > 1 else None


def _bucket_windows(rows, depth):
    """Conservative adjacent-pair hints. The live HP planner decides on fusion."""
    prior = None
    for i, row in enumerate(rows):
        barrier = fx._barrier(row)
        if barrier != "collective":
            if barrier and barrier != "wait":
                prior = None
            continue
        tag, name = row.get("comm_type"), row.get("param_name")
        spec, degree = row.get("fsdp_bucket_spec"), row.get("fsdp_degree")
        group = row.get("comm_group")
        if (tag not in fx._FSDP or not isinstance(name, str) or not isinstance(group, str)
                or row.get("fsdp_bucket_id") is not None or not isinstance(spec, dict)):
            prior = None
            continue
        rs = tag == "fsdp_reduce_scatter"
        size = fx._bucket_bytes(spec, degree, rs)
        scope = _scope(name, depth)
        if not size or not scope:
            prior = None
            continue
        size *= degree if rs else 1
        key = (tag, group, degree, scope, spec["dtype"], fx._phase(row))
        if prior and key == prior[0] and prior[2] != name:
            yield dict(mode="bucket_rs" if rs else "bucket_ag", launch=prior[1],
                       end=i, size=prior[3] + size)
        prior = (key, i, name, size)


_MATMUL = frozenset(("aten.mm", "aten.bmm", "aten.addmm", "aten.baddbmm", "aten.matmul",
                     "aten.matmul_backward", "npu.npu_grouped_matmul"))


def _gradient_window(rows, selected, anchor, counts):
    """Separate graph distance from work actually crossed by the proposed wait."""
    windows = [rows[s["end"]:s["stop"]] for s in selected]
    matrices = [sum(r["target"].removesuffix(".default") in _MATMUL for r in w) for w in windows]
    others = [sum(not fx._alias(r) and r["target"].removesuffix(".default") not in _MATMUL for r in w)
              for w in windows]
    recompute = [sum(bool(r.get("recomputed")) for r in w) for w in windows]
    i = selected.index(anchor)
    start, stop = anchor["end"], anchor["stop"]
    return dict(end=start, stop=stop, nodes=stop-start,
                producer_to_prepare_matmul_backward=counts[anchor["start"]] - counts[start],
                matmul_backward=counts[stop] - counts[start], matmul=matrices[i],
                recomputed=recompute[i], non_matmul_compute=others[i],
                all_sites=dict(min_nodes=min(map(len, windows)), max_nodes=max(map(len, windows)),
                               with_matmul=sum(bool(m) for m in matrices), matmul=sum(matrices),
                               recomputed=sum(recompute), non_matmul_compute=sum(others)))


def _existing_grad_windows(rows):
    # The live marker is GraphModule metadata, absent from the FX JSON. Detect
    # its structural footprint conservatively. Do not offer a second grad_ready
    # that the live idempotence guard would skip on a partially moved graph.
    waits = {r["inputs"][0]: i for i, r in enumerate(rows)
             if r["target"].removesuffix(".default") == fx._WAIT and len(r["inputs"]) == 1}
    count = 0
    for i, r in enumerate(rows):
        if i < 3 or r.get("comm_type") != "fsdp_reduce_scatter":
            continue
        wait = waits.get(r["name"], -1)
        start = i - (3 if rows[i-2].get("comm_type") == "fsdp_grad_pad" else 2)
        if (start > 0 and wait > i+1
                and rows[i-1]["target"] == "aten.contiguous.default"
                and rows[start]["target"] == "aten.mul.Tensor"
                and len(rows[start]["inputs"]) == 1
                and all(rows[j]["inputs"] == [rows[j-1]["name"]] for j in range(start+1, i+1))):
            count += 1
    return count


def inspect_windows(folder):
    """Build bounded estimates directly from rank-zero JSON without importing torch."""
    path = Path(folder) / "rank-0-graph.json"
    if not path.is_file():
        return dict(rank=0, available=False, reason="missing_rank_zero_graph")
    rows = json.loads(path.read_bytes())
    sites = list(_sites(rows))
    options, examples = [], []
    existing = _existing_grad_windows(rows)
    for mode in _MODES:
        observed = set()
        if mode == "grad_ready":
            if existing:
                continue
            from graph_rsi.tools.graph.grad_overlap import plan
            counts = [0]
            for row in rows:
                counts.append(counts[-1] + (row["target"] == "aten.matmul_backward.default"))
            for depth in (4, 3, 2, 1):
                candidates = plan(rows, 256 * _MIB, depth)
                for budget in (256, 64, 16, 1):
                    chosen = [s for s in candidates if s["size"] <= budget * _MIB]
                    key = tuple((s["launch"], s["end"], s["stop"]) for s in chosen)
                    if not key or key in observed:
                        continue
                    anchor = max(chosen, key=lambda s: s["size"])
                    window = _gradient_window(rows, chosen, anchor, counts)
                    if not observed:
                        examples.append(dict(mode=mode, launch=anchor["launch"], end=anchor["end"],
                                             stop=anchor["stop"], bytes=anchor["size"], window=window))
                    observed.add(key)
                    options.append(dict(mode=mode, budget_mib=budget, depth=depth, sites=len(chosen),
                                        launches=[s["launch"] for s in chosen],
                                        peak_bytes=anchor["size"], launch=anchor["launch"], window=window,
                                        prepare_bytes=max(s["transient"] for s in chosen),
                                        retained_output_bytes=sum(s["output"] for s in chosen)))
            continue
        for depth in (1, 2, 4):
            bucket = mode.startswith("bucket_")
            pairs = [s for s in _bucket_windows(rows, depth) if s["mode"] == mode] if bucket else None
            for budget in (1, 16, 64, 256):
                cap = budget * _MIB
                chosen = ([s for s in pairs if s["size"] <= cap] if bucket else
                          [s for s in sites if _accept(s, mode, cap, depth)])
                key = tuple((s["launch"], s["end"]) for s in chosen)
                if not key or key in observed:
                    continue
                if not observed:
                    examples.append(dict(mode=mode, launch=chosen[0]["launch"], end=chosen[0]["end"],
                                         bytes=chosen[0]["size"]))
                observed.add(key)
                options.append(dict(mode=mode, budget_mib=budget, depth=depth, sites=len(chosen),
                                    peak_bytes=max(s["size"] for s in chosen)))
    return dict(rank=0, available=True, options=options, examples=examples,
                existing_grad_windows=existing,
                limitations="Static only. Buckets count adjacent pairs, possibly overlapping. "
                            "Live HP layout and group checks required. peak_bytes is largest payload, not HBM. "
                            "grad_ready caps one input+shard; prepare_bytes counts scale, optional pad and layout. "
                            "retained_output_bytes sums all moved shards; neither is measured HBM. "
                            "Only [end,stop) is scheduled. producer_to_prepare_matmul_backward is graph distance, "
                            "not available work. existing_grad_windows>0 suppresses repeat grad_ready.")


def _plan(gm, ranks, mode, cap, depth):
    from dataclasses import replace

    from hyper_parallel.compile.passes.bucketing import planner
    scopes = None
    if depth > 1:
        names = set()
        for n in gm.graph.nodes:
            param = n.meta.get("param_name")
            if n.meta.get("comm_type") in fx._FSDP and isinstance(param, str):
                scope = _scope(param, depth)
                if scope:
                    names.add(scope)
        scopes = [s for s in sorted(names) if not any(s.startswith(other + ".") for other in names)]
    plan = planner.plan_fsdp_buckets(gm, group_ranks=ranks, module_bucket_plans=scopes,
                                     policy=planner.BucketPolicy(cap_bytes=cap))
    # Never cross a third launch, wait, storage release, phase or opaque operation.
    # Only pack contiguous subsequences of the original collective stream.
    before = fx.snapshot(gm)
    order = {node: i for i, node in enumerate(before)}
    nodes = list(before)
    safe = []
    for bucket in plan.buckets:
        members = bucket.members
        if not (bucket.supports_ag_rewrite if mode == "bucket_ag" else bucket.supports_rs_rewrite):
            continue
        # HP can copy out independent buffers across a member release. Our
        # contract is stricter: split there and keep compatible sub-runs. Never
        # widen a native plan or move a collective through the release.
        ordered = sorted(members, key=lambda m: order[m.launch])
        runs = []
        for m in ordered:
            if m.launch.next is not m.wait or m.wait.args != (m.launch,) or (
                    before[m.launch][1] != before[m.wait][1]):
                continue
            phase = before[m.launch][1]
            if not runs or any(
                    before[n][1] != phase or (n is not runs[-1][-1].wait and before[n][0])
                    for n in nodes[order[runs[-1][-1].wait]:order[m.launch]]):
                runs.append([])
            runs[-1].append(m)
        for part, run in enumerate(runs):
            if len(run) < 2 or sum(m.size_bytes for m in run) > cap:
                continue
            if max(m.ready for m in run) >= min(m.first_use for m in run):
                continue
            if len(run) == len(members):
                safe.append(bucket)
            else:
                # Preserve HP's canonical packing order, not launch order.
                chosen = {m.launch for m in run}
                safe.append(replace(bucket, members=tuple(m for m in members if m.launch in chosen),
                                    bucket_id=f"{bucket.bucket_id}_part_{part}"))
    safe.sort(key=lambda b: min(order[m.launch] for m in b.members))
    return replace(plan, buckets=tuple(safe))


def _validate_all(plan):
    """One compile-time world exchange avoids deadlocks from differing group lists."""
    import torch.distributed as dist
    from hyper_parallel.compile.passes.bucketing import planner
    reports = [None] * dist.get_world_size()
    local = dict(group_ranks=plan.group_ranks,
                 group_digests={name: plan.group_digest(name) for name in plan.group_ranks})
    dist.all_gather_object(reports, local)
    # Logical names are reused across disjoint TP slices. Compare each concrete
    # group independently, but reject missing members, overlap and rank reordering.
    groups = {}
    for rank, report in enumerate(reports):
        for name, members in report["group_ranks"].items():
            members = tuple(members)
            if rank not in members or len(set(members)) != len(members):
                raise ValueError("Invalid local communication group membership")
            groups.setdefault((name, members), {})[rank] = report
    for (name, members), participants in sorted(groups.items()):
        if set(participants) != set(members):
            raise ValueError("Missing or inconsistent communication group members")
        planner.validate_group_plans(participants, name)


def _bucket(gm, mode, cap, depth):
    import torch.distributed as dist
    from hyper_parallel.compile.passes.bucketing import bucketing_pass as native
    from torch.distributed.distributed_c10d import _resolve_process_group
    if not dist.is_initialized() or dist.get_world_size() <= 1:
        raise ValueError("Bucketing requires live distributed rank validation")
    key = f"graph_rsi_{mode}"
    if gm.meta.get(key):
        return
    names = {n.args[-1] for n in gm.graph.nodes if n.meta.get("comm_type") in fx._FSDP}
    ranks = {name: tuple(dist.get_process_group_ranks(_resolve_process_group(name))) for name in names}
    plan = _plan(gm, ranks, mode, cap, depth)
    _validate_all(plan)
    before = fx.snapshot(gm)
    owned = {n for b in plan.buckets for m in b.members for n in (m.launch, m.wait)}
    apply = native.apply_ag_buckets if mode == "bucket_ag" else native.apply_rs_buckets
    apply(gm, plan)
    gm.graph.lint()
    after = fx.snapshot(gm)
    # Every surviving original node, including storage releases and independent
    # collectives, must remain in position relative to all other surviving nodes.
    if ([n for n in before if n not in owned] != [n for n in after if n in before]
            or set(before) - set(after) != owned):
        raise ValueError("Schedule changed unrelated operations during bucketing")
    actual = [n for n in after if n not in before and after[n][0] == "collective"]
    if (len(actual) != len(plan.buckets)
            or any(n.meta.get("fsdp_bucket_id") != b.bucket_id for n, b in zip(actual, plan.buckets))):
        raise ValueError("Unexpected fused collective layout")
    gm.meta[key] = True


def optimize_communication(gm, *, mode, budget_mib, depth):
    """Pack compatible collectives or schedule functional async launches and waits."""
    _check(mode, budget_mib, depth)
    if mode == "grad_ready":
        from graph_rsi.tools.graph.grad_overlap import apply
        apply(gm, budget_mib * _MIB, depth)
    elif mode.startswith("bucket_"):
        _bucket(gm, mode, budget_mib * _MIB, depth)
    else:
        _schedule(gm, mode, budget_mib * _MIB, depth)
