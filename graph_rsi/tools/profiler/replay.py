"""Replay a trusted scheduling rewrite on a rank-zero FX dependency dump.

The caller must explicitly authorize Python execution. Source review limits
mistakes, it is not a sandbox. The projected graph is never compiled or run.
"""
from __future__ import annotations

import hashlib
import json
import operator
import re
from pathlib import Path
from types import SimpleNamespace

from graph_rsi.tools.graph.review import review
from graph_rsi.tools.profiler import fx as prof_fx
from graph_rsi.tools.profiler import liveness as prof_liveness

_OP = re.compile(r"(aten|prims|_c10d_functional)\.((?!__)[a-zA-Z_]\w*)(?:\.([a-zA-Z]\w*))?", re.ASCII)
_LIMITS = ("Rank-zero FX dependency replay only. No tensor values or generated forward. "
           "Only selected metadata, typed options kept as data. Opaque targets are "
           "barriers. Compute windows are node counts, not measured "
           "overlap, memory, correctness or speed. Live preflight and paired runs required.")


class _Opaque:
    """Preserve target-string match behavior, especially for NPU-only operators."""
    __name__ = "opaque"

    def __init__(self, name):
        self.name = name

    def __str__(self):
        return self.name

    def __call__(self, *args, **kwargs):
        raise RuntimeError("Cannot execute a projected FX operation")


def _resolve(torch, name):
    """Never import a module named in a graph dump."""
    if name in ("operator.getitem", "_operator.getitem"):
        return operator.getitem
    match = _OP.fullmatch(name)
    if match:
        namespace, op, overload = match.groups()
        try:
            packet = getattr(getattr(torch.ops, namespace), op)
            if isinstance(packet, torch._ops.OpOverloadPacket):
                target = getattr(packet, overload) if overload else packet
                if isinstance(target, (torch._ops.OpOverload, torch._ops.OpOverloadPacket)):
                    return target
        except (AttributeError, RuntimeError):
            pass
    return _Opaque(name)


def _argument(value, nodes):
    """Decode node edges and common scalar containers emitted by codepass."""
    if isinstance(value, dict):
        if set(value) == {"node"}:
            return nodes[value["node"]]
        for key in ("tuple", "list"):
            if set(value) == {key}:
                items = [_argument(x, nodes) for x in value[key]]
                return tuple(items) if key == "tuple" else items
        if set(value) == {"dict"}:
            return {_argument(k, nodes): _argument(v, nodes) for k, v in value["dict"]}
        if set(value) == {"slice"}:
            return slice(*(_argument(x, nodes) for x in value["slice"]))
        # Keep typed options as data. Never instantiate devices or tensors.
        return {k: _argument(v, nodes) for k, v in value.items()}
    if isinstance(value, list):
        return [_argument(x, nodes) for x in value]
    return value


def _project(torch, rows):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected full graph")
    prof_fx._edges(rows)
    graph = torch.fx.Graph()
    nodes, originals, targets = {}, {}, {}
    for row in rows:
        op, name, target = row["op"], row["name"], row["target"]
        if op == "call_function":
            if target not in targets:
                targets[target] = _resolve(torch, target)
            target = targets[target]
        elif op == "call_module":
            # An owning module is deliberately absent in the projection.
            op, target = "call_function", _Opaque(target)
        elif op not in ("placeholder", "get_attr", "output", "call_method"):
            raise ValueError("Invalid FX opcode")
        args = tuple(_argument(x, nodes) for x in row.get("args", [{"node": n} for n in row["inputs"]]))
        kwargs = {key: _argument(val, nodes) for key, val in row.get("kwargs", {}).items()}
        node = graph.create_node(op, target, args, kwargs, name=name)
        if set(node.all_input_nodes) != {nodes[n] for n in row["inputs"]}:
            raise ValueError("Inconsistent FX edges")
        for key in ("comm_type", "fsdp_bucket_id", "fsdp_degree"):
            if key in row:
                node.meta[key] = row[key]
        if row.get("phase") == "backward":
            node.meta["autograd_backward"] = True
        if row.get("recomputed"):
            node.meta["ac_recomputed"] = True
        nodes[name] = node
        originals[node] = row
    graph.lint()
    return SimpleNamespace(graph=graph), originals


def _summary(rows):
    inputs, users = prof_fx._edges(rows)
    barriers = [prof_fx._barrier(row) for row in rows]
    counts = {kind: dict(paired=0, immediate_wait=0, scheduled_compute=0) for kind in prof_fx._FSDP}
    for i, row in enumerate(rows):
        kind = row.get("comm_type")
        if (kind not in counts or row["target"].removesuffix(".default") !=
                "_c10d_functional." + prof_fx._FSDP[kind] or len(users[i]) != 1):
            continue
        wait = users[i][0]
        if barriers[wait] == "wait" and inputs[wait] == [i]:
            counts[kind]["paired"] += 1
            counts[kind]["immediate_wait"] += int(wait == i + 1)
            counts[kind]["scheduled_compute"] += sum(
                barriers[j] is None and not prof_fx._alias(rows[j]) for j in range(i + 1, wait))
    return counts


def replay(folder: Path, raw: bytes, *, target=None) -> dict:
    """Run one explicitly trusted source twice on the same projected graph."""
    result = dict(available=False, valid=False, rank=0, measured=False, limitations=_LIMITS)
    path = Path(folder) / "rank-0-graph.json"
    if not path.is_file():
        return dict(result, reason="missing_rank_zero_graph")
    try:
        if target is not None:
            from graph_rsi.tools.graph.review import review_authored
            review_authored(raw)
        else:
            review(raw)
    except Exception:
        return dict(result, reason="source_review_failed")
    try:
        import torch
    except (ImportError, OSError):
        return dict(result, reason="torch_unavailable")

    reason = "invalid_fx_dump"
    try:
        gm, originals = _project(torch, json.loads(path.read_bytes()))
        import ast

        from graph_rsi.comm_pass import request
        native = request(ast.parse(raw.decode("utf-8-sig")))
        if native is not None:
            if native["mode"] == "grad_ready":
                # Read-only planning with the same implementation as the live rewrite.
                # The all-rank wire-plan check is deliberately not simulated here.
                from graph_rsi.comm_pass import _existing_grad_windows
                from graph_rsi.tools.graph.grad_overlap import plan
                rows = list(originals.values())
                if _existing_grad_windows(rows):
                    return dict(result, available=True, valid=False, reason="existing_gradient_windows")
                picks = plan(rows, native["budget_mib"] * (1 << 20), native["depth"])
                ordering = [(s["start"], s["launch"], s["end"], s["stop"]) for s in picks]
                return dict(result, available=True, valid=bool(picks), reason="gradient_plan" if picks else "no_effect",
                            order_sha256=hashlib.sha256(json.dumps(ordering).encode()).hexdigest(),
                            planned_launches=[s["launch"] for s in picks],
                            needs_group_validation=True)
            if native["mode"].startswith("bucket_"):
                return dict(result, reason="requires_live_group_validation")
            gm._comm_projection = originals
        before = prof_fx.snapshot(gm)
        annotations = {node: dict(node.meta) for node in originals}
        result.update(available=True, nodes=len(originals), before=_summary(list(originals.values())),
                      opaque_calls=sum(isinstance(n.target, _Opaque) for n in originals))
        reason = "rewrite_failed"
        code = compile(raw, "<trusted-schedule>", "exec", dont_inherit=True)
        for attempt in range(2):
            namespace = {"__name__": "graph_schedule_replay"}
            reason = "rewrite_failed"
            exec(code, namespace)
            returned = namespace["rewrite"](gm)
            if returned is not None and returned is not gm:
                return dict(result, reason="invalid_return")
            reason = "graph_order"
            gm.graph.lint()
            reason = "unsafe_schedule"
            prof_fx.check_schedule(gm, before)
            if any(node.meta != annotations[node] for node in originals):
                return dict(result, reason="metadata_changed")
            order = list(gm.graph.nodes)
            if not attempt:
                first = order
                if first == list(originals):
                    return dict(result, reason="no_effect")
            elif order != first:
                return dict(result, reason="non_idempotent")
        reason = "invalid_fx_dump"
        positions = {node: i for i, node in enumerate(order)}
        changed = [(node, i, positions[node]) for i, node in enumerate(originals) if positions[node] != i]
        moved = [dict(kind=before[n][0], old=i, new=j) for n, i, j in changed
                 if before[n][0] in ("collective", "wait")]
        reordered = [originals[n] for n in order]
        initial = {node: i for i, node in enumerate(originals)}
        order_sha = hashlib.sha256(json.dumps([initial[n] for n in order]).encode()).hexdigest()
        # Relative ordering matters. An unrelated insertion can shift an absolute
        # position without changing which work ran between launch and wait.
        affected = []
        ordered = list(originals)
        for node in originals:
            if before[node][0] != "collective" or len(node.users) != 1:
                continue
            wait = next(iter(node.users))
            if before[wait][0] != "wait":
                continue
            a, b = initial[node], initial[wait]
            c, d = positions[node], positions[wait]
            if set(first[c+1:d]) != set(ordered[a+1:b]):
                affected.append(a)
        if target is not None:
            node = next((n for n in originals if originals[n]["name"] == target), None)
            # A changed ordinal alone does not prove a different execution interval.
            result["target_changed"] = (node is not None and
                                        set(first[:positions[node]]) != set(ordered[:initial[node]]))
        result.update(valid=True, reason="schedule_replayed", moved_positions=len(changed),
                      affected_launches=affected,
                      order_sha256=order_sha,
                      allocation_pressure=prof_liveness.compare(list(originals.values()), reordered),
                      moved_launches=sum(item["kind"] == "collective" for item in moved),
                      moved_waits=sum(item["kind"] == "wait" for item in moved),
                      examples=sorted(moved, key=lambda item: -abs(item["new"] - item["old"]))[:8],
                      after=_summary(reordered))
        return result
    except Exception:
        # Never echo source literals, pathnames, torch diagnostics or tensor data.
        return dict(result, reason=reason)
