"""Build a restricted FX pass from measured operators and the current joint graph.

Only pure operators are movable. Do not change collective launch order, the
arithmetic within a reduction, the kinds of trainable tensors, or their layout.
"""
from __future__ import annotations

from collections import Counter
import hashlib

from graph_rsi.tools.graph.evidence import graph_summary
from graph_rsi.legacy.generated_passes import REGISTRY

# Exact ATen overloads. Never infer equivalence from a substring in a kernel name.
_REUSE = {
    "aten.index_select.default", "aten._to_copy.default", "aten.gather.default",
    "aten.mul.Tensor", "aten.div.Tensor", "aten.sum.dim_IntList",
    "aten.masked_fill.Scalar", "aten.mm.default", "aten.bmm.default",
}
_PURE = _REUSE | {
    "aten.add.Tensor", "aten.sub.Tensor", "aten.relu.default", "aten.neg.default",
    "aten.sigmoid.default", "aten.silu.default", "aten.exp.default", "aten.tanh.default",
    "aten.rsqrt.default", "aten.sqrt.default", "aten.abs.default", "aten.addmm.default",
    "aten.pow.Tensor_Scalar", "aten.clone.default", "aten.mul.Scalar", "aten.div.Scalar",
}
_WAIT = "_c10d_functional.wait_tensor.default"
_CAST = "aten._to_copy.default"
_INDEX = "aten.index_select.default"


def _pure(node):
    if node.op != "call_function" or str(node.target) not in _PURE:
        return False
    schema = getattr(node.target, "_schema", None)
    return (schema is not None and not schema.is_mutable and not node.is_impure()
            and not node.meta.get("comm_type") and node.meta.get("fsdp_bucket_id") is None
            and all(result.alias_info is None for result in schema.returns))


def _phase(node):
    return (bool(node.meta.get("autograd_backward")), bool(node.meta.get("ac_recomputed")))


def _args(obj):
    # Retain scalar types (including the sign of floating point zero) and node identity.
    if isinstance(obj, (tuple, list)):
        return type(obj), tuple(map(_args, obj))
    if isinstance(obj, dict):
        return tuple(sorted((k, _args(v)) for k, v in obj.items()))
    if hasattr(obj, "op") and hasattr(obj, "users"):
        return obj
    if obj is None or isinstance(obj, (int, float, str, bool)):
        return type(obj), repr(obj)
    # Tensor repr can abbreviate two different constants identically. Other
    # opaque arguments (including torch.dtype) must have identical identity.
    return type(obj), id(obj)


def _duplicates(gm, horizon):
    seen = {}
    for i, node in enumerate(list(gm.graph.nodes)):
        if not _pure(node):
            seen.clear()
            continue
        if seen and _phase(node.prev) != _phase(node):
            seen.clear()
        op = str(node.target)
        if op not in _REUSE or not node.users or not all(_pure(u) for u in node.users):
            continue
        if op == _CAST and set(node.kwargs) != {"dtype"}:
            continue
        # Never share output storage with a graph output, a view, mutable op, or custom op.
        key = (_phase(node), node.target, _args(node.args), _args(node.kwargs))
        old = seen.get(key)
        if old is not None and i - old[0] <= horizon:
            yield node, old[1], i - old[0]
        else:
            seen[key] = i, node


def _chains(gm, horizon):
    """Discover repeated expressions with different intermediate node IDs.

    Value numbering stops at arbitrary effects and aliases. Only a private
    producer may be folded into a pattern. No unrelated dead code is removed.
    """
    seen, private = {}, {}
    for i, node in enumerate(list(gm.graph.nodes)):
        pure = _pure(node)
        if not pure or (seen and _phase(node.prev) != _phase(node)):
            seen.clear()
            private.clear()
        if not pure or not node.users or not all(_pure(u) for u in node.users):
            continue
        op = str(node.target)
        if op == _CAST and set(node.kwargs) != {"dtype"}:
            continue
        parts, parents, pattern = [], [], []
        for arg in node.args:
            if (hasattr(arg, "users") and arg in private and len(arg.users) == 1
                    and len(private[arg][1]) + len(parents) < 4):
                expr, chain = private[arg]
                parts.append(expr)
                parents.extend(chain)
                pattern.extend(str(n.target) for n in chain)
            else:
                parts.append(_args(arg))
        expr = (node.target, tuple(parts), _args(node.kwargs))
        chain = list(dict.fromkeys([*parents, node]))
        private[node] = expr, chain
        if not parents or op not in _REUSE:
            continue
        old = seen.get(expr)
        if old and i - old[0] <= horizon:
            yield node, old[1], chain, [*pattern, op]
        else:
            seen[expr] = (i, node)


def _sink_sites(gm, horizon):
    import torch
    ops = torch.ops._c10d_functional
    tags = {"fsdp_all_gather": ops.all_gather_into_tensor,
            "fsdp_all_gather_backward": ops.all_gather_into_tensor,
            "fsdp_reduce_scatter": ops.reduce_scatter_tensor}
    for wait in list(gm.graph.nodes):
        if wait.op != "call_function" or wait.target not in (ops.wait_tensor, ops.wait_tensor.default):
            continue
        if not wait.users or len(wait.args) != 1 or not isinstance(wait.args[0], torch.fx.Node):
            continue
        launch = wait.args[0]
        packet = tags.get(launch.meta.get("comm_type"))
        if (packet is None or launch.target not in (packet, packet.default)
                or set(launch.users) != {wait}):
            continue
        # Cross only independent, non-aliasing, deterministic math. Stop before
        # *any* consumer (including a view), guard, free, wait or other collective.
        last = wait
        for _ in range(horizon):
            other = last.next
            if other in wait.users or not _pure(other) or _phase(other) != _phase(wait):
                break
            last = other
        if last is not wait:
            yield wait, last


def _commutes(gm):
    """Move a dtype-only copy across a dimension-0 gather when both costs shrink."""
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    floats = (torch.float16, torch.bfloat16, torch.float32)
    for b in list(gm.graph.nodes):
        if not _pure(b) or len(b.args) == 0:
            continue
        a = b.args[0]
        if not isinstance(a, torch.fx.Node) or not _pure(a) or a.next is not b:
            continue
        if len(a.users) != 1 or _phase(a) != _phase(b) or not a.args:
            continue
        if {str(a.target), str(b.target)} != {_CAST, _INDEX}:
            continue
        cast, index = (a, b) if str(a.target) == _CAST else (b, a)
        if (set(cast.kwargs) != {"dtype"} or len(cast.args) != 1 or len(index.args) != 3
                or index.kwargs or type(index.args[1]) is not int or index.args[1] != 0):
            continue
        x, idx = a.args[0], index.args[2]
        if not isinstance(x, torch.fx.Node) or not isinstance(idx, torch.fx.Node):
            continue
        src, old, dest, ids = (n.meta.get("val") for n in (x, a, b, idx))
        if not all(isinstance(t, torch.Tensor) and (isinstance(t, FakeTensor) or t.is_meta)
                   and all(type(d) is int for d in t.shape) and t.layout == torch.strided
                   and t.is_contiguous() and t.numel() > 0 for t in (src, old, dest, ids)):
            continue
        if (src.dtype not in floats or dest.dtype not in floats or src.dtype == dest.dtype
                or not 1 <= src.ndim <= 3 or ids.ndim != 1 or ids.dtype != torch.int64
                or src.device != ids.device or any(n.meta.get("fsdp_compute_dtype") for n in (a, b))):
            continue
        before = old.numel() * old.element_size()
        after = (dest.numel() * src.element_size() if a is cast
                 else src.numel() * dest.element_size())
        # Cast the smaller tensor, and never enlarge the intermediate.
        if after >= before or (dest.numel() < src.numel()) != (a is cast) or src.numel() == dest.numel():
            continue
        yield a, b, src, ids, before - after


def _exchange(a, b, src, ids):
    from torch.fx.passes.shape_prop import _extract_tensor_metadata
    x = a.args[0]
    cast, index = (a, b) if str(a.target) == _CAST else (b, a)
    kwargs = dict(cast.kwargs)
    if cast is a:
        # Some tracers attach FakeTensors from different modes to the two
        # placeholders. Build only the shape, without mixing their modes.
        updated = src.new_empty((ids.numel(), *src.shape[1:]))
        args = (x, 0, index.args[2]), (a,)
        options = {}, kwargs
    else:
        updated = cast.target(src, **kwargs)
        args = (x,), (a, 0, index.args[2])
        options = kwargs, {}
    a.target, b.target = b.target, a.target
    a.args, b.args = args
    a.kwargs, b.kwargs = options
    a.meta["val"] = updated
    if "tensor_meta" in a.meta:
        a.meta["tensor_meta"] = _extract_tensor_metadata(updated)


def _inventory(gm):
    stats = Counter()
    for n, _, _ in _duplicates(gm, 64):
        stats["reuse", str(n.target)] += 1
    for _ in _sink_sites(gm, 32):
        stats["sink", _WAIT] += 1
    for _ in _commutes(gm):
        stats["commute", _INDEX] += 1
    sites = [dict(kind=k, op=op, count=n) for (k, op), n in sorted(stats.items())]
    chains = Counter(tuple(pattern) for *_, pattern in _chains(gm, 64))
    sites.extend(dict(kind="chain", op=p[-1], pattern=list(p), count=n)
                 for p, n in chains.most_common(32))
    for kind, extension in sorted(REGISTRY.items()):
        count = extension.count(gm)
        if count:
            sites.append(dict(kind=kind, op=extension.OP, count=count))
    return sites


def _apply(gm, rule, edits):
    op, kind, span = rule["op"], rule["kind"], rule["span"]
    if type(span) is not int or not 1 <= span <= 64:
        raise ValueError("改写范围不合法")
    hits = 0

    def note(node, other, **info):
        nonlocal hits
        hits += 1
        if len(edits) < 128:
            edits.append(dict(kind=kind, node=node.name, other=other.name, **info))

    if kind == "reuse" and op in _REUSE:
        for node, first, distance in _duplicates(gm, span):
            if str(node.target) == op:
                note(node, first, distance=distance)
                node.replace_all_uses_with(first)
                gm.graph.erase_node(node)
    elif kind == "chain" and op in _REUSE:
        for node, first, chain, pattern in _chains(gm, span):
            if pattern == rule["pattern"] and pattern[-1] == op:
                note(node, first, removed=[n.name for n in chain])
                node.replace_all_uses_with(first)
                for n in reversed(chain):
                    if not n.users:
                        gm.graph.erase_node(n)
    elif kind == "sink" and op == _WAIT:
        for wait, last in _sink_sites(gm, span):
            note(wait, last)
            last.append(wait)
    elif kind == "commute" and op == _INDEX:
        for a, b, src, ids, saved in _commutes(gm):
            if hits >= span:
                break
            _exchange(a, b, src, ids)
            note(a, b, saved_intermediate_bytes=saved)
    elif kind in REGISTRY and op == REGISTRY[kind].OP:
        before = _fingerprint(gm)
        changed = REGISTRY[kind].apply(gm, span, note)
        if (type(changed) is not int or not 0 <= changed == hits <= span
                or bool(changed) != (before != _fingerprint(gm))):
            raise ValueError("扩展 Pass 的实际改动与审计记录不符")
    else:
        raise ValueError("不支持的改写类型或算子")
    return hits


def _fingerprint(gm):
    h = hashlib.sha256()
    for n in gm.graph.nodes:
        h.update(repr((n.name, n.op, str(n.target), n.args, n.kwargs)).encode())
    return h.hexdigest()


class ProfilePass:
    name = "profile_guided_rewrite"

    def __init__(self, rules, audit):
        self.rules, self.audit = rules, audit

    def run(self, graph_module, pass_config, **kwargs):
        gm = graph_module
        info = self.audit
        # Only the dedicated profiler job exports the pre-rewrite graph on rank zero.
        import os
        if os.getenv("GRAPH_RSI_RECORD_FX") == "1" and os.getenv("RANK") == "0":
            from pathlib import Path
            from graph_rsi.tools.graph.codepass import _graph
            from graph_rsi.experiment.records import save
            save(Path(os.environ["RSI_TRIAL_DIR"]) / "rank-0-graph.json", _graph(gm))
        keys = ("fsdp_prefetch", "fsdp_grad_overlap", "fsdp_ag_bucketing", "fsdp_rs_bucketing")
        info.update(before=_fingerprint(gm), opportunities=_inventory(gm), graph=graph_summary(gm),
                    native={k: gm.meta[k] for k in keys if k in gm.meta}, edits=[], hits=[])
        for rule in self.rules:
            hits = _apply(gm, rule, info["edits"])
            info["hits"].append(hits)
            gm.graph.lint()
        if any(info["hits"]):
            gm.recompile()
        info["after"] = _fingerprint(gm)
        info["remaining"] = _inventory(gm) if any(info["hits"]) else info["opportunities"]
        return gm
