"""Bounded, data-only FX evidence for proposing rewrites outside the current rules."""
from __future__ import annotations

from collections import Counter
import re


_TRANSPOSE = "aten.transpose.int"
_PUBLIC_OP = re.compile(r"(?:aten|prims|_c10d_functional)\.[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)?")


def _sample(node, op):
    import torch
    from torch._subclasses.fake_tensor import FakeTensor
    from torch.fx.passes.shape_prop import TensorMetadata

    info = dict(op=op, users=len(node.users),
                backward=node.meta.get("autograd_backward") is True,
                recomputed=node.meta.get("ac_recomputed") is True)
    if type(node.target) is torch._ops.OpOverload:
        schema = node.target._schema
        info.update(writes=schema.is_mutable,
                    aliases=any(result.alias_info is not None for result in schema.returns))
    if op == _TRANSPOSE and len(node.args) == 3:
        axes = node.args[1:]
        if all(type(i) is int and -64 <= i < 64 for i in axes):
            info["axes"] = list(axes)
    value = node.meta.get("val")
    if type(value) not in (torch.Tensor, FakeTensor) or value.is_nested:
        value = node.meta.get("tensor_meta")
        if type(value) is not TensorMetadata:
            return info
    # Never specialize SymInt expressions or expose their names and hints.
    if type(value.shape) is torch.Size and len(value.shape) <= 8:
        info["shape"] = [d if type(d) is int else "?" for d in value.shape]
    if type(value.dtype) is torch.dtype:
        info["dtype"] = str(value.dtype)
    return info


def graph_summary(gm):
    """Count distinct producer/consumer dependencies, not argument occurrences.

    No graph execution, tensor values, module paths, arbitrary target strings,
    user-defined node labels or stack traces are needed for this summary.
    """
    from torch._ops import OpOverload, OpOverloadPacket

    def name(node):
        target = node.target
        if node.op == "call_function" and type(target) in (OpOverload, OpOverloadPacket):
            op = str(target)
            if len(op) <= 64 and _PUBLIC_OP.fullmatch(op):
                return op
        return "other"

    ops, edges, adjacent = Counter(), Counter(), Counter()
    labels, examples = {}, {}
    for node in gm.graph.nodes:
        if node.op not in ("call_function", "call_method", "call_module"):
            continue
        op = labels[node] = name(node)
        ops[op] += 1
        for source in node.all_input_nodes:
            if source not in labels:
                continue
            pair = labels[source], op
            edges[pair] += 1
            if source.next is node:
                adjacent[pair] += 1
                if adjacent[pair] == 1:
                    examples[pair] = source, node
            elif pair not in examples:
                examples[pair] = source, node

    # Keep a rare transpose chain visible even in a graph dominated by other ops.
    repeated = (_TRANSPOSE, _TRANSPOSE)
    popular = [pair for pair, _ in edges.most_common(12)]
    if repeated in edges and repeated not in popular:
        popular[-1] = repeated
    samples = []
    for pair in sorted(popular, key=lambda p: (p != repeated, not adjacent[p])):
        if "other" in pair:
            continue
        a, b = examples[pair]
        samples.append(dict(producer=_sample(a, pair[0]), consumer=_sample(b, pair[1]),
                            adjacent=a.next is b))
        if len(samples) == 4:
            break
    return dict(calls=len(labels), dependencies=sum(edges.values()),
                operators=[dict(op=op, count=n) for op, n in ops.most_common(12)],
                edges=[dict(producer=a, consumer=b, count=edges[a, b], adjacent=adjacent[a, b])
                       for a, b in popular], samples=samples)
