"""Fold two adjacent inverse transpose views into their original input.

This removes FX nodes, not necessarily device kernels. Never assume a runtime
benefit from the count alone. ProfilePass owns the audit, lint and recompilation.
"""
from __future__ import annotations


OP = "aten.transpose.int"
HOTSPOTS = frozenset({"transpose", "transposev2"})


def _axes(dims, rank):
    if len(dims) != 2 or any(type(d) is not int or not -rank <= d < rank for d in dims):
        return None
    i, j = sorted(d % rank for d in dims)
    return (i, j) if i != j else None


def _metadata(value):
    import torch
    from torch._subclasses.fake_tensor import FakeTensor

    if (not (type(value) is FakeTensor or (type(value) is torch.Tensor and value.is_meta))
            or value.layout != torch.strided or value.is_nested or value.is_quantized or value.ndim < 2):
        return None
    shape, strides, offset = tuple(value.shape), value.stride(), value.storage_offset()
    if not all(type(d) is int for d in (*shape, *strides, offset)):
        return None
    return shape, strides, offset, value.dtype, value.device, value.is_conj(), value.is_neg(), value.requires_grad


def _pairs(gm):
    import torch
    from graph_rsi.tools.graph.passes import _phase, _pure

    def transpose(node):
        return (node.op == "call_function" and node.target is torch.ops.aten.transpose.int
                and not node.is_impure() and len(node.args) == 3 and not node.kwargs)

    for first in gm.graph.nodes:
        if not transpose(first):
            continue
        source, second = first.args[0], first.next
        if (not isinstance(source, torch.fx.Node) or not transpose(second)
                or second.args[0] is not first or len(first.users) != 1):
            continue
        # Bypassing a view can expose tensor identity or changed metadata. Require
        # a private input and immediate, non-aliasing consumer, with no intervening
        # mutation, output, collective or opaque call.
        consumer = second.next
        if (len(source.users) != 1 or (source.op != "placeholder" and not _pure(source))
                or set(second.users) != {consumer} or not _pure(consumer)):
            continue
        if any(_phase(n) != _phase(first) or n.meta.get("comm_type")
               or n.meta.get("fsdp_bucket_id") is not None or n.meta.get("fsdp_compute_dtype") is not None
               for n in (source, first, second, consumer)):
            continue
        src, mid, dst = (_metadata(n.meta.get("val")) for n in (source, first, second))
        if src is None or mid is None or dst != src or mid[2:] != src[2:]:
            continue
        rank = len(src[0])
        axes = _axes(first.args[1:], rank)
        if axes is None or axes != _axes(second.args[1:], rank):
            continue
        i, j = axes
        shape, strides = list(src[0]), list(src[1])
        shape[i], shape[j] = shape[j], shape[i]
        strides[i], strides[j] = strides[j], strides[i]
        if mid[:2] == (tuple(shape), tuple(strides)):
            yield source, first, second, axes


def count(gm):
    return sum(1 for _ in _pairs(gm))


def apply(gm, span, note):
    from itertools import islice

    if type(span) is not int or not 1 <= span <= 64:
        raise ValueError("逆转置改写次数须在 1 到 64 之间")
    pairs = list(islice(_pairs(gm), span))
    for source, first, second, axes in pairs:
        note(second, source, removed=[first.name, second.name], axes=list(axes))
        second.replace_all_uses_with(source)
        gm.graph.erase_node(second)
        gm.graph.erase_node(first)
    return len(pairs)
