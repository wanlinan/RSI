import torch


def rewrite(gm):
    graph = gm.graph
    aten = torch.ops.aten
    nodes = list(graph.nodes)
    position = {n: i for i, n in enumerate(nodes)}
    pattern = (aten.mm.default, aten.tanh.default, aten.mm.default,
               aten.gt.Scalar, aten.mul.Tensor)

    def dense_shape(node, dtype):
        if node.meta.get('autograd_backward') or node.meta.get('ac_recomputed'):
            return None
        value = node.meta.get('val')
        if not isinstance(value, torch.Tensor) or value.layout != torch.strided:
            return None
        if value.device.type != 'cpu' or value.dtype != dtype or value.ndim != 2:
            return None
        if value.requires_grad or value.is_conj() or value.is_neg():
            return None
        shape = tuple(value.shape)
        strides = tuple(value.stride())
        offset = value.storage_offset()
        if any(type(d) is not int for d in shape + strides + (offset,)):
            return None
        if shape[0] <= 0 or shape[1] <= 0 or offset != 0:
            return None
        if strides != (shape[1], 1):
            return None
        return shape

    for i in range(len(nodes) - 4):
        # Exact adjacent functional overloads exclude intervening writes and views.
        block = nodes[i:i + 5]
        if any(n.op != 'call_function' or n.target is not op or
               n.kwargs or n.is_impure() for n, op in zip(block, pattern)):
            continue
        first, activation, repeat, gate, product = block
        if len(first.args) != 2 or len(repeat.args) != 2:
            continue
        left, right = first.args
        if any(not isinstance(n, torch.fx.Node) or n.op != 'placeholder'
               or position.get(n, i) >= i for n in (left, right)):
            continue
        if left is right or repeat.args[0] is not left or repeat.args[1] is not right:
            continue
        if len(activation.args) != 1 or activation.args[0] is not first:
            continue
        if len(gate.args) != 2 or gate.args[0] is not repeat:
            continue
        if type(gate.args[1]) is not float or gate.args[1] != 0.25:
            continue
        if len(product.args) != 2 or product.args[0] is not activation or product.args[1] is not gate:
            continue
        a = dense_shape(left, torch.float32)
        b = dense_shape(right, torch.float32)
        if a is None or b is None or a[1] != b[0]:
            continue
        out = (a[0], b[1])
        if any(dense_shape(n, torch.float32) != out
               for n in (first, activation, repeat, product)):
            continue
        if dense_shape(gate, torch.bool) != out:
            continue
        edges = ((first, activation), (repeat, gate),
                 (activation, product), (gate, product))
        if any(tuple(src.users) != (dst,) for src, dst in edges):
            continue
        # Keep the product and all of its forward and backward uses intact.
        gate.replace_input_with(repeat, first)
        graph.erase_node(repeat)
    return None
