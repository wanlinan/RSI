import torch


def rewrite(gm):
    graph = gm.graph
    aten = torch.ops.aten
    nodes = list(graph.nodes)
    position = {n: i for i, n in enumerate(nodes)}
    # Every overload in this closed interval is functional and returns fresh storage.
    targets = (aten.mm.default, aten.tanh.default, aten.mm.default,
               aten.gt.Scalar, aten.mul.Tensor)

    def matrix(n, dtype):
        if n.meta.get('autograd_backward') or n.meta.get('ac_recomputed'):
            return False
        v = n.meta.get('val')
        if not isinstance(v, torch.Tensor):
            return False
        if v.device.type != 'cpu' or v.dtype != dtype or v.layout != torch.strided:
            return False
        if v.requires_grad or v.is_conj() or v.is_neg() or v.ndim != 2:
            return False
        shape = tuple(v.shape)
        stride = tuple(v.stride())
        offset = v.storage_offset()
        if any(type(d) is not int for d in shape + stride + (offset,)):
            return False
        return shape == (512, 512) and stride == (512, 1) and offset == 0

    for i in range(len(nodes) - 4):
        block = nodes[i:i + 5]
        if any(n.op != 'call_function' or n.target is not target or
               n.kwargs or n.is_impure() for n, target in zip(block, targets)):
            continue
        first, activation, duplicate, gate, product = block
        if len(first.args) != 2 or len(duplicate.args) != 2:
            continue
        x, y = first.args
        if any(not isinstance(n, torch.fx.Node) or n.op != 'placeholder' or
               position.get(n, i) >= i for n in (x, y)):
            continue
        if x is y or duplicate.args[0] is not x or duplicate.args[1] is not y:
            continue
        if len(activation.args) != 1 or activation.args[0] is not first:
            continue
        if len(gate.args) != 2 or gate.args[0] is not duplicate:
            continue
        if type(gate.args[1]) is not float or gate.args[1] != 0.25:
            continue
        if len(product.args) != 2 or product.args[0] is not activation or product.args[1] is not gate:
            continue
        if not all(matrix(n, torch.float32) for n in (x, y, first, activation, duplicate, product)):
            continue
        if not matrix(gate, torch.bool):
            continue
        edges = ((first, activation), (duplicate, gate),
                 (activation, product), (gate, product))
        if any(tuple(src.users) != (dst,) for src, dst in edges):
            continue
        gate.replace_input_with(duplicate, first)
        graph.erase_node(duplicate)
    return None
