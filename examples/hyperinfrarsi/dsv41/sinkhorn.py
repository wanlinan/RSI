def rewrite(gm):
    """Reuse an already rematerialized mHC quotient in the Sinkhorn gradient."""
    import torch

    aten = torch.ops.aten
    div, add, reduce = aten.div.Tensor, aten.add.Tensor, aten.sum.dim_IntList
    nodes = list(gm.graph.nodes)
    position = {node: index for index, node in enumerate(nodes)}

    def is_call(node, *targets):
        return (isinstance(node, torch.fx.Node) and node.op == "call_function"
                and node.target in targets and not node.kwargs and not node.meta.get("comm_type"))

    def layout(node):
        value = node.meta.get("val")
        if not isinstance(value, torch.Tensor) or value.dtype != torch.float32 or value.layout != torch.strided:
            return None
        shape, strides = tuple(value.shape), tuple(value.stride())
        if any(type(v) is not int for v in shape + strides):
            return None
        return value.device, shape, strides

    # A Sinkhorn update is y=x/d with d=sum(x, axis, keepdim=True)+eps.
    # Backward computes (x/d)/d. Only replace its inner division by y.
    # Both inputs are identical FX values, including the exact epsilon.
    remat, edits = {}, []
    for node in nodes:
        if not is_call(node, div) or len(node.args) != 2 or not node.meta.get("autograd_backward"):
            continue
        x, d = node.args
        if not is_call(x, div, add) or not is_call(d, add) or len(d.args) != 2:
            continue
        if node.meta.get("ac_recomputed"):
            remat[x, d] = node
            continue
        first = remat.get((x, d))
        if first is None or len(node.users) != 1:
            continue
        user = next(iter(node.users))
        if (not is_call(user, div) or user.args != (node, d) or user.meta.get("ac_recomputed")
                or not user.meta.get("autograd_backward")):
            continue
        total, eps = d.args
        if (not is_call(total, reduce) or len(total.args) != 3 or total.args[0] is not x
                or total.args[2] is not True or type(eps) is not float or not 0 < eps <= 1e-3):
            continue
        dims = total.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != 1 or type(dims[0]) is not int:
            continue
        if dims[0] not in (-1, -2, 2, 3):
            continue
        data, divisor = layout(first), layout(d)
        if not data or not divisor or len(data[1]) != 4 or data[1][-2:] != (4, 4):
            continue
        expected = list(data[1])
        expected[dims[0]] = 1
        if (divisor[:2] != (data[0], tuple(expected)) or layout(x) != data
                or layout(node) != data or layout(user) != data):
            continue
        # x, d and first are fresh ATen results. Refuse aliases, mutations,
        # escapes and any other consumers, including collective operations.
        if any(not is_call(u, div, reduce) for value in (x, d, first) for u in value.users):
            continue
        # The next normalization already kept y alive near this gradient.
        # Avoid retaining a forward tensor over a whole intervening layer.
        if not any(0 < position[node] - position[u] <= 16 for u in first.users):
            continue
        edits.append((first, node, user))

    # Earlier edits would change the live ranges used to match adjacent steps.
    for first, duplicate, user in edits:
        user.replace_input_with(duplicate, first)
        gm.graph.erase_node(duplicate)
