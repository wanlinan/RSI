import torch


def rewrite(gm):
    graph = gm.graph
    nodes = list(graph.nodes)
    aten = torch.ops.aten

    def forward(node):
        return not node.meta.get("autograd_backward", False) and not node.meta.get("ac_recomputed", False)

    def matrix(node, dtype):
        val = node.meta.get("val")
        if val is None or val.dtype != dtype or val.device.type != "cpu":
            return False
        if val.layout != torch.strided or val.dim() != 2 or val.storage_offset() != 0:
            return False
        rows, cols = val.shape
        return (type(rows) is int and type(cols) is int and rows > 0 and cols > 0
                and tuple(val.stride()) == (cols, 1))

    for i in range(len(nodes) - 4):
        window = nodes[i:i + 5]
        if not all(n.op == "call_function" and not n.kwargs and forward(n) for n in window):
            continue
        first, act, second, mask, product = window
        if (first.target, act.target, second.target, mask.target, product.target) != (
                aten.mm.default, aten.tanh.default, aten.mm.default, aten.gt.Scalar, aten.mul.Tensor):
            continue
        if len(first.args) != 2 or len(second.args) != 2:
            continue
        a, b = first.args
        if second.args[0] is not a or second.args[1] is not b:
            continue
        if a.op != "placeholder" or b.op != "placeholder" or not forward(a) or not forward(b):
            continue
        if act.args != (first,) or mask.args != (second, 0.25) or product.args != (act, mask):
            continue
        if (list(first.users) != [act] or list(second.users) != [mask]
                or list(act.users) != [product] or list(mask.users) != [product]):
            continue
        if not all(matrix(n, torch.float32) for n in (a, b, first, second, act, product)):
            continue
        if not matrix(mask, torch.bool):
            continue
        m, k = a.meta["val"].shape
        kb, ncols = b.meta["val"].shape
        if k != kb or any(tuple(n.meta["val"].shape) != (m, ncols) for n in window):
            continue
        mask.replace_input_with(second, first)
        graph.erase_node(second)
