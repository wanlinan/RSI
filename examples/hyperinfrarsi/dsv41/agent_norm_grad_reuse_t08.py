import torch
from torch._subclasses.fake_tensor import FakeTensor


def tensor_ok(node, device, shapes):
    v = node.meta.get("val")
    if not isinstance(v, FakeTensor) or v.layout != torch.strided or v.dtype != torch.float32:
        return False
    if any(type(d) is not int for d in (*v.shape, *v.stride())):
        return False
    return v.device == device and tuple(v.shape) in shapes and not node.meta.get("comm_type")


def rewrite(gm):
    graph = gm.graph
    aten = torch.ops.aten
    full = ((1, 1152, 4, 4),)
    short = ((1, 1152, 4, 1), (1, 1152, 1, 4))
    div = aten.div.Tensor
    reduce = aten.sum.dim_IntList
    spec = (aten.neg.default, div, div, aten.mul.Tensor, div, reduce,
            aten.expand.default, aten.add.Tensor)
    nodes = list(graph.nodes)
    matches = []
    for i, neg in enumerate(nodes):
        if neg.op != "call_function" or neg.target is not aten.neg.default:
            continue
        chain = nodes[i:i + 8]
        if len(chain) != 8 or any(n.op != "call_function" or n.target is not op
                                  for n, op in zip(chain, spec)):
            continue
        if any(not n.meta.get("autograd_backward") or n.meta.get("ac_recomputed") for n in chain):
            continue
        neg, duplicate, second, product, direct, total, expanded, result = chain
        if any(n.kwargs for n in (neg, duplicate, second, product, direct, result)):
            continue
        if len(neg.args) != 1 or len(duplicate.args) != 2:
            continue
        grad = neg.args[0]
        x, denom = duplicate.args
        if not all(isinstance(n, torch.fx.Node) for n in (grad, x, denom)):
            continue
        if (second.args != (duplicate, denom) or product.args != (neg, second)
                or direct.args != (grad, denom) or total.args[0] is not product
                or expanded.args[0] is not total or result.args != (direct, expanded)):
            continue
        if any(len(n.users) != 1 for n in chain[:-1]):
            continue
        if (x.target not in (div, aten.add.Tensor) or denom.target is not aten.add.Tensor
                or not x.meta.get("ac_recomputed") or not denom.meta.get("ac_recomputed")
                or any(u.target not in (div, reduce) for u in x.users)
                or any(u.target is not div for u in denom.users)):
            continue
        shared = denom.next
        if (shared.target is not div or shared.kwargs or shared.args != (x, denom)
                or not shared.meta.get("ac_recomputed") or shared is duplicate
                or any(u.target not in (div, reduce) for u in shared.users)):
            continue
        if not any(u.target is div and u.args[0] is shared and not u.meta.get("ac_recomputed")
                   for u in shared.users):
            continue
        v = duplicate.meta.get("val")
        if not isinstance(v, FakeTensor):
            continue
        wide = (x, grad, shared, neg, duplicate, second, product, direct, result)
        if (not all(tensor_ok(n, v.device, full) for n in (*wide, expanded))
                or not all(tensor_ok(n, v.device, short) for n in (denom, total))):
            continue
        if any(not n.meta["val"].is_contiguous() for n in wide):
            continue
        reduced = total.meta["val"]
        if tuple(reduced.shape) != tuple(denom.meta["val"].shape):
            continue
        expected = tuple(0 if a == 1 and b != 1 else s
                         for a, b, s in zip(reduced.shape, full[0], reduced.stride()))
        if tuple(expanded.meta["val"].stride()) != expected:
            continue
        matches.append((chain, shared))
    for chain, shared in matches:
        neg, duplicate, second, product, direct, total, expanded, result = chain
        grad = neg.args[0]
        denom = duplicate.args[1]
        second.args = (shared, denom)
        product.args = (grad, second)
        result.target = aten.sub.Tensor
        result.args = (direct, total)
        graph.erase_node(expanded)
        graph.erase_node(duplicate)
        graph.erase_node(neg)
