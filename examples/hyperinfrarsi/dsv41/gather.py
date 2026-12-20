"""Widen a compact BF16 key bank once before repeated-row selection in DSV4.1."""
import torch
from torch._subclasses.fake_tensor import FakeTensor
from torch.fx.passes.shape_prop import _extract_tensor_metadata


def rewrite(gm):
    graph = gm.graph
    aten = torch.ops.aten
    for take in list(graph.nodes):
        if (take.op != "call_function" or take.target is not aten.index_select.default or take.kwargs
                or len(take.args) != 3 or type(take.args[1]) is not int or take.args[1] != 0):
            continue
        bank, _, ids = take.args
        view, cast = take.next, take.next.next
        if (view.op != "call_function" or view.target is not aten.view.default or view.kwargs
                or len(view.args) != 2 or view.args[0] is not take or tuple(take.users) != (view,)
                or cast.op != "call_function" or cast.target is not aten._to_copy.default
                or cast.args != (view,) or cast.kwargs != {"dtype": torch.float32}
                or tuple(view.users) != (cast,) or not cast.users):
            continue
        # No observable alias differences: both intermediate results are private.
        # New result is a view of a fresh gather. Only read-only consumers are allowed.
        if any(u.op != "call_function" or not isinstance(u.target, torch._ops.OpOverload)
               or u.target._schema.is_mutable or u.is_impure() for u in cast.users):
            continue
        chain = (bank, ids, take, view, cast)
        if any(not isinstance(n, torch.fx.Node) or n.meta.get("comm_type") or n.meta.get("autograd_backward")
               or n.meta.get("ac_recomputed") for n in chain):
            continue
        b, i, selected, old, out = values = [n.meta.get("val") for n in chain]
        if any(not isinstance(x, FakeTensor) or x.layout != torch.strided or x.device != b.device
               or any(type(d) is not int for d in (*x.shape, *x.stride())) for x in values):
            continue
        if (b.ndim != 2 or i.ndim != 1 or b.dtype != torch.bfloat16 or i.dtype != torch.int64
                or old.dtype != b.dtype or selected.dtype != b.dtype or out.dtype != torch.float32
                or tuple(out.shape) != tuple(old.shape) or not old.is_contiguous() or not out.is_contiguous()
                or not out.numel() or out.storage_offset() != 0 or not b.numel()
                or b.shape[1] not in (128, 512) or b.numel() * 4 > 8 * 1024 * 1024
                or i.numel() <= b.shape[0] * 2 or selected.numel() != out.numel()):
            continue
        with graph.inserting_before(take):
            wide = graph.call_function(cast.target, (bank,), dict(cast.kwargs))
            gathered = graph.call_function(take.target, (wide, 0, ids))
            result = graph.call_function(view.target, (gathered, view.args[1]))
        for new, template, value in ((wide, cast, b.float()), (gathered, take, selected.float()), (result, view, out)):
            new.meta.update(template.meta)
            new.meta["val"] = value
            if "tensor_meta" in new.meta:
                new.meta["tensor_meta"] = _extract_tensor_metadata(value)
        cast.replace_all_uses_with(result)
        for node in (cast, view, take):
            graph.erase_node(node)
